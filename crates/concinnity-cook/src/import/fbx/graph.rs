// The objects of an FBX document and the connections between them, indexed
// once and queried by the scene, skin and animation importers, so all three
// agree on object order and on which geometries are skinned.

use fbxcel::tree::v7400::NodeHandle;
use std::collections::HashMap;

use super::{attr_i64, attr_str};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Geometry,
    Model,
    Material,
    Texture,
    Skin,
    Cluster,
    AnimationStack,
    AnimationLayer,
    AnimationCurveNode,
    AnimationCurve,
}

impl Kind {
    fn of(node: &NodeHandle<'_>) -> Option<Self> {
        Some(match node.name() {
            "Geometry" => Self::Geometry,
            "Model" => Self::Model,
            "Material" => Self::Material,
            "Texture" => Self::Texture,
            "Deformer" => match node.attributes().get(2).and_then(attr_str) {
                Some("Skin") => Self::Skin,
                Some("Cluster") => Self::Cluster,
                _ => return None,
            },
            "AnimationStack" => Self::AnimationStack,
            "AnimationLayer" => Self::AnimationLayer,
            "AnimationCurveNode" => Self::AnimationCurveNode,
            "AnimationCurve" => Self::AnimationCurve,
            _ => return None,
        })
    }
}

struct Object<'a> {
    id: i64,
    kind: Kind,
    node: NodeHandle<'a>,
}

struct Link<'a> {
    child: i64,
    parent: i64,
    // The parent's property the child drives, for an object-property link.
    property: Option<&'a str>,
}

pub(super) struct ObjectGraph<'a> {
    // In declaration order.
    objects: Vec<Object<'a>>,
    // Object id -> position in `objects`.
    ranks: HashMap<i64, usize>,
    // In file order.
    links: Vec<Link<'a>>,
}

impl<'a> ObjectGraph<'a> {
    pub(super) fn read(root: &NodeHandle<'a>, path: &str) -> Result<Self, String> {
        let objects: Vec<Object<'a>> = root
            .first_child_by_name("Objects")
            .ok_or_else(|| format!("'{path}': FBX has no Objects section"))?
            .children()
            .filter_map(|node| {
                Some(Object {
                    id: node.attributes().first().and_then(attr_i64)?,
                    kind: Kind::of(&node)?,
                    node,
                })
            })
            .collect();
        let ranks = objects.iter().enumerate().map(|(i, o)| (o.id, i)).collect();
        let links = root
            .first_child_by_name("Connections")
            .into_iter()
            .flat_map(|c| c.children_by_name("C"))
            .filter_map(|c| {
                let a = c.attributes();
                let property = match a.first().and_then(attr_str)? {
                    "OO" => None,
                    "OP" => Some(a.get(3).and_then(attr_str).unwrap_or("")),
                    _ => return None,
                };
                Some(Link {
                    child: a.get(1).and_then(attr_i64)?,
                    parent: a.get(2).and_then(attr_i64)?,
                    property,
                })
            })
            .collect();
        Ok(Self {
            objects,
            ranks,
            links,
        })
    }

    // Every object of `kind` with its id, in declaration order.
    pub(super) fn objects(&self, kind: Kind) -> impl Iterator<Item = (i64, NodeHandle<'a>)> {
        self.objects
            .iter()
            .filter(move |o| o.kind == kind)
            .map(|o| (o.id, o.node))
    }

    pub(super) fn get(&self, kind: Kind, id: i64) -> Option<NodeHandle<'a>> {
        let object = &self.objects[*self.ranks.get(&id)?];
        (object.kind == kind).then_some(object.node)
    }

    // An object's place in declaration order.
    pub(super) fn rank(&self, id: i64) -> Option<usize> {
        self.ranks.get(&id).copied()
    }

    // The (child, parent) ids of each object link between the two kinds, in
    // file order.
    pub(super) fn links(&self, child: Kind, parent: Kind) -> impl Iterator<Item = (i64, i64)> {
        self.links_between(child, parent)
            .filter(|l| l.property.is_none())
            .map(|l| (l.child, l.parent))
    }

    // The (child, parent, property) of each object-property link between the
    // two kinds, in file order.
    pub(super) fn property_links(
        &self,
        child: Kind,
        parent: Kind,
    ) -> impl Iterator<Item = (i64, i64, &'a str)> {
        self.links_between(child, parent)
            .filter_map(|l| Some((l.child, l.parent, l.property?)))
    }

    fn links_between(&self, child: Kind, parent: Kind) -> impl Iterator<Item = &Link<'a>> {
        self.links.iter().filter(move |l| {
            self.get(child, l.child).is_some() && self.get(parent, l.parent).is_some()
        })
    }

    // Each skin-deformed geometry with its skin, in Geometry declaration order:
    // the order a `skin_index` counts in.
    pub(super) fn skinned_geometries(&self) -> Vec<(i64, i64)> {
        let skins: HashMap<i64, i64> = self
            .links(Kind::Skin, Kind::Geometry)
            .map(|(skin, geometry)| (geometry, skin))
            .collect();
        self.objects(Kind::Geometry)
            .filter_map(|(id, _)| Some((id, *skins.get(&id)?)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::fbx::fixtures as fx;

    fn with_graph(objects: Vec<fx::Node>, links: Vec<fx::Node>, check: impl Fn(&ObjectGraph<'_>)) {
        let tree = fx::tree(&[fx::objects(objects), fx::connections(links)]);
        check(&ObjectGraph::read(&tree.root(), "fixture.fbx").unwrap());
    }

    #[test]
    fn links_are_selected_by_the_kinds_they_join() {
        with_graph(
            vec![
                fx::model(1, "root", "Mesh"),
                fx::model(2, "bone", "LimbNode"),
                fx::cluster(3, "cluster", vec![], vec![]),
                fx::material(4, "mat"),
                fx::texture(5, "tex", "a.png"),
                fx::object("Video", 6, "video", ""),
            ],
            vec![
                fx::oo(2, 1),
                fx::oo(2, 3),
                fx::oo(1, 0),
                fx::op(5, 4, "DiffuseColor"),
            ],
            |graph| {
                let links = |c, p| graph.links(c, p).collect::<Vec<_>>();
                assert_eq!(links(Kind::Model, Kind::Model), [(2, 1)]);
                assert_eq!(links(Kind::Model, Kind::Cluster), [(2, 3)]);
                assert!(links(Kind::Texture, Kind::Material).is_empty());
                let properties: Vec<_> = graph
                    .property_links(Kind::Texture, Kind::Material)
                    .collect();
                assert_eq!(properties, [(5, 4, "DiffuseColor")]);
                assert!(graph.get(Kind::Model, 1).is_some());
                assert!(graph.get(Kind::Geometry, 1).is_none());
                assert!(graph.rank(1) < graph.rank(2));
                assert_eq!(graph.rank(6), None);
            },
        );
    }

    #[test]
    fn skinned_geometries_follow_declaration_order_not_link_order() {
        with_graph(
            vec![
                fx::geometry(10, "geo", vec![], vec![]),
                fx::geometry(11, "geo", vec![], vec![]),
                fx::geometry(12, "geo", vec![], vec![]),
                fx::skin_deformer(20, "skin"),
                fx::skin_deformer(21, "skin"),
            ],
            vec![fx::oo(21, 12), fx::oo(20, 10)],
            |graph| assert_eq!(graph.skinned_geometries(), [(10, 20), (12, 21)]),
        );
    }
}
