// What a scene file places, in terms no one file format owns. Each format's
// reader builds a `SceneGraph`; `emit` turns it into asset entries.

use concinnity_core::math::vec3;
use concinnity_engine::transform::{Mat4, Transform, decompose, euler_yxz_from_quat, mat4_mul};

use super::bounds::Bounds;

#[derive(Default)]
pub(super) struct SceneGraph {
    // A parent precedes its children.
    pub nodes: Vec<SceneNode>,
    pub models: Vec<SceneModel>,
    // World-space bounds of what the file draws through its skeletons, which no
    // node here places.
    pub skinned_bounds: Option<Bounds>,
}

// A place in the scene and what stands there.
#[derive(Default)]
pub(super) struct SceneNode {
    // Empty when the file leaves the node unnamed.
    pub name: String,
    // The node's place in the file's own list, which names an unnamed one.
    pub index: usize,
    // Index into `SceneGraph::nodes`.
    pub parent: Option<usize>,
    // Relative to the parent.
    pub local: Transform,
    // Neither the node's geometry nor its light shows. A hidden node's
    // descendants are hidden too.
    pub hidden: bool,
    // Index into `SceneGraph::models`.
    pub model: Option<usize>,
    // When set, the model is drawn once at each of these, relative to the node,
    // and not at the node itself.
    pub instances: Option<Vec<Transform>>,
    pub light: Option<SceneLight>,
    pub camera: Option<SceneCamera>,
}

// Meshes drawn together at one transform.
#[derive(Default)]
pub(super) struct SceneModel {
    pub parts: Vec<ModelPart>,
    pub bounds: Option<Bounds>,
}

// The asset ids of one mesh and the material it is drawn with.
pub(super) struct ModelPart {
    pub mesh: String,
    pub material: String,
}

// A light shining down its node's -Z. A directional light's intensity is in
// lux, the others' in candela.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct SceneLight {
    pub kind: LightKind,
    pub color: [f32; 3],
    pub intensity: f32,
    // `None` when the light reaches any distance.
    pub range: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum LightKind {
    Directional,
    Point,
    // Half-angles of the cone, in degrees.
    Spot { inner: f32, outer: f32 },
}

// A perspective camera looking down its node's -Z.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct SceneCamera {
    pub fov_y_degrees: f32,
    pub near: f32,
    // `None` when the view has no far limit.
    pub view_distance: Option<f32>,
}

impl SceneGraph {
    // Each node's transform from its own space to the world's, in node order.
    pub(super) fn world_matrices(&self) -> Vec<Mat4> {
        let mut worlds: Vec<Mat4> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let local = node.local.model_matrix();
            let world = node
                .parent
                .and_then(|p| worlds.get(p))
                .map_or(local, |&parent| mat4_mul(parent, local));
            worlds.push(world);
        }
        worlds
    }
}

// Visit `roots` and all that hangs from them, each parent before its children
// and siblings in order. `visit` takes a node with what its parent's visit
// returned, and returns `None` to leave out the node's children.
pub(super) fn walk<N, C: IntoIterator<Item = N>, E>(
    roots: impl IntoIterator<Item = N>,
    children: impl Fn(&N) -> C,
    mut visit: impl FnMut(&N, Option<usize>) -> Result<Option<usize>, E>,
) -> Result<(), E> {
    let mut pending: Vec<(N, Option<usize>)> = roots.into_iter().map(|n| (n, None)).collect();
    pending.reverse();
    while let Some((node, parent)) = pending.pop() {
        if let Some(placed) = visit(&node, parent)? {
            let first = pending.len();
            pending.extend(children(&node).into_iter().map(|c| (c, Some(placed))));
            pending[first..].reverse();
        }
    }
    Ok(())
}

impl SceneNode {
    // How a message names the node: by its name when it has one, else its index.
    pub(super) fn label(&self) -> String {
        let name = Some(self.name.as_str()).filter(|n| !n.is_empty());
        label("node", name, self.index)
    }
}

pub(super) fn label(kind: &str, name: Option<&str>, index: usize) -> String {
    name.map_or_else(|| format!("{kind} {index}"), |n| format!("{kind} '{n}'"))
}

// The translation, rotation and scale of `m`. A mirrored matrix comes back with
// a negative X scale. Skew is lost: see `is_skewed`.
pub(super) fn transform_of(m: &Mat4) -> Transform {
    let mirrored = determinant(m) < 0.0;
    let mut m = *m;
    if mirrored {
        m[0] = m[0].map(|v| -v);
    }
    let (position, rotation, mut scale) = decompose(m);
    if mirrored {
        scale[0] = -scale[0];
    }
    Transform {
        position,
        rotation_deg: euler_yxz_from_quat(rotation),
        scale,
    }
}

// Whether the axes of `m` are not square to each other, so that no translation,
// rotation and scale equals it.
pub(super) fn is_skewed(m: &Mat4) -> bool {
    let [x, y, z] = [0, 1, 2].map(|c| axis(m, c));
    [(x, y), (y, z), (z, x)]
        .iter()
        .any(|&(a, b)| vec3::dot(a, b).abs() > 1.0e-3 * vec3::length(a) * vec3::length(b))
}

// Column `c` of the upper 3x3: where the matrix takes that axis.
pub(super) fn axis(m: &Mat4, c: usize) -> [f32; 3] {
    [m[c][0], m[c][1], m[c][2]]
}

fn determinant(m: &Mat4) -> f32 {
    vec3::dot(axis(m, 0), vec3::cross(axis(m, 1), axis(m, 2)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::transform::trs_matrix;

    fn assert_same(a: &Mat4, b: &Mat4) {
        for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
            assert!((x - y).abs() < 1.0e-5, "{a:?} != {b:?}");
        }
    }

    #[test]
    fn a_child_is_placed_by_every_node_above_it() {
        let node = |parent, position| SceneNode {
            parent,
            local: Transform {
                position,
                rotation_deg: [0.0, 90.0, 0.0],
                ..Transform::default()
            },
            ..SceneNode::default()
        };
        let graph = SceneGraph {
            nodes: vec![node(None, [1.0, 0.0, 0.0]), node(Some(0), [0.0, 0.0, 2.0])],
            ..SceneGraph::default()
        };
        let worlds = graph.world_matrices();
        assert_same(
            &worlds[1],
            &trs_matrix([3.0, 0.0, 0.0], [0.0, 180.0, 0.0], [1.0; 3]),
        );
    }

    #[test]
    fn a_mirrored_matrix_survives_the_round_trip() {
        for scale in [[1.0, 2.0, 3.0], [1.0, -2.0, 3.0], [-1.0, -2.0, -3.0]] {
            let m = trs_matrix([4.0, 5.0, 6.0], [20.0, 50.0, -70.0], scale);
            assert!(!is_skewed(&m));
            assert_same(&transform_of(&m).model_matrix(), &m);
        }
    }

    #[test]
    fn a_turn_under_an_uneven_scale_is_skewed() {
        let stretch = trs_matrix([0.0; 3], [0.0; 3], [1.0, 3.0, 1.0]);
        let turn = trs_matrix([0.0; 3], [0.0, 0.0, 45.0], [1.0; 3]);
        assert!(is_skewed(&mat4_mul(stretch, turn)));
        assert!(!is_skewed(&mat4_mul(turn, stretch)));
    }

    #[test]
    fn a_walk_goes_down_before_it_goes_across() {
        let mut order = Vec::new();
        let children = |n: &u32| {
            if *n < 10 {
                vec![n * 10, n * 10 + 1]
            } else {
                vec![]
            }
        };
        walk([1, 2, 3], children, |&n, parent| {
            order.push((n, parent));
            Ok::<_, ()>((n != 2).then_some(order.len() - 1))
        })
        .unwrap();
        let want = [
            (1, None),
            (10, Some(0)),
            (11, Some(0)),
            (2, None),
            (3, None),
            (30, Some(4)),
            (31, Some(4)),
        ];
        assert_eq!(order, want);
    }

    #[test]
    fn an_unnamed_node_is_labeled_by_its_index() {
        let mut node = SceneNode {
            index: 4,
            ..SceneNode::default()
        };
        assert_eq!(node.label(), "node 4");
        node.name = "Lamp".to_string();
        assert_eq!(node.label(), "node 'Lamp'");
    }
}
