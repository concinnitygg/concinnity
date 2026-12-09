//! A glTF skin as the engine's skeleton: joints in parents-before-children
//! order, with the transforms of the plain nodes around them folded in.

use concinnity_core::math::{Quat, SaturatingFrom, quat_mul, quat_rotate, vec3};
use concinnity_engine::components::SkeletonJoint;
use concinnity_engine::simulation::animation::skeleton::{JointPose, Skeleton};
use concinnity_engine::transform::{
    IDENTITY, Mat4, euler_yxz_from_quat, mat4_affine_inverse, mat4_mul,
};
use gltf::animation::Property;
use std::collections::{HashMap, HashSet};

use crate::import::gltf_source::GltfDoc;

// How far two bind transforms may differ and still count as the same, as a
// fraction of the matrix's own scale and of the skeleton's size.
const BIND_TOLERANCE: f32 = 1.0e-4;

// A node's local transform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Trs {
    pub translation: [f32; 3],
    pub rotation: Quat,
    pub scale: [f32; 3],
}

impl Trs {
    fn of(node: &gltf::Node<'_>) -> Self {
        let (translation, rotation, scale) = node.transform().decomposed();
        Self {
            translation,
            rotation,
            scale,
        }
    }

    // Whether a child's transform composed under this one is still a
    // translation, rotation and scale.
    fn folds(&self) -> bool {
        let [x, y, z] = self.scale;
        let tolerance = 1.0e-5 * x.abs();
        (x - y).abs() <= tolerance && (x - z).abs() <= tolerance
    }

    // `child` expressed in this transform's parent space. Exact when `folds`.
    fn apply(&self, child: &Self) -> Self {
        let offset = quat_rotate(self.rotation, vec3::scale(child.translation, self.scale[0]));
        Self {
            translation: vec3::add(self.translation, offset),
            rotation: quat_mul(self.rotation, child.rotation),
            scale: vec3::scale(child.scale, self.scale[0]),
        }
    }
}

// Where one joint sits: its node's rest transform, under the folded transform
// of the plain nodes between it and its parent joint.
pub(super) struct JointFrame {
    above: Option<Trs>,
    pub(super) rest: Trs,
}

impl JointFrame {
    // The joint pose its node's local transform `local` gives.
    pub(super) fn pose(&self, local: &Trs) -> JointPose {
        let t = self.above.map_or(*local, |above| above.apply(local));
        JointPose {
            translation: t.translation,
            rotation_deg: euler_yxz_from_quat(t.rotation),
            scale: t.scale,
        }
    }
}

// The skeleton, plus the lookups the vertex and animation importers need.
pub(super) struct ImportedSkeleton {
    pub(super) joints: Vec<SkeletonJoint>,
    // Parallel to `joints`.
    pub(super) frames: Vec<JointFrame>,
    // `remap[j]` is where the skin's joint `j` (a `JOINTS_0` value) sits in
    // `joints`.
    pub(super) remap: Vec<usize>,
    // glTF node index to its place in `joints`.
    pub(super) node_to_joint: HashMap<usize, usize>,
    // Transform the mesh's vertices take before they are skinned to `joints`.
    // `None` leaves them as the file gives them.
    pub(super) vertex_transform: Option<Mat4>,
}

// Parent node of every node that has one.
pub(crate) fn node_parents(document: &gltf::Document) -> HashMap<usize, usize> {
    document
        .nodes()
        .flat_map(|n| {
            let parent = n.index();
            n.children().map(move |c| (c.index(), parent))
        })
        .collect()
}

// Nodes whose own transform some animation moves.
pub(crate) fn animated_nodes(document: &gltf::Document) -> HashSet<usize> {
    document
        .animations()
        .flat_map(|a| {
            a.channels()
                .filter(|c| c.target().property() != Property::MorphTargetWeights)
                .map(|c| c.target().node().index())
                .collect::<Vec<_>>()
        })
        .collect()
}

// The nodes above `node`, nearest first. Bounded by the node count, since a
// malformed file can link its nodes in a ring.
pub(crate) fn ancestors(
    parents: &HashMap<usize, usize>,
    node: usize,
) -> impl Iterator<Item = usize> + '_ {
    std::iter::successors(parents.get(&node).copied(), |n| parents.get(n).copied())
        .take(parents.len())
}

// The nodes that become joints of `skin`'s skeleton: the ones the file names, in
// its order, then every animated or unevenly scaled node above them. Any other
// node above a joint folds into that joint's own transform.
pub(crate) fn skeleton_nodes(document: &gltf::Document, skin: &gltf::Skin<'_>) -> Vec<usize> {
    let nodes: Vec<gltf::Node<'_>> = document.nodes().collect();
    let parents = node_parents(document);
    let animated = animated_nodes(document);
    let mut members: Vec<usize> = skin.joints().map(|n| n.index()).collect();
    let mut seen: HashSet<usize> = members.iter().copied().collect();
    for i in 0..members.len() {
        for node in ancestors(&parents, members[i]) {
            let moves = animated.contains(&node) || !Trs::of(&nodes[node]).folds();
            if moves && seen.insert(node) {
                members.push(node);
            }
        }
    }
    members
}

// Build the skeleton `skin` describes, over its `skeleton_nodes`.
pub(super) fn import_skeleton(
    doc: &GltfDoc,
    skin: &gltf::Skin<'_>,
) -> Result<ImportedSkeleton, String> {
    let document = &doc.doc.document;
    let nodes: Vec<gltf::Node<'_>> = document.nodes().collect();
    let parents = node_parents(document);
    let members = skeleton_nodes(document, skin);
    let skin_joint_count = skin.joints().len();
    if skin_joint_count == 0 {
        return Err("glTF skin has no joints".to_string());
    }
    let member_of: HashMap<usize, usize> =
        members.iter().enumerate().map(|(i, &n)| (n, i)).collect();
    let mut parent_members: Vec<Option<usize>> = Vec::with_capacity(members.len());
    let mut frames: Vec<JointFrame> = Vec::with_capacity(members.len());
    for &node in &members {
        let mut parent = None;
        let mut above: Option<Trs> = None;
        for ancestor in ancestors(&parents, node) {
            if let Some(&p) = member_of.get(&ancestor) {
                parent = (ancestor != node).then_some(p);
                break;
            }
            let outer = Trs::of(&nodes[ancestor]);
            above = Some(above.map_or(outer, |inner| outer.apply(&inner)));
        }
        parent_members.push(parent);
        frames.push(JointFrame {
            above,
            rest: Trs::of(&nodes[node]),
        });
    }

    let (order, remap) = topological_order(&parent_members);
    let joints: Vec<SkeletonJoint> = order
        .iter()
        .map(|&m| {
            let pose = frames[m].pose(&frames[m].rest);
            SkeletonJoint {
                name: nodes[members[m]].name().unwrap_or("").to_string(),
                parent: parent_members[m].map_or(-1, |p| i32::saturating_from(remap[p])),
                translation: pose.translation,
                rotation_deg: pose.rotation_deg,
                scale: pose.scale,
                inverse_bind: None,
            }
        })
        .collect();

    let mut slots: Vec<Option<JointFrame>> = frames.into_iter().map(Some).collect();
    let frames = order.iter().filter_map(|&m| slots[m].take()).collect();
    let node_to_joint = member_of.iter().map(|(&n, &m)| (n, remap[m])).collect();
    let mut skeleton = ImportedSkeleton {
        joints,
        frames,
        remap: remap[..skin_joint_count].to_vec(),
        node_to_joint,
        vertex_transform: None,
    };
    let bind = read_inverse_binds(doc, skin, skin_joint_count)?;
    skeleton.vertex_transform = apply_inverse_binds(&mut skeleton.joints, &skeleton.remap, &bind);
    Ok(skeleton)
}

// One inverse bind matrix per skin joint. A skin that gives none has identity
// matrices: its vertices are already in joint space.
fn read_inverse_binds(
    doc: &GltfDoc,
    skin: &gltf::Skin<'_>,
    count: usize,
) -> Result<Vec<Mat4>, String> {
    let mut out: Vec<Mat4> = match skin
        .reader(|b| doc.buffer_bytes(&b))
        .read_inverse_bind_matrices()
    {
        Some(matrices) => matrices.collect(),
        None if skin.inverse_bind_matrices().is_some() => {
            return Err("glTF skin's inverse bind matrices have no data".to_string());
        }
        None => Vec::new(),
    };
    out.resize(count, IDENTITY);
    Ok(out)
}

// Make `joints` skin the way the file's `bind` matrices ask, returning the
// transform the vertices need first. The engine derives a joint's inverse bind
// from its rest pose, so a file bound in that pose needs at most one transform
// of the whole mesh, such as an armature's scale. A joint bound in some other
// pose also gets its own matrix.
fn apply_inverse_binds(
    joints: &mut [SkeletonJoint],
    remap: &[usize],
    bind: &[Mat4],
) -> Option<Mat4> {
    let skeleton = Skeleton::from_joint_defs(joints);
    let mut world = Vec::new();
    skeleton.world_matrices_into(skeleton.bind_locals(), &mut world);
    let size = world
        .iter()
        .map(|m| vec3::length([m[3][0], m[3][1], m[3][2]]))
        .fold(0.0_f32, f32::max)
        .max(BIND_TOLERANCE);

    // What each joint does to a vertex at rest.
    let at_rest: Vec<Mat4> = remap
        .iter()
        .zip(bind)
        .map(|(&j, b)| mat4_mul(world[j], *b))
        .collect();
    let root = (0..remap.len()).min_by_key(|&i| remap[i])?;
    let shared = if invertible(&at_rest[root]) && !same(&at_rest[root], &IDENTITY, size) {
        Some(at_rest[root])
    } else {
        None
    };
    let reference = shared.unwrap_or(IDENTITY);
    let undo = shared.map(mat4_affine_inverse);
    for ((&j, b), rest) in remap.iter().zip(bind).zip(&at_rest) {
        if !same(rest, &reference, size) {
            joints[j].inverse_bind = Some(undo.map_or(*b, |u| mat4_mul(*b, u)));
        }
    }
    shared
}

// Whether `mat4_affine_inverse` can invert `m`.
fn invertible(m: &Mat4) -> bool {
    m.iter().flatten().all(|x| x.is_finite()) && linear_determinant(m).abs() > 1.0e-12
}

// Determinant of the upper 3x3; negative when `m` mirrors.
pub(super) fn linear_determinant(m: &Mat4) -> f32 {
    let column = |c: usize| [m[c][0], m[c][1], m[c][2]];
    vec3::dot(column(0), vec3::cross(column(1), column(2)))
}

// Whether two transforms place a skeleton `size` across alike.
fn same(a: &Mat4, b: &Mat4, size: f32) -> bool {
    let reach = b[..3].iter().flatten().fold(0.0_f32, |m, x| m.max(x.abs()));
    (0..4).all(|c| {
        let tolerance = BIND_TOLERANCE * if c == 3 { size } else { reach };
        (0..3).all(|r| (a[c][r] - b[c][r]).abs() <= tolerance)
    })
}

// Order joint indices so every parent precedes its children, and return the
// inverse remap (skin-joint index -> sorted index). A joint whose parent
// chain cannot be resolved (a cycle, which a valid glTF skin never has) is
// emitted in its original order as a safety fallback so the function always
// returns a total order over every joint.
fn topological_order(parents: &[Option<usize>]) -> (Vec<usize>, Vec<usize>) {
    let n = parents.len();
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut emitted = vec![false; n];

    loop {
        let progress = order.len();
        for (s, parent) in parents.iter().enumerate() {
            if emitted[s] {
                continue;
            }
            let ready = match *parent {
                None => true,
                Some(p) => p >= n || emitted[p],
            };
            if ready {
                emitted[s] = true;
                order.push(s);
            }
        }
        if order.len() == progress {
            break;
        }
    }
    // Stragglers (a cycle): emit in original order rather than dropping them.
    for (s, done) in emitted.iter().enumerate() {
        if !done {
            order.push(s);
        }
    }

    let mut remap = vec![0usize; n];
    for (new_idx, &s) in order.iter().enumerate() {
        remap[s] = new_idx;
    }
    (order, remap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topological_order_keeps_an_already_sorted_chain() {
        let parents = [None, Some(0), Some(1)];
        let (order, remap) = topological_order(&parents);
        assert_eq!(order, vec![0, 1, 2]);
        assert_eq!(remap, vec![0, 1, 2]);
    }

    #[test]
    fn topological_order_sorts_children_after_parents() {
        // A 3-chain authored child-first: joint 0's parent is 1, 1's is 2,
        // 2 is the root. The sorted order must emit 2, then 1, then 0.
        let parents = [Some(1), Some(2), None];
        let (order, remap) = topological_order(&parents);
        assert_eq!(order, vec![2, 1, 0]);
        assert_eq!(remap, vec![2, 1, 0]);
        // Every parent now precedes its child under the remap.
        for (sj, p) in parents.iter().enumerate() {
            if let Some(&p) = p.as_ref() {
                assert!(remap[p] < remap[sj], "parent {p} not before child {sj}");
            }
        }
    }

    #[test]
    fn topological_order_handles_a_forest_with_multiple_roots() {
        // Two independent roots, each with one child.
        let parents = [None, Some(0), None, Some(2)];
        let (order, remap) = topological_order(&parents);
        assert_eq!(order.len(), 4);
        for (sj, p) in parents.iter().enumerate() {
            if let Some(&p) = p.as_ref() {
                assert!(remap[p] < remap[sj]);
            }
        }
    }

    #[test]
    fn topological_order_does_not_drop_joints_in_a_cycle() {
        // A cycle (never valid glTF) must still yield a total order so no
        // joint or its vertex bindings are silently lost.
        let parents = [Some(1), Some(0)];
        let (order, _) = topological_order(&parents);
        assert_eq!(order.len(), 2);
        let mut seen = order;
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1]);
    }

    #[test]
    fn topological_order_treats_an_out_of_range_parent_as_a_root() {
        let parents = [Some(9), Some(0)];
        let (order, remap) = topological_order(&parents);
        assert_eq!(order.len(), 2);
        assert!(remap[0] < remap[1]);
    }
}
