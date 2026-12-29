//! Runtime behavior for the `SkinnedMesh` asset. The authored schema (`SkinnedMesh`,
//! its `SkinnedVertexData` / `SkeletonJoint` / `CharacterCapsule`, and their Defaults) lives
//! above; `SkinnedMesh` is a resource (compiled by cook into the
//! blob's resource stream, no `Component` impl), so this file keeps only the
//! skeleton builder and the model matrix, both built through `animation::skeleton`.

use crate::ecs::{MaterialHandle, PayloadLocator};
use crate::resource::skinned_body::SkinnedBody;
use alloc::string::String;
use alloc::vec::Vec;

fn white() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn first_weight() -> [f32; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

/// One vertex of a skinned mesh. Beyond position / color / uv it carries up
/// to four joint bindings: `joints[k]` indexes the skeleton, `weights[k]` is
/// its blend weight. Weights are normalized at build time.
#[derive(
    Debug,
    Clone,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::blob::BlobForm,
)]
pub struct SkinnedVertexData {
    /// Vertex position `[x, y, z]` in model space.
    pub pos: [f32; 3],
    /// Vertex color `[r, g, b]` in [0, 1]. Defaults to white.
    #[serde(default = "white")]
    pub color: [f32; 3],
    /// Texture coordinates in [0, 1] space. Defaults to [0, 0].
    #[serde(default)]
    pub uv: [f32; 2],
    /// Vertex normal `[x, y, z]` in model space. When omitted, the build
    /// averages the normals of the triangles that share the vertex.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal: Option<[f32; 3]>,
    /// Joint indices this vertex is bound to. Unused slots can be 0.
    #[serde(default)]
    pub joints: [u32; 4],
    /// Blend weights parallel to `joints`. Defaults to fully bound to joint 0.
    #[serde(default = "first_weight")]
    pub weights: [f32; 4],
}

/// One morph-target vertex delta: offsets added to the bind-pose position and
/// normal, scaled by the target's weight at runtime.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::blob::BlobForm,
)]
#[serde(default)]
pub struct MorphDelta {
    /// Position offset `[x, y, z]` in model space.
    pub position: [f32; 3],
    /// Normal offset; the deformed normal is re-normalized after adding it.
    pub normal: [f32; 3],
}

/// One joint of a skeleton's bind pose.
#[derive(
    Debug,
    Clone,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
)]
#[serde(default)]
pub struct SkeletonJoint {
    /// Human-readable joint name (animation tracks may reference it later).
    pub name: String,
    /// Parent joint index, or -1 for a root. Parents must appear before their
    /// children in the `skeleton` list.
    #[asset(default = -1)]
    pub parent: i32,
    /// Local bind translation relative to the parent.
    pub translation: [f32; 3],
    /// Local bind rotation, Euler degrees [pitch, yaw, roll], YXZ order.
    pub rotation_deg: [f32; 3],
    /// Local bind scale.
    #[asset(default = [1.0, 1.0, 1.0])]
    pub scale: [f32; 3],
    /// Column-major matrix taking a mesh-space vertex into the joint's own
    /// space. Omitted, it is the inverse of the joint's pose above, so the
    /// mesh rests exactly as its vertices are given. Set it when the vertices
    /// were bound in a different pose from the one the joints rest in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inverse_bind: Option<[[f32; 4]; 4]>,
}

/// The runtime form of a skinned mesh ([`cook::SkinnedMesh`] is the authored
/// one): everything but the skeleton, which the build compiles into the mesh's
/// payload with its geometry.
///
/// [`cook::SkinnedMesh`]: crate::components::cook::SkinnedMesh
///
/// ```rust
/// # use concinnity_engine::components::SkinnedMesh;
/// SkinnedMesh {
///     position: [0.0, 1.0, 0.0],
///     ..Default::default()
/// };
/// ```
#[derive(
    Debug,
    Default,
    Clone,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::blob::BlobForm,
)]
#[serde(default)]
pub struct SkinnedMesh {
    /// Optional path to a `.glb` / `.gltf` / `.fbx` file. When set, the
    /// build imports `vertices` / `indices` / `skeleton` from it; an
    /// inline-authored mesh leaves this empty.
    #[asset(file)]
    pub source: String,
    /// Which skinned mesh of `source` to import, in file declaration order
    /// (default 0). A character split into several meshes bound to one
    /// skeleton (body, hair, clothes) needs one `SkinnedMesh` per part, each
    /// naming its own index.
    pub skin_index: u32,
    /// Which primitive of that mesh to import, counted from 0. Omitted, every
    /// primitive is merged into one mesh. A mesh that uses several materials
    /// needs one `SkinnedMesh` per primitive. glTF sources only.
    pub primitive_index: Option<u32>,
    /// Which 16-bit-indexable chunk of the imported geometry to take, for
    /// geometry over 65,536 vertices. Omitted, the geometry must fit whole.
    /// glTF sources only.
    pub chunk_index: Option<u32>,
    /// Skinned vertex list.
    pub vertices: Vec<SkinnedVertexData>,
    /// Triangle index list.
    pub indices: Vec<u16>,
    /// Morph-target names, one per target, in target order. Filled from the
    /// source file's target names when importing; empty for a mesh without
    /// morph targets.
    pub morph_target_names: Vec<String>,
    /// Dense morph-target deltas, target-major: entry `t * vertex_count + v`
    /// is target `t`'s delta for vertex `v`. Length must be
    /// `morph_target_names.len() * vertices.len()`. An [Animation](#animation)
    /// with a `morph_track` drives the per-target weights at runtime.
    pub morph_deltas: Vec<MorphDelta>,
    /// [Material](#material); provides the albedo texture plus lighting
    /// parameters.
    pub material: Option<MaterialHandle>,
    /// World-space position.
    pub position: [f32; 3],
    /// World rotation, Euler degrees [pitch, yaw, roll], YXZ order.
    pub rotation_deg: [f32; 3],
    /// World scale.
    pub scale: [f32; 3],
    /// Number of level-of-detail versions to generate, including the original.
    /// `1` (the default) generates none; values are clamped to `[1, 8]`.
    pub lod_levels: u32,
    /// Camera distances at which to switch to each lower-detail version. When
    /// non-empty, must have exactly `lod_levels - 1` entries; empty lets the
    /// build choose defaults.
    #[serde(default)]
    pub lod_distances: Vec<f32>,
    /// How many runtime copies of this mesh may exist at once beyond the
    /// authored one. `0` (the default) means the mesh is not runtime-spawnable.
    /// A non-zero value pre-reserves that many extra instance slots at load: the
    /// engine appends that many hidden bind-pose copies to the skinned geometry
    /// so a runtime spawn can claim one without growing any GPU buffer, and a
    /// despawn returns it to the pool. Spawns past the reserve are dropped (a
    /// warning is logged). Capped at 4096.
    pub max_instances: u32,
    /// Optional character capsule. When set, the mesh collides with the
    /// scene as a kinematic character and is moved by the root motion of its
    /// [Animation](#animation) clips (those with `root_motion` set): the
    /// capsule slides along obstacles and settles under gravity, and the
    /// rendered mesh follows it. The capsule stands on the mesh origin (its
    /// feet), centered `half_height + radius` above it. A
    /// [Behavior](#behavior) reads where it has moved to with `position` and
    /// moves it with `set_transform`.
    pub capsule: Option<CharacterCapsule>,
    /// Injected at load time from the compiled blob payload.
    #[serde(skip)]
    pub locator: Option<PayloadLocator>,
}

/// A skeletally animated mesh placed directly in the world.
///
/// Unlike a [Mesh](#mesh), it carries its own transform and a `skeleton`, and
/// each vertex is bound to up to four joints. An [Animation](#animation)
/// targeting it deforms it; without one it renders in its bind pose.
///
/// Geometry and skeleton are authored inline (`vertices`, `indices`,
/// `skeleton`), generated from a `body`, or imported with `source` from a
/// `.glb`, `.gltf` or binary `.fbx` file, along with glTF morph targets. A
/// [`CharacterModel`](#charactermodel) is the usual way to declare a character
/// that has a source file.
///
/// A vertex with no `normal` takes the average of its triangles'. Tangents are
/// computed at build time.
///
/// ```rust
/// # use concinnity_engine::components::{SkinnedMesh, cook};
/// cook::SkinnedMesh {
///     mesh: SkinnedMesh {
///         position: [0.0, 1.0, 0.0],
///         ..Default::default()
///     },
///     ..Default::default()
/// };
/// ```
#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize, crate::ecs::AssetFields)]
#[serde(default)]
pub struct SkinnedMeshArgs {
    /// The mesh's own fields, authored at the same level as `skeleton`.
    #[serde(flatten)]
    pub mesh: SkinnedMesh,
    /// The joints the vertices' `joints` index, parents before their children.
    /// Filled from `source` when importing; empty for a mesh with no skeleton.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub skeleton: Vec<SkeletonJoint>,
    /// A body for the build to generate `vertices` and `indices` from, bound to
    /// `skeleton` or to the ready-made one the body names.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body: Option<SkinnedBody>,
}

/// The slice of a source file one `SkinnedMesh` imports.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(default)]
pub struct SkinSelector {
    /// See [`SkinnedMesh::skin_index`].
    pub skin_index: u32,
    /// See [`SkinnedMesh::primitive_index`].
    pub primitive_index: Option<u32>,
    /// See [`SkinnedMesh::chunk_index`].
    pub chunk_index: Option<u32>,
}

impl SkinSelector {
    /// The whole of the `skin_index`-th skinned mesh.
    pub fn whole(skin_index: u32) -> Self {
        Self {
            skin_index,
            ..Self::default()
        }
    }
}

impl SkinnedMesh {
    /// The slice of `source` this mesh imports.
    pub fn selector(&self) -> SkinSelector {
        SkinSelector {
            skin_index: self.skin_index,
            primitive_index: self.primitive_index,
            chunk_index: self.chunk_index,
        }
    }
}

/// A kinematic character capsule for a [`SkinnedMesh`](#skinnedmesh), in world
/// units (after the mesh's `scale`).
#[derive(
    Debug,
    Clone,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
    crate::blob::BlobForm,
)]
#[serde(default)]
pub struct CharacterCapsule {
    /// Half-height of the capsule's cylindrical section.
    #[asset(default = 0.5)]
    pub half_height: f32,
    /// Capsule radius.
    #[asset(default = 0.3)]
    pub radius: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vertex_with_only_a_position_binds_fully_to_its_first_joint() {
        // Importers emit position-only vertices for unweighted geometry; the
        // defaults have to make that render white and rigid rather than black
        // and collapsed to the origin.
        let v: SkinnedVertexData = crate::test_support::from_json(r#"{"pos":[1,2,3]}"#);
        assert_eq!(v.pos, [1.0, 2.0, 3.0]);
        assert_eq!(v.color, [1.0, 1.0, 1.0]);
        assert_eq!(v.uv, [0.0, 0.0]);
        assert_eq!(v.joints, [0, 0, 0, 0]);
        assert_eq!(v.weights, [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn a_blank_joint_is_a_root() {
        let joint: SkeletonJoint = crate::test_support::from_json("{}");
        assert_eq!(joint.parent, -1);
    }
}

impl SkinnedMesh {
    /// Column-major world matrix built from the mesh's transform, in the same
    /// construction order (scale, YXZ rotation, translate) as `Prop::model_matrix`.
    pub fn model_matrix(&self) -> [[f32; 4]; 4] {
        crate::transform::trs_matrix(self.position, self.rotation_deg, self.scale)
    }
}

#[cfg(test)]
mod runtime_tests {
    use super::*;

    #[test]
    fn model_matrix_places_translation_in_last_column() {
        let mesh = SkinnedMesh {
            position: [2.0, 3.0, 4.0],
            scale: [1.0, 1.0, 1.0],
            ..SkinnedMesh::default()
        };
        let m = mesh.model_matrix();
        // Column-major: the translation lives in the last column, identity
        // scale keeps the diagonal at 1.
        assert_eq!([m[3][0], m[3][1], m[3][2]], [2.0, 3.0, 4.0]);
        assert_eq!(m[3][3], 1.0);
        assert_eq!(m[0][0], 1.0);
    }
}
