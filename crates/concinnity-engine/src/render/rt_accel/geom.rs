//! GPU-free builders for the ray-tracing geometry table plus the dynamic-update
//! mode ladder, shared by the backends that hardware-ray-trace reflections. Each
//! backend fills its own `RtGeomEntry` table from the participating draw set;
//! the per-entry packing (index slice, resolved shared-pool texture indices,
//! material, model matrix) is identical across backends and lives here. The
//! per-backend TLAS instance transform (`MTLPackedFloat4x3` / `VkTransformMatrixKHR`
//! / DXR `[f32; 12]`) is a real hardware type and stays in each backend.

use crate::gfx::mesh_payload::Vertex;
use crate::gfx::render_types::{
    DrawObject, InstancedCluster, MaterialUniforms, RtGeomEntry, SkinnedDrawObject,
    albedo_pool_index, normal_pool_index,
};
use concinnity_core::math::SaturatingFrom;

// Marks a `RtGeomEntry.normal_index` as skinned, so the trace fetches from the
// deformed and skinned index buffers. Matches each backend's RT-hit shader.
pub(crate) const RT_SKINNED_FLAG: u32 = 0x8000_0000;

/// Bytes to allocate for the shared u32 skinned index buffer holding
/// `index_count` indices. One index per word, so the only rounding left is the
/// floor: no backend accepts a zero-length buffer.
pub fn skinned_index_buffer_bytes(index_count: usize) -> usize {
    (index_count * size_of::<u32>()).max(4)
}

/// Bytes to allocate for one buffer of the skin fold's deformed ring, which
/// holds every skinned vertex deformed into a [`Vertex`]. Never zero-length,
/// for the same reason as [`skinned_index_buffer_bytes`].
pub fn deformed_vertex_buffer_bytes(vertex_count: usize) -> usize {
    vertex_count.max(1) * size_of::<Vertex>()
}

/// How the scene acceleration structure is kept current when props move.
/// Selected once at init from the launch's `--rt-dynamic` request; `Auto` is
/// the shipping behavior and what an unset request resolves to.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum RtDynamicMode {
    /// Build once, never update. Forces a static BVH even if props move: the
    /// pre-dynamic behavior, kept as a fast path / diagnostic (`off`).
    Off,
    /// Default. Rebuild the TLAS + table (the static BLAS kept) only on the frames
    /// a participating transform actually changed. Static scenes never rebuild,
    /// so they pay only a cheap per-frame matrix compare.
    #[default]
    Auto,
    /// Rebuild every draw-object BLAS, build every skinned BLAS from scratch
    /// rather than refitting, and rebuild the TLAS + table, every frame, dirty or
    /// not; only the instanced-cluster BLAS are kept. Diagnostic (`rebuild`); the
    /// most expensive path.
    Rebuild,
    /// Update the TLAS + table every frame, dirty or not, refitting or
    /// rebuilding it as `Auto` would. Diagnostic (`tlas`); the same GPU work
    /// `Auto` does, minus the dirty gate.
    Tlas,
}

impl RtDynamicMode {
    /// Every mode, in `--rt-dynamic` order.
    pub const ALL: [Self; 4] = [Self::Off, Self::Auto, Self::Rebuild, Self::Tlas];

    /// The name `--rt-dynamic` gives the mode.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Rebuild => "rebuild",
            Self::Tlas => "tlas",
        }
    }

    /// Whether this mode updates the BVH after the initial build at all.
    pub fn is_dynamic(self) -> bool {
        self != Self::Off
    }
}

// The shared-pool (albedo, normal) indices for a draw, matching the bindless
// main pass; the flat-normal fallback sits at `texture_count`.
pub(crate) fn pool_indices(
    texture_slot: usize,
    normal_map_slot: usize,
    texture_count: u32,
) -> (u32, u32) {
    (
        albedo_pool_index(texture_slot, texture_count),
        normal_pool_index(normal_map_slot, texture_count),
    )
}

// The shared body of the three entry builders: everything but where the mesh
// slice, the transform, and the skinned flag come from.
fn entry(
    index_offset: u32,
    base_vertex: u32,
    model: [[f32; 4]; 4],
    albedo_index: u32,
    normal_index: u32,
    material: &MaterialUniforms,
) -> RtGeomEntry {
    RtGeomEntry {
        index_offset,
        base_vertex,
        albedo_index,
        normal_index,
        tint: material.tint,
        roughness: material.roughness,
        metallic: material.metallic,
        emissive: material.emissive,
        model,
        emissive_map_index: material.emissive_map_index,
        far_canopy: material.far_field.canopy,
        orm_map_index: material.orm_map_index,
        _pad: 0,
    }
}

/// Build the geometry-table entry for one static draw object.
pub fn geom_entry(obj: &DrawObject, texture_count: u32) -> RtGeomEntry {
    let (albedo_index, normal_index) =
        pool_indices(obj.texture_slot, obj.normal_map_slot, texture_count);
    entry(
        u32::saturating_from(obj.index_offset),
        obj.base_vertex.cast_unsigned(),
        obj.model,
        albedo_index,
        normal_index,
        &obj.material,
    )
}

/// Build the geometry-table entry for one instance of an instanced cluster: the
/// cluster's shared mesh slice + material, with this instance's transform. Cluster
/// geometry uses `base_vertex` 0 (its indices are already absolute).
pub fn cluster_geom_entry(
    cluster: &InstancedCluster,
    model: [[f32; 4]; 4],
    texture_count: u32,
) -> RtGeomEntry {
    let (albedo_index, normal_index) =
        pool_indices(cluster.texture_slot, cluster.normal_map_slot, texture_count);
    entry(
        u32::saturating_from(cluster.index_offset),
        0,
        model,
        albedo_index,
        normal_index,
        &cluster.material,
    )
}

/// Build the geometry-table entry for one skinned object. The skinned BLAS is
/// baked from the posed (model-space) deformed buffer with absolute u16 indices,
/// so `base_vertex` is 0 and the model matrix brings the hit to world space. The
/// skinned flag is OR'd into `normal_index` so the trace fetches from the
/// deformed / u16 buffers. Albedo / normal resolve through the shared pool by the
/// object's `texture_slot` / `normal_map_slot`, so skinned hits shade textured
/// like static ones (the flag bit lives above any valid pool index).
pub fn skinned_geom_entry(obj: &SkinnedDrawObject, texture_count: u32) -> RtGeomEntry {
    let (albedo_index, normal_index) =
        pool_indices(obj.texture_slot, obj.normal_map_slot, texture_count);
    entry(
        u32::saturating_from(obj.index_offset),
        0,
        obj.model,
        albedo_index,
        normal_index | RT_SKINNED_FLAG,
        &obj.material,
    )
}

/// Pack a column-major model matrix into the 3x4 row-major affine transform a
/// Vulkan or DirectX TLAS instance carries (`VkTransformMatrixKHR` and the DXR
/// instance `Transform` are byte-identical). Row r holds `[m_r0 m_r1 m_r2 m_r3]`,
/// and math element (r, c) sits at `model[c][r]`.
pub fn pack_row_major_3x4(model: [[f32; 4]; 4]) -> [f32; 12] {
    [
        model[0][0],
        model[1][0],
        model[2][0],
        model[3][0],
        model[0][1],
        model[1][1],
        model[2][1],
        model[3][1],
        model[0][2],
        model[1][2],
        model[2][2],
        model[3][2],
    ]
}

/// The visibility bit every TLAS instance carries, which a ray tracing the
/// whole scene matches.
pub const RT_MASK_SCENE: u8 = 0x01;
/// The visibility bit a planet ground tile adds: the far reflection ray, which
/// continues past the mesh reach, traces only instances carrying it. Mirrors
/// `RT_MASK_GROUND` in `rt_types.hlsl`.
pub const RT_MASK_GROUND: u8 = 0x02;

/// The visibility mask of an instance, `ground` when it is a planet ground
/// tile.
pub fn instance_mask(ground: bool) -> u8 {
    if ground {
        RT_MASK_SCENE | RT_MASK_GROUND
    } else {
        RT_MASK_SCENE
    }
}

/// What a TLAS instance carries besides its transform and BLAS: its custom
/// index, which indexes the geometry table, and its visibility mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstanceTag {
    /// The geometry-table index.
    pub id: u32,
    /// The visibility mask.
    pub mask: u8,
}

/// A TLAS instance's custom index (the low 24 bits, which index the geometry
/// table) packed with its visibility mask (the high 8 bits).
pub fn instance_id_and_mask(tag: InstanceTag) -> u32 {
    (tag.id & 0x00FF_FFFF) | (u32::from(tag.mask) << 24)
}

/// True when any participating object's current model matrix differs from the one
/// baked into the live TLAS. Pure (no GPU) so the dirty gate is unit-testable.
pub fn models_dirty(cached: &[[[f32; 4]; 4]], current: &[[[f32; 4]; 4]]) -> bool {
    cached.len() != current.len() || cached.iter().zip(current).any(|(a, b)| a != b)
}

#[cfg(test)]
mod tests {
    use super::*;

    use alloc::vec::Vec;
    // One u32 index per word, and never a zero-length allocation.
    // A ring buffer holds every deformed vertex, so a mesh that grows on reload
    // needs a larger one; an empty set still gets one vertex.
    #[test]
    fn deformed_buffer_holds_every_vertex() {
        assert_eq!(deformed_vertex_buffer_bytes(0), 56);
        assert_eq!(deformed_vertex_buffer_bytes(7), 7 * 56);
        assert!(deformed_vertex_buffer_bytes(10) > deformed_vertex_buffer_bytes(7));
    }

    #[test]
    fn skinned_index_buffer_holds_one_word_per_index() {
        assert_eq!(skinned_index_buffer_bytes(0), 4);
        assert_eq!(skinned_index_buffer_bytes(1), 4);
        assert_eq!(skinned_index_buffer_bytes(3), 12);
        for count in 0..64usize {
            let bytes = skinned_index_buffer_bytes(count);
            assert!(
                bytes >= count * 4,
                "{count}: {bytes} cannot hold the indices"
            );
            assert_eq!(bytes % 4, 0, "{count}: {bytes} is not whole words");
        }
    }

    #[test]
    fn an_entry_carries_the_far_field_its_ground_shades_with() {
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let mut material = MaterialUniforms::DEFAULT;
        assert_eq!(entry(0, 0, identity, 0, 0, &material).far_canopy, 0);
        material.far_field = crate::gfx::render_types::FarFieldTint::of(0x0001_0200);
        assert_eq!(
            entry(0, 0, identity, 0, 0, &material).far_canopy,
            0x0001_0200
        );
    }

    #[test]
    fn an_entry_carries_the_maps_that_scale_its_scalars() {
        let material = MaterialUniforms {
            emissive_map_index: 3,
            orm_map_index: 5,
            ..MaterialUniforms::DEFAULT
        };
        let e = entry(0, 0, crate::transform::IDENTITY, 0, 0, &material);
        assert_eq!((e.emissive_map_index, e.orm_map_index), (3, 5));
    }

    #[test]
    fn the_row_major_pack_transposes_a_column_major_model() {
        // A column-major model with a known translation column [10, 20, 30]: the
        // translation is the last entry of each 4-wide row.
        let model = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [10.0, 20.0, 30.0, 1.0],
        ];
        assert_eq!(
            pack_row_major_3x4(model),
            [
                1.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 20.0, 0.0, 0.0, 1.0, 30.0
            ]
        );
    }

    #[test]
    fn the_row_major_pack_preserves_a_rotation_shear() {
        // Distinct values in every cell, so a row/column swap is detectable.
        let model = [
            [1.0, 2.0, 3.0, 0.0],
            [4.0, 5.0, 6.0, 0.0],
            [7.0, 8.0, 9.0, 0.0],
            [10.0, 11.0, 12.0, 1.0],
        ];
        assert_eq!(
            pack_row_major_3x4(model),
            [
                1.0, 4.0, 7.0, 10.0, 2.0, 5.0, 8.0, 11.0, 3.0, 6.0, 9.0, 12.0
            ]
        );
    }

    #[test]
    fn the_instance_id_keeps_24_bits_under_its_mask() {
        let tag = |id, mask| InstanceTag { id, mask };
        assert_eq!(instance_id_and_mask(tag(7, 0xFF)), 0xFF00_0007);
        assert_eq!(instance_id_and_mask(tag(0x00FF_FFFF, 0xFF)), 0xFFFF_FFFF);
        assert_eq!(instance_id_and_mask(tag(7, RT_MASK_SCENE)), 0x0100_0007);
        // An id past 24 bits cannot spill into the mask.
        assert_eq!(instance_id_and_mask(tag(0x0100_0002, 0xFF)), 0xFF00_0002);
    }

    #[test]
    fn a_ground_tile_alone_answers_the_far_ray() {
        // A ray tracing the scene (all bits) meets any instance with a bit
        // set; the far ray (the ground bit) meets the ground alone.
        assert_ne!(instance_mask(false), 0);
        assert_ne!(instance_mask(true), 0);
        assert_eq!(instance_mask(false) & RT_MASK_GROUND, 0);
        assert_ne!(instance_mask(true) & RT_MASK_GROUND, 0);
    }

    #[test]
    fn the_ground_mask_matches_the_shader() {
        let src = crate::render::shader::embedded::RT_TYPES;
        assert_eq!(
            crate::render::shader::consts::uint(src, "RT_MASK_GROUND"),
            usize::from(RT_MASK_GROUND)
        );
    }

    #[test]
    fn only_off_stops_updating_the_bvh() {
        assert_eq!(RtDynamicMode::default(), RtDynamicMode::Auto);
        assert!(RtDynamicMode::Auto.is_dynamic());
        assert!(RtDynamicMode::Rebuild.is_dynamic());
        assert!(RtDynamicMode::Tlas.is_dynamic());
        assert!(!RtDynamicMode::Off.is_dynamic());
    }

    #[test]
    fn pool_indices_share_one_handle_indexed_pool() {
        use crate::gfx::render_types::NO_NORMAL_MAP_SLOT;
        // Albedo and a real normal map both index the shared pool by their own
        // handle. 5 real textures; the flat-normal fallback sits at slot 5.
        assert_eq!(pool_indices(2, 1, 5), (2, 1));
        // Out-of-range real slots clamp to the last real texture (4).
        assert_eq!(pool_indices(9, 9, 5), (4, 4));
        // A draw with no normal map addresses the flat-normal fallback slot.
        assert_eq!(pool_indices(2, NO_NORMAL_MAP_SLOT, 5), (2, 5));
    }

    #[test]
    fn models_dirty_detects_a_changed_transform() {
        let a = [[
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]];
        let mut b = a;
        assert!(!models_dirty(&a, &b));
        b[0][3][0] = 5.0;
        assert!(models_dirty(&a, &b));
        // A length change is dirty.
        assert!(models_dirty(&a, &[]));
    }

    #[test]
    fn skinned_flag_is_bit_31_and_masks_back_to_the_pool_index() {
        // The flag occupies the top bit; the shader recovers the real bindless
        // normal index with `normal_index & ~RT_SKINNED_FLAG`. Mirror both here.
        assert_eq!(RT_SKINNED_FLAG, 1u32 << 31);
        for normal_index in [0u32, 1, 5, 96, 1000] {
            let flagged = normal_index | RT_SKINNED_FLAG;
            assert_ne!(flagged & RT_SKINNED_FLAG, 0, "flag set");
            assert_eq!(flagged & !RT_SKINNED_FLAG, normal_index, "masks back");
        }
        // Realistic bindless pool indices never reach the flag bit, so a static
        // entry's normal index is never misread as skinned.
        assert_eq!(0x60_u32 & RT_SKINNED_FLAG, 0);
    }

    #[test]
    fn skinned_geom_entry_flags_and_zeroes_base_vertex() {
        use crate::gfx::render_types::{MaterialUniforms, SkinnedDrawObject};
        let material = MaterialUniforms {
            tint: [0.2, 0.4, 0.6],
            roughness: 0.3,
            metallic: 0.5,
            emissive: [0.1, 0.0, 0.0],
            ..MaterialUniforms::DEFAULT
        };
        let obj = SkinnedDrawObject {
            vertex_base: 7,
            vertex_count: 100,
            index_offset: 42,
            index_count: 300,
            model: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [3.0, 4.0, 5.0, 1.0],
            ],
            texture_slot: 9,
            normal_map_slot: 3,
            material,
            visible: true,
            joint_count: 12,
            local_bb_min: [-1.0, -1.0, -1.0],
            local_bb_max: [1.0, 1.0, 1.0],
            lod_alternates: Vec::new(),
        };
        let texture_count = 12u32;
        let e = skinned_geom_entry(&obj, texture_count);
        // The skinned BLAS bakes absolute indices, so base_vertex is folded to 0.
        assert_eq!(e.base_vertex, 0);
        // The skinned flag is set; masking it off recovers the real shared-pool
        // index, computed the same way as a static draw (so skinned hits texture).
        assert_ne!(e.normal_index & RT_SKINNED_FLAG, 0);
        let (exp_albedo, exp_normal) =
            pool_indices(obj.texture_slot, obj.normal_map_slot, texture_count);
        assert_eq!(e.albedo_index, exp_albedo);
        assert_eq!(e.normal_index & !RT_SKINNED_FLAG, exp_normal);
        // Material + index offset carry through; the model lifts the hit to world.
        assert_eq!(e.index_offset, 42);
        assert_eq!(e.tint, [0.2, 0.4, 0.6]);
        assert_eq!(e.model[3], [3.0, 4.0, 5.0, 1.0]);
    }

    // A static draw's entry carries the mesh slice as authored: the index
    // offset and the base vertex both come from the draw, because static
    // indices are relative to the shared vertex buffer.
    #[test]
    fn a_static_entry_keeps_the_draws_own_mesh_slice() {
        let obj = crate::test_support::draw_object();
        let texture_count = 12u32;
        let e = geom_entry(&obj, texture_count);

        assert_eq!(e.index_offset, u32::saturating_from(obj.index_offset));
        assert_eq!(e.base_vertex, obj.base_vertex.cast_unsigned());
        // Nothing about a static draw is skinned, so the flag bit stays clear
        // and the shader reads the static u32 index buffer.
        assert_eq!(e.normal_index & RT_SKINNED_FLAG, 0);
        let (albedo, normal) = pool_indices(obj.texture_slot, obj.normal_map_slot, texture_count);
        assert_eq!((e.albedo_index, e.normal_index), (albedo, normal));
        assert_eq!(e.model, obj.model);
        assert_eq!(e.tint, obj.material.tint);
        assert_eq!(e.roughness, obj.material.roughness);
    }

    // A cluster instance shares the cluster's mesh slice and material but
    // carries its own transform, and its indices are already absolute, so the
    // base vertex folds to zero the way the skinned path's does.
    #[test]
    fn a_cluster_instance_zeroes_the_base_vertex_and_takes_its_own_model() {
        use crate::gfx::render_types::{InstancedCluster, MaterialUniforms};
        let cluster = InstancedCluster {
            vertex_offset: 64,
            vertex_count: 24,
            index_offset: 36,
            index_count: 36,
            texture_slot: 4,
            normal_map_slot: 2,
            material: MaterialUniforms {
                tint: [0.9, 0.8, 0.7],
                roughness: 0.25,
                ..MaterialUniforms::DEFAULT
            },
            cluster_bb_min: [-1.0; 3],
            cluster_bb_max: [1.0; 3],
            local_bb_min: [-1.0; 3],
            local_bb_max: [1.0; 3],
            cull_distance: 0.0,
            instances: Vec::new(),
            lod_alternates: Vec::new(),
        };
        let model = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [8.0, 9.0, 10.0, 1.0],
        ];
        let texture_count = 12u32;
        let e = cluster_geom_entry(&cluster, model, texture_count);

        assert_eq!(e.base_vertex, 0, "cluster indices are already absolute");
        assert_eq!(e.index_offset, u32::saturating_from(cluster.index_offset));
        assert_eq!(
            e.model, model,
            "the instance's own transform, not the cluster's"
        );
        assert_eq!(e.normal_index & RT_SKINNED_FLAG, 0);
        let (albedo, normal) =
            pool_indices(cluster.texture_slot, cluster.normal_map_slot, texture_count);
        assert_eq!((e.albedo_index, e.normal_index), (albedo, normal));
        assert_eq!(e.tint, [0.9, 0.8, 0.7]);
        assert_eq!(e.roughness, 0.25);
    }
}
