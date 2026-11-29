//! The grass pass's blocks: the per-frame parameters every grass stage reads
//! and the layers inside them, one visible blade as the kernel appends it, the
//! draw arguments the kernel fills, the bend pass's parameters, and the drawn
//! planet tiles the kernel grows blades on. Match `GrassParams` / `GrassLayer`
//! / `GrassBlade` / `GrassBendParams` / `PlanetGrassTile` in
//! `shaders/grass.hlsl`.

use super::ground::GroundRuleGpu;
use crate::render::environment::grass::lod::GRASS_REGION_COUNT;
#[cfg(test)]
use crate::render::environment::grass::lod::{
    GRASS_LOD_VERTEX_STRIDE, GRASS_LOD_VERTICES, region_level,
};
#[cfg(test)]
use concinnity_core::math::SaturatingFrom;

/// Draw-argument slots the args buffer holds. The kernel fills one each frame
/// and resets the other for the next, so no separate clear runs.
pub const GRASS_ARGS_SLOTS: usize = 2;

/// Bytes in one record of non-indexed draw arguments, the layout Metal,
/// DirectX and Vulkan share: vertex count, instance count, first vertex, first
/// instance.
pub const GRASS_ARGS_STRIDE: usize = 16;

/// Bytes in one slot: one draw per region, the detail levels coarsening in
/// order, then the band, then one record whose first word counts the blades
/// the coarsest level and the band reserved together in the span they share
/// (see [`GRASS_SPAN_COUNT`](crate::render::environment::grass::lod::GRASS_SPAN_COUNT)).
const GRASS_ARGS_SLOT_BYTES: usize = (GRASS_REGION_COUNT + 1) * GRASS_ARGS_STRIDE;

/// Bytes in the whole args buffer.
pub const GRASS_ARGS_BYTES: usize = GRASS_ARGS_SLOTS * GRASS_ARGS_SLOT_BYTES;

/// Most grass layers one frame grows: the layers within reach of the camera,
/// in the order the world declares them.
pub const MAX_GRASS_LAYERS: usize = 16;

/// One grass layer as a frame's kernel and draws read it: the terrain it roots
/// in and the look of its blades. 128 bytes, every member in its own 16-byte
/// row.
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct GrassLayerGpu {
    /// The terrain's ground rectangle: min x, min z, max x, max z.
    pub rect: [f32; 4],
    /// World height of the terrain's base.
    pub base_y: f32,
    /// Lowest ground on the terrain, world height.
    pub min_y: f32,
    /// Highest ground on the terrain, world height.
    pub max_y: f32,
    /// Grid cells along each side of the terrain.
    pub grid_resolution: u32,
    /// Index of the terrain's first height in the heights buffer.
    pub heights_offset: u32,
    /// Index of the mask's first texel in the mask buffer.
    pub mask_offset: u32,
    /// Mask width in the low 16 bits, height in the high 16; 0 for no mask.
    pub mask_size: u32,
    /// Salts the layer's placement hashes, so layers sharing a terrain grow
    /// their own blades.
    pub seed: u32,
    /// Mean blade height, in meters.
    pub height: f32,
    /// Height variation as a fraction of `height`.
    pub height_variance: f32,
    /// Blade width at the root, in meters.
    pub width: f32,
    /// Clump diameter, in meters.
    pub clump_size: f32,
    /// Resistance to bending, in [0, 1].
    pub stiffness: f32,
    /// Hue and brightness variation, in [0, 1].
    pub color_variation: f32,
    /// Edge of one cell, in meters.
    pub cell_size: f32,
    /// Cells along each tile edge.
    pub cells_per_side: u32,
    /// Linear RGB at the root.
    pub root_color: [f32; 3],
    /// How far, in meters, a blade can reach from its root in any direction:
    /// its tallest height, bent any way, plus half its widest width.
    pub reach: f32,
    /// Linear RGB at the tip.
    pub tip_color: [f32; 3],
    /// How far the field's color drifts across hundreds of meters, in [0, 1].
    pub macro_variation: f32,
    /// How strongly blades crowd toward their clump's center, in [0, 1].
    pub clumping: f32,
    /// The side-on and top-down axes of the ellipse the blades' projection
    /// along a direct light follows
    /// ([`projection_axes`](crate::render::environment::grass::canopy::projection_axes)).
    pub light_projection: [f32; 2],
    /// The blade layers a view ray straight down crosses
    /// ([`blade_depth`](crate::render::environment::grass::lod::blade_depth)), which the
    /// depth limit thins grazing rays by.
    pub depth: f32,
}

/// Per-frame grass parameters: the camera, the wind, the occlusion test, the
/// detail levels, and the layers in reach. Every member a `float4` row, a run
/// of four scalars, or a whole layer, so the constant-buffer and storage
/// layouts agree on every target.
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::NoUninit, bytemuck::Zeroable)]
#[repr(C)]
pub struct GrassParams {
    /// Camera position the kernel measures distance from.
    pub cam_pos: [f32; 3],
    /// Where the blades end: distance past which no blade is kept.
    pub draw_distance: f32,
    /// The camera's world-space frustum planes, `(normal, d)` with
    /// `dot(normal, p) + d >= 0` inside.
    pub frustum: [[f32; 4]; 6],
    /// Wind direction `[x, z]`, speed and gustiness (see `WindField::gpu_rows`).
    pub wind: [f32; 4],
    /// Inverse gust width; `yzw` unused.
    pub wind_gust: [f32; 4],
    /// The previous frame's view-projection, which the Hi-Z pyramid was built
    /// through, column-major.
    pub prev_vp: [[f32; 4]; 4],
    /// Pyramid base size in texels.
    pub hiz_size: [f32; 2],
    /// Pyramid mip levels.
    pub hiz_mip_count: u32,
    /// 1 when the pyramid holds last frame's depth and tiles are tested
    /// against it.
    pub hiz_enabled: u32,
    /// The first blade of each region: the detail levels', then the band's
    /// (`w`).
    pub lod_base: [u32; 4],
    /// Blades each region holds, in the same order.
    pub lod_capacity: [u32; 4],
    /// Where the second and third levels start, the morph fraction, and the
    /// phase of the hand-off's per-pixel choice
    /// ([`GrassHistory::crossfade_phase`](crate::render::environment::grass::GrassHistory::crossfade_phase)).
    pub lod_distances: [f32; 4],
    /// Thinning's scale (a layer keeps `width * x / distance` of its blades,
    /// at most all), the shrink band, where the blades start handing the
    /// field to the canopy, and where the depth limit takes full effect
    /// ([`GrassLodView::keep`](crate::render::environment::grass::GrassLodView::keep)).
    pub thinning: [f32; 4],
    /// The first of this run's records in the tile buffer.
    pub tile_base: u32,
    /// Records this run reads from the tile buffer, one kernel group row
    /// (dispatch `y`) each.
    pub tile_count: u32,
    /// The tier's cap on blades per pixel times the focal length squared, 0
    /// without one ([`GrassLodView::pixel_blades`](crate::render::environment::grass::GrassLodView::pixel_blades)).
    pub pixel_blades: f32,
    /// Keeps the next member on a 16-byte row.
    pub _pad: u32,
    /// Entries of `layers` in use.
    pub layer_count: u32,
    /// The draw-argument slot this frame fills; the other one is reset.
    pub args_slot: u32,
    /// Edge of one tile of level 0, in meters.
    pub tile_size: f32,
    /// Distance from the camera past which the kernel places no blade: the
    /// draw distance for the view, nearer for the shadow cascade.
    pub cull_distance: f32,
    /// The bend field's window: the cell at its corner this frame (`xy`) and
    /// last frame (`zw`), in field cells.
    pub bend_window: [i32; 4],
    /// Edge of one bend field cell, in meters.
    pub bend_cell_size: f32,
    /// Bend field cells along each side of the window.
    pub bend_resolution: u32,
    /// The half of the bend buffer this frame's field is in; last frame's is
    /// the other.
    pub bend_half: u32,
    /// 1 when the other half holds last frame's field.
    pub bend_prev_valid: u32,
    /// The direction toward the light (`xyz`) and the clock the shadow draw
    /// sways the blades at (`w`); unused outside the shadow block.
    pub shadow_light: [f32; 4],
    /// The planet's center in the simulated frame; unused on terrain.
    pub planet_center: [f32; 3],
    /// Lattice cells of the planet's meadow noise per unit of direction.
    pub planet_density_scale: f32,
    /// What the layers grow on: [`GRASS_GROUND_TERRAIN`] or
    /// [`GRASS_GROUND_PLANET`].
    pub ground: u32,
    /// The first of this run's records in the planet tile buffer.
    pub planet_tile_base: u32,
    /// Records this run reads from the planet tile buffer.
    pub planet_tile_count: u32,
    /// The planet's radius, in meters; 0 on terrain.
    pub planet_radius: f32,
    /// The rows that take a point of the simulated frame, `(x, y, z, 1)`, to
    /// the ground-plane coordinates the wind's gusts are laid out in: the same
    /// place on the ground keeps its coordinates when the frame moves.
    pub wind_map: [[f32; 4]; 2],
    /// The rows that take a point of this frame, `(x, y, z, 1)`, to its `x`
    /// and `z` in last frame's: identity unless the frame moved in between.
    /// Last frame's bend field is read through them.
    pub bend_prev_map: [[f32; 4]; 2],
    /// Each layer's density on a planet, in blades per square meter.
    pub planet_density: [f32; MAX_GRASS_LAYERS],
    /// Where on a planet each layer grows.
    pub planet_rules: [GroundRuleGpu; MAX_GRASS_LAYERS],
    /// The layers this frame grows.
    pub layers: [GrassLayerGpu; MAX_GRASS_LAYERS],
    /// The camera the planet's tiles morph by, so blades root on the ground
    /// the tiles draw; all zero on terrain.
    pub tile_morph: crate::gfx::render_types::TileMorphView,
}

/// The cascade one grass shadow draw rasterizes into: its light
/// view-projection, column-major. 64 bytes, set per draw.
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::NoUninit)]
#[repr(C)]
pub struct GrassCascadeGpu {
    /// The cascade's light view-projection.
    pub light_vp: [[f32; 4]; 4],
}

/// [`GrassParams::ground`] for layers grown on terrains.
pub const GRASS_GROUND_TERRAIN: u32 = 0;

/// [`GrassParams::ground`] for layers grown on a planet.
pub const GRASS_GROUND_PLANET: u32 = 1;

/// The rows of [`GrassParams::wind_map`] and [`GrassParams::bend_prev_map`]
/// that leave a point where it is: its `x` and its `z`.
pub const GRASS_IDENTITY_MAP: [[f32; 4]; 2] = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

/// Most planet tiles one run of the kernel grows grass on: a quarter more
/// than the most a run reaching as far as any view's blades can reach on any
/// planet.
pub const MAX_PLANET_GRASS_TILES: usize = 2048;

/// Most tiles one run of the kernel visits, over every layer: the nearest are
/// kept.
pub const MAX_GRASS_TILE_RECORDS: usize = 16384;

/// One tile a run of the kernel visits, one group row (dispatch `y`) each:
/// which square of ground, at which level of the cell grid, for which layer,
/// and on a planet, which drawn tile it lies in.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct GrassTileGpu {
    /// The tile's column and row among the tiles of its level: on terrain
    /// counted from the world origin, on a planet within its drawn tile.
    pub tile: [i32; 2],
    /// The tile's level in the low 8 bits (see
    /// [`nest`](crate::render::environment::grass::nest)), the layer's slot in the next 8.
    pub level_layer: u32,
    /// On a planet, the drawn tile's index among the run's planet tile
    /// records; 0 on terrain.
    pub planet_tile: u32,
}

impl GrassTileGpu {
    /// The record of tile `tile` of level `level` for layer slot `layer`, in
    /// planet tile record `planet_tile`.
    pub fn new(tile: [i32; 2], level: u32, layer: u32, planet_tile: u32) -> Self {
        Self {
            tile,
            level_layer: (level & 0xff) | ((layer & 0xff) << 8),
            planet_tile,
        }
    }
}

/// One drawn planet tile as the kernel reads it: where its mesh sits in the
/// shared vertex buffer and in the simulated frame, which square of the
/// planet it covers, and how its vertices morph. 128 bytes, every member in
/// its own 16-byte row.
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct PlanetGrassTileGpu {
    /// The first three rows of the tile's model matrix: local point
    /// `dot(row.xyz, v) + row.w` per axis for mesh vertex position `v`.
    pub model: [[f32; 4]; 3],
    /// Index of the tile's first vertex in the shared vertex buffer.
    pub vertex_base: u32,
    /// The cube face in the low 8 bits, the quadtree level in the next 8.
    pub face_level: u32,
    /// The tile's column and row on its face, at its level.
    pub tile: [u32; 2],
    /// Grass tiles of level 0 along each side of the whole tile.
    pub grass_tiles: u32,
    /// How high the tile's origin lies above the planet's radius, in meters.
    pub origin_altitude: f32,
    /// The lowest and highest the tile's surface lies along the up at its
    /// origin, in meters from the origin.
    pub radial: [f32; 2],
    /// How the tile's vertices morph toward its parent's mesh, as its draw's
    /// object record carries it.
    pub tile_morph: crate::gfx::render_types::GpuTileMorph,
}

/// One visible blade, as the kernel appends it and the draws read it.
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::NoUninit)]
#[repr(C)]
pub struct GpuGrassBlade {
    /// Root position (xyz) and facing angle in radians (w).
    pub root_facing: [f32; 4],
    /// Height and root width (as `f32` bit patterns), the static lean `[x, z]`
    /// as two halves, and the blade's bits: the clump's and the blade's random
    /// bits and the layer it belongs to.
    pub shape: [u32; 4],
    /// How far it is trampled, `[x, z]` as two halves, this frame (`x`) and
    /// last frame (`y`); the `x` and `z` of the up it stands along as two
    /// halves (`z`), its `y` the rest of the unit length; the field's drift
    /// where it stands, dry and lush, as two halves (`w`).
    pub bend: [u32; 4],
}

/// Most footprints one frame stamps into the bend field.
pub const MAX_GRASS_STAMPS: usize = 64;

/// The bend pass's parameters: where the field's window lies now and lay last
/// frame, how far it relaxes this frame, and the footprints it stamps.
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::NoUninit)]
#[repr(C)]
pub struct GrassBendParams {
    /// The cell at the window's corner this frame (`xy`) and last frame (`zw`).
    pub window: [i32; 4],
    /// Cells along each side of the window.
    pub resolution: u32,
    /// Edge of one cell, in meters.
    pub cell_size: f32,
    /// What last frame's bend is scaled by as it springs back.
    pub decay: f32,
    /// Entries of `stamps` in use.
    pub stamp_count: u32,
    /// The half of the buffer this frame writes; it reads the other.
    pub write_half: u32,
    /// 1 when the other half holds last frame's field.
    pub prev_valid: u32,
    /// Keeps the map on a 16-byte row.
    pub _pad: [u32; 2],
    /// The rows that take a cell center's `(x, z, 1)` in this frame to its
    /// `x` and `z` in last frame's, where last frame's field is read: identity
    /// unless the frame moved in between.
    pub prev_map: [[f32; 4]; 2],
    /// Each footprint: center `x`, `z`, radius and strength.
    pub stamps: [[f32; 4]; MAX_GRASS_STAMPS],
}

/// The initial contents of the args buffer: every record a draw of its
/// region's strip with no instances, starting at the region's vertex ids, and
/// nothing reserved in the shared span.
#[cfg(test)]
fn initial_grass_args() -> [u32; GRASS_ARGS_BYTES / 4] {
    let mut args = [0u32; GRASS_ARGS_BYTES / 4];
    for (i, record) in args.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let region = i % (GRASS_REGION_COUNT + 1);
        if region < GRASS_REGION_COUNT {
            record[0] = GRASS_LOD_VERTICES[region_level(region)];
            record[2] = u32::saturating_from(region) * GRASS_LOD_VERTEX_STRIDE;
        }
    }
    args
}

/// Byte offset of draw-argument slot `slot`: its regions' records follow it,
/// [`GRASS_ARGS_STRIDE`] apart.
pub fn grass_args_offset(slot: u32) -> usize {
    (slot as usize % GRASS_ARGS_SLOTS) * GRASS_ARGS_SLOT_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{offset_of, size_of};

    #[test]
    fn grass_params_layout_matches_msl() {
        assert_eq!(size_of::<GrassParams>(), 1040 + 128 * MAX_GRASS_LAYERS + 32);
        assert_eq!(offset_of!(GrassParams, cam_pos), 0);
        assert_eq!(offset_of!(GrassParams, draw_distance), 12);
        assert_eq!(offset_of!(GrassParams, frustum), 16);
        assert_eq!(offset_of!(GrassParams, wind), 112);
        assert_eq!(offset_of!(GrassParams, wind_gust), 128);
        assert_eq!(offset_of!(GrassParams, prev_vp), 144);
        assert_eq!(offset_of!(GrassParams, hiz_size), 208);
        assert_eq!(offset_of!(GrassParams, hiz_mip_count), 216);
        assert_eq!(offset_of!(GrassParams, hiz_enabled), 220);
        assert_eq!(offset_of!(GrassParams, lod_base), 224);
        assert_eq!(offset_of!(GrassParams, lod_capacity), 240);
        assert_eq!(offset_of!(GrassParams, lod_distances), 256);
        assert_eq!(offset_of!(GrassParams, thinning), 272);
        assert_eq!(offset_of!(GrassParams, tile_base), 288);
        assert_eq!(offset_of!(GrassParams, tile_count), 292);
        assert_eq!(offset_of!(GrassParams, pixel_blades), 296);
        assert_eq!(offset_of!(GrassParams, _pad), 300);
        assert_eq!(offset_of!(GrassParams, layer_count), 304);
        assert_eq!(offset_of!(GrassParams, args_slot), 308);
        assert_eq!(offset_of!(GrassParams, tile_size), 312);
        assert_eq!(offset_of!(GrassParams, cull_distance), 316);
        assert_eq!(offset_of!(GrassParams, bend_window), 320);
        assert_eq!(offset_of!(GrassParams, bend_cell_size), 336);
        assert_eq!(offset_of!(GrassParams, bend_resolution), 340);
        assert_eq!(offset_of!(GrassParams, bend_half), 344);
        assert_eq!(offset_of!(GrassParams, bend_prev_valid), 348);
        assert_eq!(offset_of!(GrassParams, shadow_light), 352);
        assert_eq!(offset_of!(GrassParams, planet_center), 368);
        assert_eq!(offset_of!(GrassParams, planet_density_scale), 380);
        assert_eq!(offset_of!(GrassParams, ground), 384);
        assert_eq!(offset_of!(GrassParams, planet_tile_base), 388);
        assert_eq!(offset_of!(GrassParams, planet_tile_count), 392);
        assert_eq!(offset_of!(GrassParams, planet_radius), 396);
        assert_eq!(offset_of!(GrassParams, wind_map), 400);
        assert_eq!(offset_of!(GrassParams, bend_prev_map), 432);
        assert_eq!(offset_of!(GrassParams, planet_density), 464);
        assert_eq!(offset_of!(GrassParams, planet_rules), 528);
        assert_eq!(offset_of!(GrassParams, layers), 1040);
        assert_eq!(
            offset_of!(GrassParams, tile_morph),
            1040 + 128 * MAX_GRASS_LAYERS
        );
        // Metal sets the block inline, which caps it at 4 KiB.
        assert!(size_of::<GrassParams>() <= 4096);
    }

    #[test]
    fn grass_cascade_layout_matches_the_shader() {
        // `grass.hlsl` declares it as one float4x4.
        assert_eq!(size_of::<GrassCascadeGpu>(), 64);
        assert_eq!(offset_of!(GrassCascadeGpu, light_vp), 0);
    }

    #[test]
    fn grass_layer_layout_matches_msl() {
        assert_eq!(size_of::<GrassLayerGpu>(), 128);
        assert_eq!(offset_of!(GrassLayerGpu, rect), 0);
        assert_eq!(offset_of!(GrassLayerGpu, base_y), 16);
        assert_eq!(offset_of!(GrassLayerGpu, min_y), 20);
        assert_eq!(offset_of!(GrassLayerGpu, max_y), 24);
        assert_eq!(offset_of!(GrassLayerGpu, grid_resolution), 28);
        assert_eq!(offset_of!(GrassLayerGpu, heights_offset), 32);
        assert_eq!(offset_of!(GrassLayerGpu, mask_offset), 36);
        assert_eq!(offset_of!(GrassLayerGpu, mask_size), 40);
        assert_eq!(offset_of!(GrassLayerGpu, seed), 44);
        assert_eq!(offset_of!(GrassLayerGpu, height), 48);
        assert_eq!(offset_of!(GrassLayerGpu, height_variance), 52);
        assert_eq!(offset_of!(GrassLayerGpu, width), 56);
        assert_eq!(offset_of!(GrassLayerGpu, clump_size), 60);
        assert_eq!(offset_of!(GrassLayerGpu, stiffness), 64);
        assert_eq!(offset_of!(GrassLayerGpu, color_variation), 68);
        assert_eq!(offset_of!(GrassLayerGpu, cell_size), 72);
        assert_eq!(offset_of!(GrassLayerGpu, cells_per_side), 76);
        assert_eq!(offset_of!(GrassLayerGpu, root_color), 80);
        assert_eq!(offset_of!(GrassLayerGpu, reach), 92);
        assert_eq!(offset_of!(GrassLayerGpu, tip_color), 96);
        assert_eq!(offset_of!(GrassLayerGpu, macro_variation), 108);
        assert_eq!(offset_of!(GrassLayerGpu, clumping), 112);
        assert_eq!(offset_of!(GrassLayerGpu, light_projection), 116);
        assert_eq!(offset_of!(GrassLayerGpu, depth), 124);
    }

    #[test]
    fn planet_grass_tile_layout_matches_msl() {
        assert_eq!(size_of::<PlanetGrassTileGpu>(), 96);
        assert_eq!(offset_of!(PlanetGrassTileGpu, model), 0);
        assert_eq!(offset_of!(PlanetGrassTileGpu, vertex_base), 48);
        assert_eq!(offset_of!(PlanetGrassTileGpu, face_level), 52);
        assert_eq!(offset_of!(PlanetGrassTileGpu, tile), 56);
        assert_eq!(offset_of!(PlanetGrassTileGpu, grass_tiles), 64);
        assert_eq!(offset_of!(PlanetGrassTileGpu, origin_altitude), 68);
        assert_eq!(offset_of!(PlanetGrassTileGpu, radial), 72);
        assert_eq!(offset_of!(PlanetGrassTileGpu, tile_morph), 80);
    }

    #[test]
    fn grass_tile_layout_matches_msl() {
        assert_eq!(size_of::<GrassTileGpu>(), 16);
        assert_eq!(offset_of!(GrassTileGpu, tile), 0);
        assert_eq!(offset_of!(GrassTileGpu, level_layer), 8);
        assert_eq!(offset_of!(GrassTileGpu, planet_tile), 12);
        let t = GrassTileGpu::new([-3, 7], 2, 5, 9);
        assert_eq!(t.level_layer & 0xff, 2);
        assert_eq!(t.level_layer >> 8, 5);
    }

    #[test]
    fn grass_blade_layout_matches_msl() {
        assert_eq!(size_of::<GpuGrassBlade>(), 48);
        assert_eq!(offset_of!(GpuGrassBlade, root_facing), 0);
        assert_eq!(offset_of!(GpuGrassBlade, shape), 16);
        assert_eq!(offset_of!(GpuGrassBlade, bend), 32);
    }

    #[test]
    fn grass_bend_params_layout_matches_msl() {
        assert_eq!(size_of::<GrassBendParams>(), 80 + 16 * MAX_GRASS_STAMPS);
        assert_eq!(offset_of!(GrassBendParams, window), 0);
        assert_eq!(offset_of!(GrassBendParams, resolution), 16);
        assert_eq!(offset_of!(GrassBendParams, cell_size), 20);
        assert_eq!(offset_of!(GrassBendParams, decay), 24);
        assert_eq!(offset_of!(GrassBendParams, stamp_count), 28);
        assert_eq!(offset_of!(GrassBendParams, write_half), 32);
        assert_eq!(offset_of!(GrassBendParams, prev_valid), 36);
        assert_eq!(offset_of!(GrassBendParams, _pad), 40);
        assert_eq!(offset_of!(GrassBendParams, prev_map), 48);
        assert_eq!(offset_of!(GrassBendParams, stamps), 80);
        assert!(size_of::<GrassBendParams>() <= 4096);
    }

    #[test]
    fn every_args_record_starts_as_an_empty_draw_of_its_region() {
        let args = initial_grass_args();
        // The band draws the coarsest strip from its own vertex ids.
        let slot = [
            15, 0, 0, 0, 9, 0, 16, 0, 5, 0, 32, 0, 5, 0, 48, 0, 0, 0, 0, 0,
        ];
        assert_eq!(args[..20], slot);
        assert_eq!(args[20..], slot);
        assert_eq!(size_of_val(&args), GRASS_ARGS_BYTES);
    }

    #[test]
    fn the_args_offset_alternates_between_the_two_slots() {
        assert_eq!(grass_args_offset(0), 0);
        assert_eq!(grass_args_offset(1), 80);
        assert_eq!(grass_args_offset(2), 0);
    }
}
