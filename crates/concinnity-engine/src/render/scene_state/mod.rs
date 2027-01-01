//! The CPU-side scene every graphics backend draws from: the draw list, the
//! camera view, the light block, the skinned slots, the material parameter
//! table, the live fog, the reflection-probe book, the runtime decals and
//! particle emitters, the model-history trackers, the placement of streamed
//! geometry in the shared vertex and index buffers, and the flags that tell
//! the GPU side what to rebuild.
//!
//! None of it is a device object. A backend embeds one [`SceneState`], reads it
//! while recording a frame, and lends it to the
//! [`SceneHost`](crate::render::backend::SceneHost) defaults that apply the
//! engine's per-frame pushes. The only bytes that reach the GPU from here go
//! through a [`GeometryWriter`], which is where the backends differ.

use crate::render::frame::plan::FramePlan;
use crate::render::planar_reflection::{MirrorFrame, PlanarFramePlan, PlanarReflectors};
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::cell::RefCell;

use crate::environment::planet::{HorizonOccluder, TileMorphFrame, tile_morph_row};
use crate::environment::sky::SkyOrientation;
use crate::gfx::render_types::{DrawIndex, DrawObject, clone_reserve, runtime_reserve_left};
use crate::gfx::view_modes::{ShowFlags, ViewMode};
use crate::render::backend::PlanetChunk;
use crate::render::decal::DecalSet;
use crate::render::environment::grass::{CanopyField, DrawnPlanetTile, GrassLodView};
use crate::render::environment::volumetric_fog::SceneFog;
use crate::render::frame::plan::FramePlanner;
use crate::render::light::state::LightState;
use crate::render::material_params::MaterialParamTable;
use crate::render::particles::ParticleSystem;
use crate::render::probe::book::ProbeBook;
use crate::render::slots::skinned_slots::SkinnedSlots;
use crate::render::temporal::model_history::ModelHistory;
use crate::render::transparent::SeeThroughHistory;
use crate::render::uniforms::canopy::CanopyParams;
use crate::transform::IDENTITY;

// Per-slot edits of the draw list: transforms, visibility, clones, materials.
mod draws;
// Placement and upload of streamed meshes and chunks in the shared buffers.
mod geometry;

pub use geometry::{GeometryBuffer, GeometryPlacement, GeometryWriter};

/// The scene a backend draws, as the CPU keeps it.
pub struct SceneState {
    /// The draw objects and the record counts that partition the GPU-driven
    /// cull buffers.
    pub draw: DrawList,
    /// The camera and presentation state for the next frame.
    pub view: SceneView,
    /// The light block the passes shade with, and which of the backend's copies
    /// of it a change has left behind.
    pub lights: LightState,
    /// The skinned draw objects and their per-frame poses.
    pub skinned: SkinnedSlots,
    /// The rows world Shaders read a material's `params` from, and which of
    /// the backend's copies of them a change has left behind.
    pub material_params: MaterialParamTable,
    /// The live volumetric fog.
    pub fog: SceneFog,
    /// The projected decals the main pass stamps, by the slot id the caller
    /// removes them by.
    pub decals: DecalSet,
    /// The particle emitters the particle passes simulate and draw, by the
    /// slot id the caller removes them by.
    pub particles: ParticleSystem,
    /// The reflection probes placed, which have baked, and the placements
    /// asked for and not yet placed, which the backend's bake places on its
    /// next step.
    pub probes: ProbeBook,
    /// Which cull records hold a usable previous-frame transform. Interior
    /// mutability because a backend records its draw-args build from `&self`.
    pub model_history: RefCell<ModelHistory>,
    /// Where the last frame drew each see-through mesh.
    pub see_through: SeeThroughHistory,
    /// Where streamed meshes and chunks sit in the shared geometry buffers.
    pub placement: GeometryPlacement,
    /// What the GPU side must rebuild before the next frame reads the scene.
    pub gpu_dirty: GpuDirty,
    /// The streamed chunks that draw a planet's tiles.
    pub planet_chunks: BTreeMap<DrawIndex, PlanetChunk>,
    /// A planet world's lowest ground, which hides the draws wholly behind
    /// its horizon.
    pub horizon_occluder: Option<HorizonOccluder>,
    /// Plans each frame the backend executes.
    pub planner: FramePlanner,
    /// The current frame's larger CPU steps, reset as each frame starts.
    /// Interior mutability because a backend times some of them from `&self`.
    pub spans: core::cell::Cell<crate::profile::FrameSpans>,
}

impl SceneState {
    /// A scene over `draw` with an identity view cleared to `clear_color`, lit
    /// by `lights`, whose draws read their material params from
    /// `material_params`, drawn through `fog`, with `decals` projected onto it.
    pub fn new(
        draw: DrawList,
        clear_color: [f32; 4],
        lights: LightState,
        material_params: MaterialParamTable,
        fog: SceneFog,
        decals: DecalSet,
    ) -> Self {
        Self {
            draw,
            view: SceneView::new(clear_color),
            lights,
            skinned: SkinnedSlots::new(),
            material_params,
            fog,
            decals,
            particles: ParticleSystem::new(),
            probes: ProbeBook::new(),
            model_history: RefCell::new(ModelHistory::new()),
            see_through: SeeThroughHistory::default(),
            placement: GeometryPlacement::default(),
            gpu_dirty: GpuDirty::default(),
            planet_chunks: BTreeMap::new(),
            horizon_occluder: None,
            planner: FramePlanner::default(),
            spans: core::cell::Cell::new(crate::profile::FrameSpans::default()),
        }
    }

    /// The block every pass drawing a planet tile morphs it by: all zero, which
    /// morphs nothing, for a world without one.
    pub fn tile_morph_view(&self) -> crate::gfx::render_types::TileMorphView {
        self.view.tile_morph_view()
    }

    /// Set where planet tile `draw` meets tiles of other levels. A no-op for
    /// a draw that is not a planet tile.
    pub fn set_planet_tile_seams(
        &mut self,
        draw: DrawIndex,
        seams: crate::gfx::render_types::TileSeams,
    ) {
        if let Some(tile) = self
            .draw
            .objects
            .get_mut(draw.index())
            .and_then(|o| o.planet_tile.as_mut())
        {
            tile.seams = seams;
        }
    }

    /// The planet tiles drawn this frame into `out`, replacing what it held:
    /// every planet chunk shown and resident, with the model and first vertex
    /// its draw renders with.
    pub fn drawn_planet_tiles_into(&self, out: &mut Vec<DrawnPlanetTile>) {
        out.clear();
        out.extend(self.drawn_planet_tiles_iter());
    }

    /// This frame's canopy block for `canopy` `time` seconds into the world,
    /// laid out in the frame the planet's tiles are drawn in this frame.
    pub fn canopy_params(
        &self,
        canopy: &CanopyField,
        hand_off: Option<(&GrassLodView, f32)>,
        time: f64,
    ) -> CanopyParams {
        canopy.params(
            hand_off,
            self.drawn_planet_tiles_iter().next().as_ref(),
            time,
        )
    }

    fn drawn_planet_tiles_iter(&self) -> impl Iterator<Item = DrawnPlanetTile> + '_ {
        self.planet_chunks.iter().filter_map(|(&draw, chunk)| {
            let obj = self.draw.objects.get(draw.index())?;
            (obj.visible && obj.resident).then_some(DrawnPlanetTile {
                id: chunk.tile,
                model: obj.model,
                vertex_base: obj.base_vertex.cast_unsigned(),
                radial: chunk.radial,
                origin_altitude: chunk.origin_altitude,
                morph_extent: chunk.morph_extent,
                morph: tile_morph_row(obj.planet_tile, obj.base_vertex.cast_unsigned()),
            })
        })
    }
}

impl SceneState {
    /// Ready the frame for the mirrors `planar` renders across `reflectors`'
    /// planes into targets `size` texels across: they shade with the sun's
    /// cascades, and each stamps the decals it sees. Called before the cascades
    /// are culled and the decal records are uploaded, with the same `planar`
    /// the mirror render runs.
    pub fn note_mirrors(
        &mut self,
        plan: &FramePlan,
        reflectors: &PlanarReflectors,
        size: (u32, u32),
        planar: &PlanarFramePlan,
    ) {
        if !plan.inputs.planar_reflection_enabled {
            return;
        }
        let frame = MirrorFrame::new(
            self.view.matrix,
            plan.camera.vp,
            plan.cam_pos,
            self.view.view_distance,
            size,
        );
        self.planner
            .shadow
            .set_mirrors(frame.views(reflectors.planes(), planar).map(|(_, m)| m));
        for (slot, mirror) in frame.views(reflectors.planes(), planar) {
            self.planner
                .decals
                .pick_mirror(&self.decals, &mirror.decal_view(&frame), slot);
        }
    }
}

// Where a draw casts, for the shadow schedules: its world box, or `None`
// (anywhere) for an unculled draw.
fn caster_bounds(obj: &DrawObject) -> Option<crate::gfx::frustum::Aabb> {
    obj.cullable().then_some((obj.bb_min, obj.bb_max))
}

/// The draw objects plus the record counts that partition the GPU-driven cull
/// buffers: the build-time objects, then the instance records, then the
/// runtime reserve, then the skinned tail.
pub struct DrawList {
    /// One entry per renderable object, indexed by
    /// [`DrawIndex`].
    pub objects: Vec<DrawObject>,
    /// The build-time object count. Streamed chunks and runtime clones land
    /// past it.
    pub n_objects: usize,
    /// Instanced-cluster instances folded into the cull buffers after the
    /// build-time objects.
    pub n_instances: usize,
    /// Cull records reserved at init for objects that appear after it:
    /// streamed chunks and spawned clones. Zero when the backend folds them
    /// into the live list instead of a fixed reserve.
    pub n_runtime: usize,
    /// Skinned draw objects folded into the cull buffers after the runtime
    /// reserve. Zero until skinned geometry uploads.
    pub n_skinned: usize,
    // Whether a clone is refused once the runtime reserve is full.
    runtime_capped: bool,
}

impl DrawList {
    /// A draw list whose runtime objects ride a fixed reserve of cull records:
    /// the worst-case resident chunk window plus the runtime-clone budget. A
    /// clone past it is refused.
    pub fn with_runtime_reserve(
        objects: Vec<DrawObject>,
        n_instances: usize,
        n_chunk_max: usize,
    ) -> Self {
        let n_objects = objects.len();
        Self {
            n_objects,
            objects,
            n_instances,
            n_runtime: n_chunk_max + clone_reserve(n_objects),
            n_skinned: 0,
            runtime_capped: true,
        }
    }

    /// A draw list whose cull buffers grow with it, so a runtime clone is never
    /// refused for want of a record.
    pub fn unreserved(objects: Vec<DrawObject>, n_instances: usize) -> Self {
        Self {
            n_objects: objects.len(),
            objects,
            n_instances,
            n_runtime: 0,
            n_skinned: 0,
            runtime_capped: false,
        }
    }

    /// Whether another runtime object would overflow the reserve.
    pub fn runtime_reserve_full(&self) -> bool {
        self.runtime_reserve_left() == 0
    }

    /// How many more runtime objects the reserve takes; unbounded when it is
    /// not capped.
    pub fn runtime_reserve_left(&self) -> usize {
        if !self.runtime_capped {
            return usize::MAX;
        }
        runtime_reserve_left(&self.objects, self.n_objects, self.n_runtime)
    }

    /// Cull records across the build-time objects, the instances, the runtime
    /// reserve and the skinned tail.
    pub fn record_count(&self) -> usize {
        self.n_objects + self.n_instances + self.n_runtime + self.n_skinned
    }

    /// Record index of the runtime reserve's first slot, past the build-time
    /// objects and the instances.
    pub fn runtime_record_base(&self) -> usize {
        self.n_objects + self.n_instances
    }

    /// Record index of the first skinned record, past the runtime reserve. The
    /// records before it share one indirect draw, the skinned tail another.
    pub fn skinned_record_base(&self) -> usize {
        self.runtime_record_base() + self.n_runtime
    }

    /// Call `emit` with each resident runtime object's reserve slot, its draw
    /// index and the object, packing them into the front of the reserve.
    /// Returns how many were emitted, so the caller can disable the rest.
    ///
    /// A retired chunk or clone leaves a gap in the objects past `n_objects`;
    /// skipping gaps keeps a live object from being pushed past the reserve.
    pub fn for_each_runtime_record<F>(&self, mut emit: F) -> usize
    where
        F: FnMut(usize, usize, &DrawObject),
    {
        let mut slot = 0;
        for (index, object) in self.objects.iter().enumerate().skip(self.n_objects) {
            if slot >= self.n_runtime {
                break;
            }
            if object.resident {
                emit(slot, index, object);
                slot += 1;
            }
        }
        slot
    }
}

/// The camera and presentation state a frame is drawn with.
pub struct SceneView {
    /// The color the frame clears to.
    pub clear_color: [f32; 4],
    /// Scene-transition fade to black in `[0, 1]`, applied in the composite
    /// pass so it covers the whole image rather than only the cleared pixels.
    pub scene_fade: f32,
    /// The viewport view mode.
    pub mode: ViewMode,
    /// The feature passes the frame runs.
    pub show: ShowFlags,
    /// The camera near plane, where the composite's depth-channel view starts.
    pub near: f32,
    /// The camera view distance, where the depth-channel view ends when set.
    pub view_distance: Option<f32>,
    /// The camera's view matrix, column-major.
    pub matrix: [[f32; 4]; 4],
    /// Rows of the sky's inverse rotation, uploaded into every uniform block
    /// whose pass samples the environment cubemaps.
    pub sky_rot: [[f32; 4]; 3],
    /// The world's sun intensity, which stands for full sunlight when the
    /// scene's luminance is read in absolute units.
    pub sunlight: f32,
    /// A planet's per-point sky, uploaded into the view blocks of the passes
    /// that shade its ground and sea; off without one.
    pub daylight: crate::render::uniforms::DaylightBlock,
    /// The level surfaces reflection rays meet analytically, in the space the
    /// frame draws in, and the waves on them.
    pub level_surfaces: crate::gfx::render_types::LevelSurfacesGpu,
    /// The sphere a planet's ground stays under, in the space the frame draws
    /// in.
    pub ground_bound: crate::gfx::render_types::GroundBoundGpu,
    /// The camera a planet's tiles morph by; `None` for a world without one.
    pub tile_morph: Option<TileMorphFrame>,
}

impl SceneView {
    /// The block every pass drawing a planet tile morphs it by: all zero, which
    /// morphs nothing, for a world without one.
    pub fn tile_morph_view(&self) -> crate::gfx::render_types::TileMorphView {
        self.tile_morph.map_or_default(|m| m.view())
    }

    /// How a probe face or a mirror of this view is shaded at `elapsed`
    /// seconds: under the bound IBL's `prefilter_mip_count` and `irradiance`
    /// lane, written at `storage`'s scale and lit by `daylight`.
    pub fn face_shading(
        &self,
        elapsed: f32,
        prefilter_mip_count: u32,
        irradiance: f32,
        storage: crate::render::probe::radiance::FaceStorage,
        daylight: &crate::render::uniforms::DaylightBlock,
    ) -> crate::render::uniforms::FaceShading {
        crate::render::uniforms::FaceShading {
            elapsed,
            prefilter_mip_count,
            sky_rot: self.sky_rot,
            irradiance,
            storage,
            daylight: *daylight,
            tile_morph: self.tile_morph_view(),
            indirect_source: crate::render::uniforms::IndirectSource::Sky,
        }
    }

    /// What the composite reads of this view, with `exposure` the authored
    /// exposure.
    pub fn composite_view(&self, exposure: f32) -> crate::gfx::render_types::CompositeView {
        crate::gfx::render_types::CompositeView {
            near: self.near,
            view_distance: self.view_distance,
            sunlight: self.sunlight,
            exposure,
        }
    }

    /// An identity view with no fade, cleared to `clear_color`.
    pub fn new(clear_color: [f32; 4]) -> Self {
        Self {
            clear_color,
            scene_fade: 0.0,
            mode: ViewMode::default(),
            show: ShowFlags::default(),
            near: 0.05,
            view_distance: None,
            matrix: IDENTITY,
            sky_rot: SkyOrientation::IDENTITY_ROWS,
            sunlight: 1.0,
            daylight: crate::render::uniforms::DaylightBlock::OFF,
            level_surfaces: crate::render::post::reflection_layer::NO_LEVEL_SURFACES,
            ground_bound: crate::render::post::ground_bound::NO_GROUND_BOUND,
            tile_morph: None,
        }
    }
}

/// GPU-side work the scene's edits have made necessary.
#[derive(Debug, Default)]
pub struct GpuDirty {
    /// The ray-tracing-relevant draw set changed: an object joined or left it,
    /// moved its geometry, or changed what its geometry-table entry reads. The
    /// backend's next acceleration-structure update takes it.
    pub rt_topology: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::draw_object;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn the_composite_reads_the_view_and_the_authored_exposure() {
        let view = SceneView {
            near: 0.2,
            view_distance: Some(90.0),
            sunlight: 3.0,
            ..SceneView::new([0.0; 4])
        };
        let composite = view.composite_view(0.5);
        assert_eq!((composite.near, composite.view_distance), (0.2, Some(90.0)));
        assert_eq!((composite.sunlight, composite.exposure), (3.0, 0.5));
    }

    #[test]
    fn a_reserved_list_partitions_its_records() {
        let draw = DrawList::with_runtime_reserve(vec![draw_object(), draw_object()], 3, 5);
        assert_eq!(draw.n_objects, 2);
        assert_eq!(draw.n_instances, 3);
        assert_eq!(draw.n_runtime, 5 + clone_reserve(2));
        assert_eq!(draw.n_skinned, 0);
    }

    #[test]
    fn records_lay_out_objects_instances_reserve_then_skinned() {
        let mut draw = DrawList::with_runtime_reserve(vec![draw_object(), draw_object()], 3, 5);
        draw.n_skinned = 4;
        let reserve = draw.n_runtime;
        assert_eq!(draw.runtime_record_base(), 5);
        assert_eq!(draw.skinned_record_base(), 5 + reserve);
        assert_eq!(draw.record_count(), 5 + reserve + 4);
    }

    #[test]
    fn runtime_records_pack_residents_past_gaps() {
        let mut draw = DrawList::with_runtime_reserve(vec![draw_object()], 0, 2);
        for resident in [true, false, true] {
            let mut object = draw_object();
            object.resident = resident;
            draw.objects.push(object);
        }
        let mut seen = Vec::new();
        let emitted = draw.for_each_runtime_record(|slot, index, _| seen.push((slot, index)));
        assert_eq!(emitted, 2);
        assert_eq!(seen, vec![(0, 1), (1, 3)]);
    }

    #[test]
    fn an_unreserved_list_has_no_runtime_records() {
        let mut draw = DrawList::unreserved(vec![draw_object()], 0);
        let mut object = draw_object();
        object.resident = true;
        draw.objects.push(object);
        assert_eq!(draw.for_each_runtime_record(|_, _, _| {}), 0);
    }

    #[test]
    fn an_unreserved_list_is_never_full() {
        let mut draw = DrawList::unreserved(vec![draw_object()], 0);
        draw.objects.push(draw_object());
        draw.objects[1].resident = true;
        assert_eq!(draw.n_runtime, 0);
        assert!(!draw.runtime_reserve_full());
    }

    #[test]
    fn a_reserved_list_fills_with_resident_runtime_objects() {
        let mut draw = DrawList::with_runtime_reserve(vec![], 0, 1);
        assert!(!draw.runtime_reserve_full());
        let mut chunk = draw_object();
        chunk.resident = true;
        draw.objects.push(chunk);
        assert!(draw.runtime_reserve_full());
        draw.objects[0].resident = false;
        assert!(!draw.runtime_reserve_full());
    }

    #[test]
    fn a_new_scene_starts_at_identity_with_no_fade() {
        let scene = SceneState::new(
            DrawList::unreserved(vec![], 0),
            [0.1, 0.2, 0.3, 1.0],
            LightState::new(crate::gfx::render_types::LightUniforms::DEFAULT, &[], 1),
            MaterialParamTable::new(Vec::new(), 1),
            SceneFog::default(),
            DecalSet::none(),
        );
        assert_eq!(scene.view.clear_color, [0.1, 0.2, 0.3, 1.0]);
        assert_eq!(scene.view.matrix, IDENTITY);
        assert_eq!(scene.view.scene_fade, 0.0);
        assert_eq!(scene.view.sky_rot, SkyOrientation::IDENTITY_ROWS);
        assert!(!scene.gpu_dirty.rt_topology);
    }

    // A mirror the frame renders stamps the decal standing over its floor, and
    // a frame without planar reflections picks none for it.
    #[test]
    fn a_mirror_picks_the_decals_it_sees() {
        use crate::components::GlassPanel;
        use crate::render::backend::init::PlanarBudget;
        use crate::render::config::pass_resolution::PassResolution;
        use crate::render::frame::plan::CameraInputs;
        use crate::test_support::{decal_at, empty_scene, small_plan_inputs};

        let floor = GlassPanel {
            center: [0.0, 0.0, -10.0],
            normal: [0.0, 1.0, 0.0],
            half_size: [5.0, 5.0],
            ..Default::default()
        };
        let budget = PlanarBudget {
            planes: 1,
            resolution: PassResolution::Full,
        };
        let reflectors = PlanarReflectors::plan(&[], &[floor], budget);
        let mut scene = empty_scene();
        scene.decals = DecalSet::new();
        scene.decals.insert(decal_at([0.0, 2.0, -10.0])).unwrap();
        let eye = [0.0, 2.0, 0.0];
        scene.view.matrix[3] = [-eye[0], -eye[1], -eye[2], 1.0];
        let camera = CameraInputs {
            view: scene.view.matrix,
            position: eye,
            fov_y_radians: 1.0,
            near: 0.1,
            view_distance: None,
            ground: None,
        };
        let mut inputs = small_plan_inputs(camera, 0.0, &scene.lights);
        inputs.decals = &scene.decals;
        let mut plan = scene.planner.plan(&scene.view, &inputs).unwrap();

        let planar = reflectors.frame_plan(plan.camera.vp);
        assert!(planar.any());
        plan.inputs.planar_reflection_enabled = false;
        scene.note_mirrors(&plan, &reflectors, (64, 64), &planar);
        assert_eq!(scene.planner.decals.mirror(0).count, 0);
        plan.inputs.planar_reflection_enabled = true;
        scene.note_mirrors(&plan, &reflectors, (64, 64), &planar);
        assert_eq!(scene.planner.decals.mirror(0).count, 1);
    }
}
