//! The planet system: keeps a planet world simulating around its camera.
//!
//! Each step it reads where the camera is, and its focus: the body the camera
//! follows, or the camera where it follows nothing. Once the camera strays
//! `REBASE_DISTANCE` from the simulated frame's origin, it asks its
//! [`GroundBuilder`] for a patch in a frame recentered on the camera, and once
//! that is due, moves the world into the new frame: every root transform, the
//! camera and the rigs here, and through the published `FrameRebases` the
//! physics bodies, the streamed terrain tiles and the renderer's temporal
//! history in their own systems. Between moves it keeps the ground patch the
//! physics collides with under the focus, and keeps the camera's up pointing
//! away from the planet's center.
//!
//! Scheduled before the world's logic, so a move lands between two ticks:
//! behaviors, spawns, physics, the controllers and this tick's frame all see
//! the world already in its new frame.
//!
//! A patch lands a fixed number of ticks after it was asked for, however long
//! it took to build, so at a fixed frame rate every run meets the same ground
//! in the same frame on the same tick. It is built where the focus will be by
//! then, and the next may be asked for before it lands, so a fast body does not
//! run off it.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::sync::Arc;

use crate::components::{Camera3D, Planet, SkyRotation};
use crate::ecs::{PipelineContext, StepResult, System};
use crate::environment::planet::focus::{FocusMotion, focus_position};
use crate::environment::planet::{
    CameraGeo, EditArea, EditPages, FrameRebases, GroundPatch, Heading, LocalFrame, PATCH_CELLS,
    PATCH_HALF_WIDTH, PatchPlan, PatchPurpose, PlanetFrame, PlanetGravity, PlanetGroundPatch,
    PlanetShape, Rebase, build_patch, carry_world, next_patch,
};
use crate::environment::sky::{SkyFrame, SkyOrientation};
use crate::protocol::{MenuActive, SimBlend, SimTiming};

// Ticks between asking for a patch and taking it, longer than a build takes, so
// the system seldom waits for one.
const PATCH_DELAY_TICKS: u32 = 10;

// The fewest ticks between two requests: a patch at most this long in place
// stays under a body the camera follows at well over 500 m/s.
const PATCH_INTERVAL_TICKS: u32 = 5;

// How far ahead a patch is centered: the middle of the time it is in place when
// the next follows as soon as it can.
const PATCH_LEAD_TICKS: u32 = PATCH_DELAY_TICKS + PATCH_INTERVAL_TICKS / 2;

/// The most patches waiting to land at once. A [`GroundBuilder`] that builds
/// this many side by side has the whole delay for each.
pub const MAX_PENDING_PATCHES: usize = PATCH_DELAY_TICKS.div_ceil(PATCH_INTERVAL_TICKS) as usize;

/// One ground patch to build: around local point `around` of `frame`, tagged
/// `id`, on the ground with `edits` stored over it.
#[derive(Debug, Clone)]
pub struct PatchRequest {
    /// Which request this is, echoed by its [`PatchResult`].
    pub id: u64,
    /// The frame the patch is built in.
    pub frame: LocalFrame,
    /// The local point the patch centers on.
    pub around: [f32; 3],
    /// One-meter cells along each side.
    pub cells: u32,
    /// The planet's edits when the patch was asked for.
    pub edits: Option<Arc<EditPages>>,
}

impl PatchRequest {
    /// The patch on the ground `shape` generates with the request's edits,
    /// built on the calling thread.
    pub fn build(&self, shape: &PlanetShape) -> PatchResult {
        let shape = shape.with_edits(self.edits.clone());
        PatchResult {
            id: self.id,
            patch: build_patch(&shape, &self.frame, self.around, self.cells),
        }
    }
}

/// What came back for request `id`: the patch, or `None` where the ground
/// cannot be built there (a point off the planet) or the build failed.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchResult {
    /// The request this answers.
    pub id: u64,
    /// The built patch.
    pub patch: Option<GroundPatch>,
}

/// Where a planet's ground patches are built, off the frame.
pub trait GroundBuilder: core::fmt::Debug + Send {
    /// Queue a patch. `false` when it cannot be built.
    fn request(&mut self, request: PatchRequest) -> bool;
    /// The next patch, in the order they were requested, waiting for it to
    /// finish. `None` when no more will come. Called only with a request
    /// outstanding.
    fn recv(&mut self) -> Option<PatchResult>;
}

/// Builds each patch on the calling thread when asked: the builder for a host
/// with no thread to lend.
#[derive(Debug)]
pub struct InlineGround {
    shape: PlanetShape,
    ready: VecDeque<PatchResult>,
}

impl GroundBuilder for InlineGround {
    fn request(&mut self, request: PatchRequest) -> bool {
        self.ready.push_back(request.build(&self.shape));
        true
    }

    fn recv(&mut self) -> Option<PatchResult> {
        self.ready.pop_front()
    }
}

/// Starts an [`InlineGround`] for a planet of `shape`.
pub fn inline_ground(shape: &PlanetShape) -> Option<Box<dyn GroundBuilder>> {
    Some(Box::new(InlineGround {
        shape: shape.clone(),
        ready: VecDeque::with_capacity(MAX_PENDING_PATCHES),
    }))
}

/// A planet edited while its world runs, for the planet system to take up on
/// its next step: the ground reshaped under what the camera follows and the pull
/// changed. Only the fields [`Planet::LIVE_FIELDS`] names may differ from the
/// running planet.
#[derive(Debug, Clone)]
pub struct PlanetEdit(pub Planet);

/// New edits for the running planet, for the planet system to take up on its
/// next step: the pages that replace the planet's edits, and the area the
/// ground changed within. The planet system takes the change and leaves an
/// empty one in its place, which the next change is recorded into.
#[derive(Debug, Clone, Default)]
pub struct PlanetEditsChange {
    pages: Option<Arc<EditPages>>,
    area: Option<EditArea>,
}

impl PlanetEditsChange {
    /// The planet's edits from now on are `pages`, the ground changed within
    /// `area`.
    pub fn new(pages: Option<Arc<EditPages>>, area: EditArea) -> Self {
        Self {
            pages,
            area: Some(area),
        }
    }

    /// Record a later change: `pages` replace the ones held, and `area` joins
    /// the area of any change not yet taken.
    pub fn record(&mut self, pages: Option<Arc<EditPages>>, area: EditArea) {
        self.pages = pages;
        self.area = Some(self.area.map_or(area, |held| held.merged(area)));
    }

    /// Whether a change waits to be taken.
    pub fn is_pending(&self) -> bool {
        self.area.is_some()
    }
}

/// The last change of the running planet's edits the planet system took up:
/// `revision` counts every change taken, and `area` is where it changed the
/// ground. Published beside the [`PlanetFrame`] that holds the new edits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanetEdited {
    /// Counts the changes taken, from 1.
    pub revision: u64,
    /// Where the ground changed.
    pub area: EditArea,
}

// A patch asked for: its request's id, its plan, and the tick it lands on.
#[derive(Debug, Clone, Copy)]
struct PendingPatch {
    id: u64,
    plan: PatchPlan,
    due: u64,
}

/// Starts a planet's [`GroundBuilder`]; `None` when it cannot, which leaves
/// the ground where init built it.
pub type StartBuilder = fn(&PlanetShape) -> Option<Box<dyn GroundBuilder>>;

/// Keeps a planet world's simulated frame and gravity around its camera, and
/// its ground under what the camera follows. Constructed by `World::start` when
/// the world declares a `Planet`.
#[derive(Debug)]
pub struct PlanetSystem {
    planet: Planet,
    frame: PlanetFrame,
    rebases: FrameRebases,
    // The patch the physics collides with, by revision.
    ground: Option<PlanetGroundPatch>,
    // Starts the builder at init; without one the ground stays where init
    // built it.
    start_builder: StartBuilder,
    builder: Option<Box<dyn GroundBuilder>>,
    // Asked for and not yet landed, soonest first.
    pending: VecDeque<PendingPatch>,
    next_id: u64,
    // Ticks run before this step's.
    ticks: u64,
    // The tick the next patch may be asked for on.
    next_request: u64,
    motion: FocusMotion,
    // Whether a `SkyRotation` publishes the sky; without one this system does.
    sky_rotates: bool,
    // Changes of the edits taken so far.
    edit_revision: u64,
    // Whether the edits changed the ground under the patch since it was
    // asked for.
    ground_stale: bool,
}

impl PlanetSystem {
    /// The system for a world that declares a `Planet`.
    pub fn for_world(world: &crate::ecs::World, start_builder: StartBuilder) -> Option<Self> {
        let planet = world.query::<Planet>().next().cloned()?;
        Some(Self::new(planet, start_builder))
    }

    /// The system for `planet`, building its moving ground on the builder
    /// `start_builder` starts at init.
    pub fn new(planet: Planet, start_builder: StartBuilder) -> Self {
        let shape = planet.shape();
        Self {
            planet,
            frame: PlanetFrame {
                shape,
                frame: LocalFrame::AUTHORED,
            },
            rebases: FrameRebases::default(),
            ground: None,
            start_builder,
            builder: None,
            pending: VecDeque::with_capacity(MAX_PENDING_PATCHES),
            next_id: 0,
            ticks: 0,
            next_request: 0,
            motion: FocusMotion::default(),
            sky_rotates: false,
            edit_revision: 0,
            ground_stale: false,
        }
    }

    // Publish the frame, the pull, the moves and the sky's frame as they now
    // are.
    fn publish(&self, ctx: &mut PipelineContext<'_>) {
        let rotation = self.frame.frame.rotation_from_world();
        ctx.insert_resource(self.frame.clone());
        ctx.insert_resource(PlanetGravity {
            center: self.frame.center(),
            strength: self.planet.gravity,
        });
        ctx.insert_resource(self.rebases.clone());
        ctx.insert_resource(SkyFrame(rotation));
        if !self.sky_rotates {
            ctx.insert_resource(SkyOrientation::default().in_frame(&rotation));
        }
    }

    fn publish_ground(&mut self, ctx: &mut PipelineContext<'_>, patch: GroundPatch) {
        let revision = self.ground.as_ref().map_or(0, |g| g.revision + 1);
        let ground = PlanetGroundPatch { revision, patch };
        ctx.insert_resource(ground.clone());
        self.ground = Some(ground);
    }

    // Move the world into `frame`, carried there by `rebase`.
    fn rebase(&mut self, ctx: &mut PipelineContext<'_>, frame: LocalFrame, rebase: Rebase) {
        let [x, y, z] = frame.origin();
        tracing::debug!("planet: the simulated frame moved to ({x:.1}, {y:.1}, {z:.1})");
        self.frame.frame = frame;
        self.rebases.push(rebase);
        self.motion.rebase(&rebase);
        carry_world(ctx, &rebase, &self.frame);
        self.publish(ctx);
    }

    // Take up an edited planet: its pull, and for a new shape, the ground
    // around the focus built again on it, on a builder started for it.
    // The edits stay the running planet's: an edited planet's fields carry
    // none of them.
    fn adopt(&mut self, ctx: &mut PipelineContext<'_>, planet: Planet) {
        let mut planet = crate::components::validate::planet(planet);
        planet.edit_pages.clone_from(&self.planet.edit_pages);
        let shape = planet.shape();
        let reshaped = shape != self.frame.shape;
        self.planet = planet;
        self.frame.shape = shape;
        self.publish(ctx);
        if !reshaped {
            return;
        }
        self.pending.clear();
        self.builder = (self.start_builder)(&self.frame.shape);
        let around = focus_position(ctx)
            .or_else(|| self.ground.as_ref().map(|g| g.patch.center))
            .unwrap_or([0.0; 3]);
        let request = self.patch_request(&PatchPlan::follow(self.frame.frame, around));
        if let Some(patch) = request.build(&self.frame.shape).patch {
            self.publish_ground(ctx, patch);
        }
    }

    // Take up new edits: the ground they change is built again, the tiles by
    // the renderer from the change published here, the patch here when the
    // change reaches it or any is on its way without it.
    fn take_edits(
        &mut self,
        ctx: &mut PipelineContext<'_>,
        pages: Option<Arc<EditPages>>,
        area: EditArea,
    ) {
        self.planet.edit_pages.clone_from(&pages);
        for planet in ctx.query_mut::<Planet>() {
            planet.edit_pages.clone_from(&pages);
        }
        self.frame.shape.edits = pages;
        self.edit_revision += 1;
        ctx.insert_resource(PlanetEdited {
            revision: self.edit_revision,
            area,
        });
        self.publish(ctx);
        let reach = f64::from(PATCH_HALF_WIDTH) * core::f64::consts::SQRT_2
            / self.frame.shape.lowest_radius().max(1.0);
        let under_patch = self.ground.as_ref().is_none_or(|g| {
            let dir = self
                .frame
                .shape
                .up_at(self.frame.frame.to_world(g.patch.center));
            area.overlaps(&EditArea {
                center: dir,
                angle: reach,
            })
        });
        self.ground_stale |= under_patch || !self.pending.is_empty();
    }

    // A request for the patch `plan` lays out, on the edits as they are now.
    fn patch_request(&mut self, plan: &PatchPlan) -> PatchRequest {
        let id = self.next_id;
        self.next_id += 1;
        self.ground_stale = false;
        PatchRequest {
            id,
            frame: plan.frame,
            around: plan.around,
            cells: plan.cells,
            edits: self.frame.shape.edits.clone(),
        }
    }

    // Take each patch that is due, waiting for one still being built: the
    // ground moves, and for a patch built in a new frame, the world moves with
    // it.
    fn receive(&mut self, ctx: &mut PipelineContext<'_>) {
        while let Some(due) = self.pending.pop_front_if(|p| self.ticks >= p.due) {
            let Some(result) = self.builder.as_mut().and_then(|b| b.recv()) else {
                tracing::warn!("planet: the ground builder stopped, the ground stays put");
                self.builder = None;
                self.pending.clear();
                return;
            };
            debug_assert_eq!(result.id, due.id, "patches come in the order asked for");
            if let PatchPurpose::Rebase { frame, rebase } = due.plan.purpose {
                self.rebase(ctx, frame, rebase);
            }
            if let Some(patch) = result.patch {
                self.publish_ground(ctx, patch);
            } else {
                tracing::warn!("planet: no ground where it was asked for");
            }
        }
    }

    // Ask for what the world needs once every patch on its way has landed: a
    // patch where the focus is headed, or one the edits changed.
    fn request(&mut self, mut camera: [f32; 3], focus: [f32; 3]) {
        if self.ticks < self.next_request || self.builder.is_none() {
            return;
        }
        let mut heading = Heading {
            ahead: self.motion.ahead(focus, PATCH_LEAD_TICKS),
            passing: self
                .motion
                .passes_over(&self.frame, focus, PATCH_DELAY_TICKS),
        };
        let mut planned = self.frame.clone();
        let mut patch_center = self
            .ground
            .as_ref()
            .filter(|g| g.patch.grid.extent()[0] >= PATCH_HALF_WIDTH)
            .map(|g| g.patch.center);
        for PendingPatch { plan, .. } in &self.pending {
            if let PatchPurpose::Rebase { frame, rebase } = plan.purpose {
                camera = rebase.apply_point(camera);
                heading.ahead = rebase.apply_point(heading.ahead);
                planned.frame = frame;
            }
            patch_center = (plan.cells >= PATCH_CELLS).then_some(plan.around);
        }
        let next = next_patch(camera, heading, &planned, patch_center).or_else(|| {
            let center = patch_center.filter(|_| self.ground_stale && !heading.passing)?;
            Some(PatchPlan::follow(planned.frame, center))
        });
        let Some(plan) = next else {
            return;
        };
        let stale = self.ground_stale;
        let request = self.patch_request(&plan);
        let id = request.id;
        if self.builder.as_mut().is_some_and(|b| b.request(request)) {
            self.next_request = self.ticks + u64::from(PATCH_INTERVAL_TICKS);
            self.pending.push_back(PendingPatch {
                id,
                plan,
                due: self.ticks + u64::from(PATCH_DELAY_TICKS),
            });
        } else {
            self.ground_stale = stale;
        }
    }
}

fn camera_position(ctx: &PipelineContext<'_>) -> Option<[f32; 3]> {
    ctx.query::<Camera3D>().next().map(|c| c.position)
}

// Publish where on the planet the camera is and which way it looks.
fn publish_camera_geo(ctx: &mut PipelineContext<'_>, frame: &PlanetFrame) {
    let Some((position, yaw)) = ctx.query::<Camera3D>().next().map(|c| (c.position, c.yaw)) else {
        return;
    };
    ctx.insert_resource(CameraGeo {
        position: frame.geo_at(position),
        heading: frame.heading_for_yaw(position, yaw),
    });
}

impl System for PlanetSystem {
    fn access(&self) -> crate::ecs::Access {
        crate::ecs::Access::new()
            .exclusive()
            .on_clock(crate::ecs::SystemClock::Tick)
    }

    fn init(&mut self, ctx: &mut PipelineContext<'_>) {
        self.sky_rotates = ctx.query::<SkyRotation>().next().is_some();
        self.publish(ctx);
        // The first patch is built here, so physics finds ground from its
        // first tick.
        let around = camera_position(ctx).unwrap_or([0.0; 3]);
        let first = self.patch_request(&PatchPlan::follow(self.frame.frame, around));
        if let Some(patch) = first.build(&self.frame.shape).patch {
            self.publish_ground(ctx, patch);
        } else {
            tracing::warn!("planet: the camera starts off the planet");
        }
        let frame = &self.frame;
        for camera in ctx.query_mut::<Camera3D>() {
            camera.up = frame.up_at(camera.position);
            camera.recompose_view();
        }
        self.builder = (self.start_builder)(&self.frame.shape);
        publish_camera_geo(ctx, &self.frame);
    }

    fn step(&mut self, ctx: &mut PipelineContext<'_>) -> StepResult {
        if let Some(PlanetEdit(planet)) = ctx.remove_resource::<PlanetEdit>() {
            self.adopt(ctx, planet);
        }
        if let Some(PlanetEditsChange {
            pages,
            area: Some(area),
        }) = ctx.take_resource::<PlanetEditsChange>()
        {
            self.take_edits(ctx, pages, area);
        }
        if ctx.resource::<MenuActive>().is_some_and(|m| m.0) {
            return StepResult::Continue;
        }
        self.receive(ctx);
        if let Some(camera) = camera_position(ctx)
            && let Some(focus) = focus_position(ctx)
        {
            self.motion.observe(focus);
            self.request(camera, focus);
        }
        let timing = ctx.resource::<SimTiming>().copied().unwrap_or_default();
        self.ticks += u64::from(timing.ticks);
        let blend = ctx.resource::<SimBlend>().copied().unwrap_or_default();
        self.motion.advance(&timing, &blend);
        let frame = &self.frame;
        for camera in ctx.query_mut::<Camera3D>() {
            camera.up = frame.up_at(camera.position);
        }
        publish_camera_geo(ctx, frame);
        StepResult::Continue
    }
}

#[cfg(test)]
mod tests;
