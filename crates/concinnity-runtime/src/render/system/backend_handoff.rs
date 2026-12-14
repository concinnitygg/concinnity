// The render backend's construction, and the handoff of it and the init-built
// runtime state to the world's shared resources.

use concinnity_engine::components::{Window, WindowMode};
use concinnity_engine::ecs::PipelineContext;
use concinnity_engine::gfx::render_types::SkinnedIndex;
#[cfg(test)]
use concinnity_engine::render::backend::error::RenderError;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::backend::init::BackendInit;
use concinnity_engine::render::backend::{RenderBackend, WindowControl};
use concinnity_engine::render::environment::volumetric_fog::{FogSettings, PushedFogSettings};
use concinnity_engine::render::frame::queues::{ActiveRenderQueues, RenderQueues};
use concinnity_engine::render::overlay::OverlayAssets;
use concinnity_engine::render::scene::flow::ActiveSceneFlow;
use concinnity_engine::render::slots::render_slots::RenderSlots;
use concinnity_engine::render::world_load::source_maps::TextureNameSlots;

use super::GraphicsSystem;
use crate::live_edit::hot_reload_sources::HotReloadSources;

// What init hands to the world beside the backend.
pub(super) struct RuntimeHandoff<'a> {
    pub(super) draw_object_count: usize,
    pub(super) frames_in_flight: usize,
    pub(super) skinned_pool_reservations: &'a [(SkinnedIndex, SkinnedIndex)],
    pub(super) fog: Option<FogSettings>,
    // Present only under hot-reload capture.
    pub(super) texture_name_slots: Option<TextureNameSlots>,
    pub(super) hot_reload_sources: Option<HotReloadSources>,
}

impl GraphicsSystem {
    // Build the backend for this world, reusing a `PendingBackend` in place
    // when it can hot-swap with an unchanged swapchain config. A world that
    // opens from a loading screen fits the window to its own, however its
    // backend was built, and fades in.
    pub(super) fn build_backend(
        &mut self,
        ctx: &mut PipelineContext<'_>,
        backend_init: BackendInit<'_>,
    ) -> RenderResult<Box<dyn RenderBackend>> {
        // A live backend that cannot reload in place drops below, and the
        // backend built in its place adopts its window.
        let _keep = crate::platform::device::KeepWindow::hold();
        let pending = ctx.resources.remove::<crate::live_edit::PendingBackend>();
        let opening = pending
            .as_ref()
            .is_some_and(crate::live_edit::PendingBackend::opens);
        self.fades_in = opening;
        let world_window = backend_init.window;
        let mut backend = match pending.and_then(|p| p.reusable_for(&backend_init)) {
            Some(mut backend) => {
                backend.reload_world(backend_init)?;
                tracing::info!(
                    "GraphicsSystem: reused live backend (world reloaded in place, window kept)"
                );
                backend
            }
            None => self.new_backend(backend_init)?,
        };
        if opening {
            fit_window(backend.window_mut(), world_window);
        }
        Ok(backend)
    }

    // A backend built fresh for `backend_init`.
    #[cfg_attr(
        not(test),
        expect(
            clippy::needless_pass_by_ref_mut,
            clippy::unused_self,
            reason = "test builds swap in a hook through `self`"
        )
    )]
    fn new_backend(
        &mut self,
        backend_init: BackendInit<'_>,
    ) -> RenderResult<Box<dyn RenderBackend>> {
        // Tests inject a mock backend factory through `test_hooks`; production
        // always routes to the compile-time-selected real backend.
        #[cfg(test)]
        {
            match self.test_hooks.as_mut() {
                Some(hooks) => (hooks.backend_factory)(backend_init),
                // A test builds no real device: one that forgets its hooks
                // fails its own assertions instead of opening a window.
                None => Err(RenderError::Other("no test backend factory".into())),
            }
        }
        #[cfg(not(test))]
        {
            crate::platform::device::init_backend(backend_init)
        }
    }

    // Park the backend and the init-built runtime state in the world's shared
    // resources, where each per-step user takes and returns them.
    pub(super) fn park_runtime_state(
        &mut self,
        ctx: &mut PipelineContext<'_>,
        handoff: RuntimeHandoff<'_>,
    ) {
        // Seed the frame extraction's viewport from the live backend;
        // FrameInput refreshes it once InputSystem starts publishing.
        let viewport =
            super::reach(&mut self.backend).map_or((0.0, 0.0), |b| b.window().logical_size());
        self.extractor.set_viewport(viewport);
        // OverlaySystem shapes the overlay draw list from these each frame.
        ctx.insert_resource(OverlayAssets {
            fonts: std::mem::take(&mut self.loaded_fonts),
            sprite_texture_slots: std::mem::take(&mut self.sprite_texture_slots),
            clip_rects: std::mem::take(&mut self.clip_rects),
            initial_viewport: viewport,
        });

        self.publish_streaming_state(ctx, handoff.frames_in_flight);

        // The op queue backend effects accumulate into, and the slot-allocation
        // authority: the draw-slot free list seeded with the build-time draw
        // count, and the skinned instance pool with the pre-reserved copies.
        ctx.insert_resource(ActiveRenderQueues::new(RenderQueues {
            ops: concinnity_engine::render::frame::ops::RenderOps::default(),
            slots: RenderSlots::new(
                handoff.draw_object_count,
                self.caps.reuses_build_slots,
                handoff.skinned_pool_reservations,
            ),
        }));

        ctx.insert_resource(concinnity_engine::ecs::Parked(self.backend.take()));
        // Beside it, the state tooling edits the running world through: the fog
        // a reload dedupes against, and under hot-reload capture the
        // texture-name map and the source catalogs.
        ctx.insert_resource(PushedFogSettings(handoff.fog));
        if let Some(slots) = handoff.texture_name_slots {
            ctx.insert_resource(slots);
        }
        if let Some(sources) = handoff.hot_reload_sources {
            ctx.insert_resource(sources);
        }

        // SettingsSystem jumps the scene flow and this system ticks it.
        let flow = self.scene_flow.take();
        ctx.insert_resource(if std::mem::take(&mut self.fades_in) {
            ActiveSceneFlow::fading_in(flow)
        } else {
            ActiveSceneFlow::new(flow)
        });
    }
}

// Give a window a loading screen opened the world's title, size and mode.
fn fit_window(window: &mut dyn WindowControl, world: &Window) {
    window.set_title(&world.title);
    window.set_resizable(world.resizable);
    window.set_window_size(world.width, world.height);
    if world.mode != WindowMode::Windowed {
        window.set_window_mode(world.mode);
    }
}
