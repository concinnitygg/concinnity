//! Runtime application of the Quality-group settings (TAA / SSAO / SSR / SSGI /
//! RT reflections / auto-exposure). Each gates a render pass whose GPU
//! resources (pipelines, render targets) are built once at init from the
//! world's settings assets, so applying a change at runtime means building or
//! tearing down those resources.
//!
//! A change rebuilds only the features its plan names, and never waits on the
//! device. DirectX picks its scene-input and occlusion sources every frame
//! (`scene_srv_for_post`, `ssao_ao_srv_gpu`, and each feature's render-graph
//! gate read the live `Option` state at encode time), so a frame recorded after
//! the apply names only the new resources. A frame recorded before it keeps
//! everything it names alive: a replaced feature's COM objects wait in
//! `retired_effects` for `frames_in_flight + 1` frames, and every
//! shader-visible descriptor a rebuilt feature writes is a fresh slot of the
//! post block, whose freed slots wait out the same window. The transient pool
//! is planned for every reachable feature, so no toggle repacks it.
//!
//! Turning RT on still builds the scene acceleration structure with a CPU wait
//! (`build_rt_accel`, a one-shot fence-waited BLAS + TLAS over current
//! geometry), so a live enable hitches once proportional to triangle count.

use concinnity_engine::gfx::{auto_exposure, render_types};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::backend::feature_plan::{BackendFacts, FeatureChange, FeaturePlan};
use concinnity_engine::render::backend::init;
use concinnity_engine::render::config::ResolvedGraphics;
use concinnity_engine::render::config::apply::{
    FeatureRebuild, RebuildFeature, RebuildSet, SettingsTarget, rebuild_planned,
};
use concinnity_engine::render::post::device::PostExtent;
use concinnity_engine::render::post::disocclusion::DisocclusionPass;
use concinnity_engine::render::post::reflection_denoise::ReflectionDenoiser;
use concinnity_engine::render::post::reflection_path::ReflectionPath;
use concinnity_engine::render::post::rt_reflections;
use concinnity_engine::render::render_graph::{BackendTraits, BuildStatus};
use concinnity_engine::render::shader::pipeline_set::PipelineHost as _;

use super::auto_exposure::AutoExposureResources;
use super::context::DxContext;
use super::post::disocclusion::DxDisocclusionPass;
use super::post::gbuffer::GbufferSlots;
use super::post::post_device::PostTarget;
use super::post::reflection_composite::{DxReflectionCompositePass, build_reflection_composite};
use super::post::rt_reflections::{RetiredRtOutput, RtReflectionsResources};
use super::post::ssao::SsaoResources;
use super::post::ssgi::SsgiResources;
use super::post::ssr::SsrResources;
use super::post::taa::TaaResources;
use super::raytrace::SkinPipeline;
use super::transparent::GlassReflectionLayers;

// The reserved heap slots of the live-toggleable features, kept so a later
// enable builds into them without re-deriving the layout.
#[derive(Clone, Copy)]
pub(in crate::directx) struct QualitySlotHandles {
    pub gbuffer: GbufferSlots,
    pub glass_reflection: super::transparent::GlassReflectionSlots,
}

// A feature's state a settings change replaced, held until no frame in flight
// can name it, then dropped.
#[expect(
    dead_code,
    reason = "held so the COM objects stay valid until the retire pool drops them"
)]
pub(in crate::directx) enum RetiredEffect {
    Taa(TaaResources),
    Ssr(SsrResources),
    Ssgi(SsgiResources),
    Ssao(SsaoResources),
    Composite(DxReflectionCompositePass),
    Blur(PostTarget),
    Denoiser(ReflectionDenoiser<PostTarget>),
    AutoExposure(AutoExposureResources),
    Disocclusion(DxDisocclusionPass),
    RtPass(RtReflectionsResources),
    RtOutput(RetiredRtOutput),
    RtSkin(SkinPipeline),
    GlassLayers(GlassReflectionLayers),
}

impl DxContext {
    // Park `effect` until the frames recorded so far have retired.
    fn retire_effect(&mut self, effect: RetiredEffect) {
        self.retired_effects.push(effect);
    }

    fn render_size(&self) -> (u32, u32) {
        (
            self.targets.extent.render_width,
            self.targets.extent.render_height,
        )
    }

    // The unified G-buffer pre-pass. Kept alive once built (a later toggle-off
    // of the last consumer leaves it resident until the next launch), which is
    // harmless: with no consumer the graph omits its readers. Its three color
    // targets are pooled, and the pool places them whatever the settings.
    fn rebuild_gbuffer(&mut self, wanted: bool) -> RenderResult<()> {
        if wanted && self.gbuffer.is_none() {
            let pooled = self
                .targets
                .transient_pool
                .gbuffer_pooled()
                .ok_or_else(|| {
                    RenderError::Other("transient pool missing the gbuffer color targets".into())
                })?;
            let (width, height) = self.render_size();
            let gbuffer = super::post::gbuffer::GbufferResources::new(
                super::post::gbuffer::GbufferDeviceCtx {
                    alloc: &self.hw.alloc,
                    env: &self.pipeline_env(),
                    hot_reload: self.hot_reload.enabled,
                },
                super::post::gbuffer::GbufferExtent { width, height },
                self.quality_slots.gbuffer,
                &pooled,
            )?;
            self.gbuffer = Some(gbuffer);
        }
        // Also retries what an earlier change failed to bring up for its pre-pass.
        if self.gbuffer.is_some() {
            self.enable_gbuffer_prepass()?;
        }
        Ok(())
    }

    // The TAA resources, present while TAA or the upscaler consumes velocity.
    fn rebuild_taa(&mut self, wanted: bool) -> RenderResult<()> {
        match FeatureChange::of(wanted, self.taa.is_some()) {
            FeatureChange::Build => {
                let (width, height) = self.render_size();
                self.taa = Some(TaaResources::new(&self.post_device(0), width, height)?);
            }
            FeatureChange::Drop => {
                if let Some(old) = self.taa.take() {
                    self.retire_effect(RetiredEffect::Taa(old));
                }
            }
            FeatureChange::Update | FeatureChange::Absent => {}
        }
        Ok(())
    }

    // SSGI. A new trace resolution resizes every target, so it builds a fresh
    // pass; the ray count rides the settings.
    fn rebuild_ssgi(&mut self, g: &ResolvedGraphics) -> RenderResult<()> {
        let wanted = g.ssgi();
        let rescaled = match (wanted, self.ssgi.as_ref()) {
            (Some(settings), Some(live)) => settings.gi_scale != live.settings.gi_scale,
            _ => false,
        };
        match (wanted, self.ssgi.is_some()) {
            (Some(settings), built) if !built || rescaled => {
                let (width, height) = self.render_size();
                let fresh = SsgiResources::new(&self.post_device(0), width, height, settings)?;
                if let Some(old) = self.ssgi.replace(fresh) {
                    self.retire_effect(RetiredEffect::Ssgi(old));
                }
            }
            (Some(settings), _) => {
                if let Some(ssgi) = self.ssgi.as_mut() {
                    ssgi.settings = settings;
                }
            }
            (None, _) => {
                if let Some(old) = self.ssgi.take() {
                    self.retire_effect(RetiredEffect::Ssgi(old));
                }
            }
        }
        Ok(())
    }

    // SSAO over the pool's `ao_output`, which the pool places whatever the
    // settings. The main pass's occlusion binding (`ssao_ao_srv_gpu`) falls
    // back to the 1x1 white slot when it is off.
    fn rebuild_ssao(&mut self, g: &ResolvedGraphics) -> RenderResult<()> {
        match (g.ssao(), self.ssao.resources.is_some()) {
            (Some(settings), false) => {
                let ao_output = self
                    .targets
                    .transient_pool
                    .resource_for("ao_output")
                    .ok_or_else(|| RenderError::Other("transient pool missing ao_output".into()))?
                    .clone();
                let (width, height) = self.render_size();
                let ssao = SsaoResources::new(
                    &self.post_device(0),
                    settings,
                    PostExtent { width, height },
                    &ao_output,
                )?;
                self.ssao.resources = Some(ssao);
            }
            (None, true) => {
                if let Some(old) = self.ssao.resources.take() {
                    self.retire_effect(RetiredEffect::Ssao(old));
                }
            }
            _ => {}
        }
        Ok(())
    }

    // Ray-traced reflections: turning on builds the pass and BVH, turning off
    // retires both and the post scene falls back next frame. The glass reflection
    // pre-pass follows the trace divisor.
    fn rebuild_rt(
        &mut self,
        settings: Option<rt_reflections::RtReflectionSettings>,
    ) -> RenderResult<()> {
        let size = self.render_size();
        match (settings, self.rt_reflections.as_mut()) {
            (Some(settings), Some(rt)) => {
                if let Some(old) = rt.retrace(&self.hw.device, &self.post, settings, size)? {
                    self.retire_effect(RetiredEffect::RtOutput(old));
                }
            }
            (Some(settings), None) => self.build_rt_runtime(settings),
            (None, Some(_)) => {
                if let Some(old) = self.rt_reflections.take() {
                    self.retire_effect(RetiredEffect::RtPass(old));
                }
                if let Some(old) = self.rt.skin.take() {
                    self.retire_effect(RetiredEffect::RtSkin(old));
                }
                if let Some(accel) = self.rt.accel.take() {
                    self.rt.retired.push(self.rt.retire_tick, accel);
                }
            }
            (None, None) => {}
        }
        let divisor = self
            .rt_reflections
            .as_ref()
            .map_or(1, |rt| rt.settings.divisor);
        let Some(mut t) = self.transparent.take() else {
            return Ok(());
        };
        let replaced = t.set_reflection_divisor(&self.post_device(0), size, divisor);
        self.transparent = Some(t);
        if let Some(old) = replaced? {
            self.retire_effect(RetiredEffect::GlassLayers(old));
        }
        Ok(())
    }

    // The reflection composite, present whenever a resolve can composite, after
    // the RT state settles; a new blur resolution applies in place.
    fn rebuild_reflection_composite(
        &mut self,
        g: &ResolvedGraphics,
        plan: &FeaturePlan,
    ) -> RenderResult<()> {
        let wanted = ReflectionPath::new(
            plan.ssr,
            self.rt_reflections.is_some(),
            self.rt.accel.is_some(),
        )
        .composite();
        let (width, height) = self.render_size();
        let denoise = self.rt_reflections.as_ref().map(|rt| rt.settings.divisor);
        match FeatureChange::of(wanted, self.reflection_composite.is_some()) {
            FeatureChange::Build => {
                let rc = build_reflection_composite(
                    &self.post_device(0),
                    g.reflection_blur_scale(),
                    (width, height),
                    denoise,
                )?;
                self.reflection_composite = Some(rc);
            }
            FeatureChange::Drop => {
                if let Some(old) = self.reflection_composite.take() {
                    self.retire_effect(RetiredEffect::Composite(old));
                }
            }
            FeatureChange::Update => {
                if let Some(mut rc) = self.reflection_composite.take() {
                    let extent = PostExtent { width, height };
                    let replaced =
                        rc.set_blur_scale(&self.post_device(0), g.reflection_blur_scale(), extent);
                    // The denoiser follows the ray-traced resolve and its trace
                    // scale.
                    let denoiser = rc.set_denoise(&self.post_device(0), denoise, extent);
                    self.reflection_composite = Some(rc);
                    if let Some(old) = replaced? {
                        self.retire_effect(RetiredEffect::Blur(old));
                    }
                    if let Some(old) = denoiser? {
                        self.retire_effect(RetiredEffect::Denoiser(old));
                    }
                }
            }
            FeatureChange::Absent => {}
        }
        Ok(())
    }

    // Auto-exposure: its own root UAVs and readback ring, no descriptor-heap
    // slots. When it turns off the static authored EV drives exposure again
    // (the plan pushes the composite after this), so only the GPU and
    // adaptation state is swapped here.
    fn rebuild_auto_exposure(&mut self, g: &ResolvedGraphics, wanted: bool) -> RenderResult<()> {
        match FeatureChange::of(wanted, self.auto_exposure.resources.is_some()) {
            FeatureChange::Build => {
                let resources = AutoExposureResources::new(
                    &self.hw.alloc,
                    &self.pipeline_env(),
                    self.hot_reload.enabled,
                )?;
                self.auto_exposure.resources = Some(resources);
                self.auto_exposure.adaptation = g.auto_exposure().map(|settings| {
                    auto_exposure::ExposureAdaptation::new(settings, g.auto_exposure_bias_ev())
                });
            }
            FeatureChange::Drop => {
                if let Some(old) = self.auto_exposure.resources.take() {
                    self.retire_effect(RetiredEffect::AutoExposure(old));
                }
                self.auto_exposure.adaptation = None;
            }
            FeatureChange::Update | FeatureChange::Absent => {}
        }
        Ok(())
    }

    fn build_status(&self) -> BuildStatus {
        BuildStatus {
            taa: self.taa.is_some(),
            ssao: self.ssao.resources.is_some(),
            ssr_resolve: self.ssr.as_ref().is_some_and(|s| s.resolve.is_some()),
            rt_pass: self.rt_reflections.is_some(),
            ssgi: self.ssgi.is_some(),
            auto_exposure: self.auto_exposure.resources.is_some(),
            gbuffer: self.gbuffer.is_some(),
        }
    }

    // Build RT reflections and the BVH for a live toggle-on, like init: a compile
    // failure stays on SSR, and an empty scene leaves the BVH `None` until seeded.
    // The skin pipeline builds first, since skinned geometry decides whether a
    // scene without static geometry gets a BVH.
    fn build_rt_runtime(&mut self, settings: rt_reflections::RtReflectionSettings) {
        let hot_reload = self.hot_reload.enabled;
        let rt = match RtReflectionsResources::new(
            super::post::rt_reflections::RtBuildContext {
                alloc: &self.hw.alloc,
                width: self.targets.extent.render_width,
                height: self.targets.extent.render_height,
            },
            settings,
            &self.post,
            super::post::rt_reflections::RtBuildInit {
                env: &self.pipeline_env(),
                hot_reload,
            },
        ) {
            Ok(rt) => rt,
            Err(e) => {
                tracing::warn!("RT reflections pass build failed (keeping SSR): {e}");
                return;
            }
        };
        self.rt_reflections = Some(rt);
        self.rt.skin = super::raytrace::build_rt_skin(&self.hw.device, hot_reload);
        self.rebuild_rt_accel();
    }
}

impl FeatureRebuild for DxContext {
    // RT is gated on the GPU reporting the DXR 1.1 tier. TAA resources stay
    // present while the built upscaler consumes the velocity pre-pass; the
    // TAA resolve is then dropped from the graph.
    fn backend_facts(&self) -> BackendFacts {
        BackendFacts {
            rt_capable: self.hw.rt_capable,
            upscaling: self.upscale.backend.is_some(),
        }
    }

    fn rebuild_feature(
        &mut self,
        feature: RebuildFeature,
        graphics: &ResolvedGraphics,
        plan: &FeaturePlan,
    ) -> RenderResult<()> {
        match feature {
            RebuildFeature::GBuffer => self.rebuild_gbuffer(plan.gbuffer),
            RebuildFeature::Taa => self.rebuild_taa(plan.temporal),
            RebuildFeature::Ssao => self.rebuild_ssao(graphics),
            // After the loop, with SSGI and RT, which share its resources.
            RebuildFeature::Ssr => Ok(()),
            RebuildFeature::Ssgi => self.rebuild_ssgi(graphics),
            RebuildFeature::RtReflections => self.rebuild_rt(plan.rt),
            RebuildFeature::ReflectionComposite => {
                self.rebuild_reflection_composite(graphics, plan)
            }
            RebuildFeature::AutoExposure => {
                self.rebuild_auto_exposure(graphics, plan.auto_exposure)
            }
        }
    }

    // The SSR resources: built whenever SSR, SSGI or RT runs, with the resolve
    // half only while SSR itself does. A change in either builds a fresh set.
    fn reconcile_reflections(
        &mut self,
        graphics: &ResolvedGraphics,
        plan: &FeaturePlan,
    ) -> RenderResult<()> {
        let has_resolve = self.ssr.as_ref().map(|s| s.resolve.is_some());
        let wanted = plan.ssr_resources.then_some(plan.ssr);
        if wanted == has_resolve {
            return Ok(());
        }
        let fresh = match wanted {
            Some(resolve) => {
                let (width, height) = self.render_size();
                Some(SsrResources::new(
                    &self.post_device(0),
                    width,
                    height,
                    graphics.ssr().filter(|_| resolve),
                )?)
            }
            None => None,
        };
        if let Some(old) = std::mem::replace(&mut self.ssr, fresh) {
            self.retire_effect(RetiredEffect::Ssr(old));
        }
        Ok(())
    }

    // The disocclusion mark follows the G-buffer and the TAA resources the
    // features above left built.
    fn reconcile_disocclusion(&mut self) -> RenderResult<()> {
        match FeatureChange::of(self.disocclusion_wanted(), self.disocclusion.is_some()) {
            FeatureChange::Build => {
                let extent = self.disocclusion_extent();
                self.disocclusion = Some(DisocclusionPass::new(&self.post_device(0), extent)?);
            }
            FeatureChange::Drop => {
                if let Some(old) = self.disocclusion.take() {
                    self.retire_effect(RetiredEffect::Disocclusion(old));
                }
            }
            FeatureChange::Update | FeatureChange::Absent => {}
        }
        Ok(())
    }

    // Gate the runtime-switched passes on `graphics` and what is built now.
    // Every scene target set carries the reactive mask, and the post chain
    // picks its scene input each frame.
    fn refresh_gates(&mut self, graphics: &ResolvedGraphics) {
        let traits = BackendTraits {
            reactive_mask: true,
            composite_scene_fixed: false,
        };
        self.state
            .planner
            .configure(graphics, &self.build_status(), traits);
    }
}

impl SettingsTarget for DxContext {
    fn built_shadow_maps(&self) -> init::ShadowMapSizes {
        self.shadow.map_sizes()
    }

    // Rebuild `features` to match `graphics`, between frames (the GraphicsSystem
    // drain runs before the next `draw_frame`). A feature whose build fails
    // keeps its previous state; the first error comes back once every feature
    // has run.
    fn rebuild_features(
        &mut self,
        graphics: &ResolvedGraphics,
        features: RebuildSet,
    ) -> RenderResult<()> {
        rebuild_planned(self, graphics, features)
    }

    // Update the live scalar tunables of the SSAO / SSR / SSGI / auto-exposure
    // passes, read again next frame. Features not live are skipped, including SSR
    // without its resolve half. SSGI's trace resolution rides its rebuild.
    fn push_feature_params(&mut self, graphics: &ResolvedGraphics) {
        if let (Some(live), Some(res)) = (graphics.ssao(), self.ssao.resources.as_mut()) {
            res.settings = live;
        }
        if let (Some(live), Some(res)) = (graphics.ssr(), self.ssr.as_mut())
            && let Some(r) = res.resolve.as_mut()
        {
            r.settings = live;
        }
        if let (Some(live), Some(res)) = (graphics.ssgi(), self.ssgi.as_mut()) {
            res.settings.intensity = live.intensity;
            res.settings.max_distance = live.max_distance;
        }
        if let (Some(live), Some(cur)) = (
            graphics.auto_exposure(),
            self.auto_exposure.adaptation.as_mut(),
        ) {
            cur.settings = live;
        }
        self.refresh_gates(graphics);
    }

    // Replace the live post-process tunables, pushed to the bloom + composite
    // shaders each frame. The composite's display-output flags are not part of
    // the payload, so the EDR path negotiated at init survives every push.
    fn push_post_process(&mut self, tunables: render_types::PostProcessTunables) {
        self.post_process.set_tunables(tunables);
    }

    // Set the live ambient (IBL) scale and re-arm every CBV slot. A no-op when the
    // value is unchanged.
    fn push_ambient(&mut self, value: f32) {
        self.state.lights.set_ambient(value);
    }

    fn push_shadow_cadence(&mut self, cadence: init::ShadowCadence) {
        self.state.planner.shadow.cadence = cadence;
    }

    // Only the sync interval changes. Tearing needs the swapchain created with
    // vsync off; otherwise interval 0 presents uncapped without it.
    fn push_vsync(&mut self, on: bool) {
        self.swapchain.present_sync_interval = u32::from(on);
    }
}
