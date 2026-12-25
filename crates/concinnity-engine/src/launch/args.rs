// Writing a launch back out as the flags that ask for it.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::{LaunchArgs, ScreenshotAt};
use crate::gfx::view_modes::ShowFlags;

impl LaunchArgs {
    /// The flags [`parse`](Self::parse) reads back into this launch, its
    /// command left out.
    pub fn to_args(&self) -> Vec<String> {
        // Every field is named, so one added later is not left out.
        let Self {
            command: _,
            quiet,
            background,
            graphics_quality,
            graphics_api,
            window_mode,
            graphics_validation,
            aa_mode,
            upscaling,
            upscaler,
            render_scale,
            ssao,
            ssr,
            ssgi,
            rt_dynamic,
            rt_reflections,
            rt_skinned_geometry,
            vsync,
            hud,
            dlss_preset,
            fixed_frame_rate,
            screenshots_dir,
            show,
            limit_frames,
            limit_fps,
            start_at_millis,
            stop_at_millis,
            screenshot_at,
            report,
        } = self;
        let mut args = Vec::new();
        let mut switch = |name: &str, state: Option<bool>| match state {
            Some(true) => args.push(format!("--{name}")),
            Some(false) => args.push(format!("--no-{name}")),
            None => {}
        };
        switch("quiet", quiet.then_some(true));
        switch("background", background.then_some(true));
        switch("graphics-validation", *graphics_validation);
        switch("upscaling", *upscaling);
        switch("ssao", *ssao);
        switch("ssr", *ssr);
        switch("ssgi", *ssgi);
        switch("rt-reflections", *rt_reflections);
        switch("rt-skinned-geometry", *rt_skinned_geometry);
        switch("vsync", *vsync);
        switch("hud", *hud);

        let valued = [
            (
                "graphics-quality",
                graphics_quality.map(|q| q.name().to_ascii_lowercase()),
            ),
            ("graphics-api", graphics_api.map(|p| p.key().to_string())),
            ("window-mode", window_mode.map(|m| m.as_str().to_string())),
            ("aa-mode", aa_mode.map(|m| m.as_str().to_string())),
            ("upscaler", upscaler.map(|u| u.as_str().to_string())),
            ("render-scale", render_scale.map(|s| s.as_str().to_string())),
            ("rt-dynamic", rt_dynamic.map(|m| m.key().to_string())),
            (
                "dlss-preset",
                dlss_preset.map(|p| p.label().to_ascii_lowercase()),
            ),
            ("fixed-frame-rate", fixed_frame_rate.map(|r| r.to_string())),
            ("screenshots-dir", screenshots_dir.clone()),
            ("limit-frames", limit_frames.map(|n| n.to_string())),
            ("limit-fps", limit_fps.map(|n| n.to_string())),
            ("start-at", start_at_millis.map(seconds)),
            ("stop-at", stop_at_millis.map(seconds)),
            ("report", report.clone()),
        ];
        for (name, value) in valued {
            if let Some(value) = value {
                args.push(format!("--{name}"));
                args.push(value);
            }
        }
        for (pass, name) in ShowFlags::NAMED {
            if !show.contains(pass) {
                args.push("--hide-pass".to_string());
                args.push(name.to_string());
            }
        }
        for shot in screenshot_at {
            args.push("--screenshot-at".to_string());
            args.push(screenshot(shot));
        }
        args
    }
}

// Milliseconds of the run as the seconds a flag names them in.
fn seconds(millis: u32) -> String {
    format!("{}.{:03}", millis / 1000, millis % 1000)
}

fn screenshot(shot: &ScreenshotAt) -> String {
    format!("{}:{}", seconds(shot.millis), shot.file)
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroU32;

    use super::*;
    use crate::components::{AaMode, UpscaleQuality, UpscalerBackend};
    use crate::launch::LaunchCommand;
    use crate::render::output::dlss::DlssPreset;
    use crate::render::rt_accel::geom::RtDynamicMode;
    use crate::settings::QualityPreset;
    use crate::window::WindowMode;
    use concinnity_core::platform::Platform;

    fn round_trip(args: &LaunchArgs) -> LaunchArgs {
        let flags = args.to_args();
        let command = args.command.name().to_string();
        LaunchArgs::parse(core::iter::once(command).chain(flags)).expect("the flags parse")
    }

    #[test]
    fn a_launch_that_asks_for_nothing_has_no_flags() {
        assert!(LaunchArgs::NONE.to_args().is_empty());
    }

    #[test]
    fn every_field_reads_back_as_it_was() {
        let all = LaunchArgs {
            command: LaunchCommand::Bench,
            quiet: true,
            background: true,
            graphics_quality: Some(QualityPreset::Ultra),
            graphics_api: Some(Platform::Vulkan),
            window_mode: Some(WindowMode::Fullscreen),
            graphics_validation: Some(false),
            aa_mode: Some(AaMode::Fxaa),
            upscaling: Some(false),
            upscaler: Some(UpscalerBackend::Dlss),
            render_scale: Some(UpscaleQuality::UltraPerformance),
            ssao: Some(false),
            ssr: Some(true),
            ssgi: Some(false),
            rt_dynamic: Some(RtDynamicMode::Rebuild),
            rt_reflections: Some(true),
            rt_skinned_geometry: Some(false),
            vsync: Some(true),
            hud: Some(false),
            dlss_preset: Some(DlssPreset::M),
            fixed_frame_rate: NonZeroU32::new(60),
            screenshots_dir: Some("shots/vk".into()),
            show: ShowFlags::all()
                .with(ShowFlags::FOG, false)
                .with(ShowFlags::REACTIVE, false),
            limit_frames: Some(600),
            limit_fps: Some(144),
            start_at_millis: Some(96_500),
            stop_at_millis: Some(120_000),
            screenshot_at: alloc::vec![
                ScreenshotAt::new(12.5, "beach.png"),
                ScreenshotAt::new(30.001, "late/at.png"),
            ],
            report: Some("out/report.json".into()),
        };
        assert_eq!(round_trip(&all), all);

        let run = LaunchArgs {
            vsync: Some(false),
            graphics_quality: Some(QualityPreset::Custom),
            ..LaunchArgs::NONE
        };
        assert_eq!(round_trip(&run), run);
    }
}
