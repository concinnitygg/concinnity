//! The command line a session's child runs: `cn run` or `cn bench`, driven
//! over stdio, for the session a spec asks for.

use std::ffi::OsString;

use concinnity_engine::launch::Preferences;

use crate::session::{SessionSpec, Source};

/// The arguments after the program that open `spec` in a child. Its project is
/// the child's working directory.
pub(super) fn argv(spec: &SessionSpec) -> Vec<OsString> {
    let mut argv: Vec<OsString> = vec![spec.launch.command.name().into()];
    match &spec.source {
        Source::File(path) => argv.extend(["-f".into(), path.into()]),
        Source::App(Some(name)) => argv.extend(["--app".into(), name.into()]),
        Source::App(None) => {}
    }
    argv.extend(spec.launch.to_args().into_iter().map(OsString::from));
    argv.extend(["--control".into(), "stdio".into()]);
    if let Some([width, height]) = spec.window_size {
        argv.extend(["--window-size".into(), format!("{width}x{height}").into()]);
    }
    if spec.preferences != Preferences::default()
        && let Ok(preferences) = serde_json::to_string(&spec.preferences)
    {
        argv.extend(["--preferences".into(), preferences.into()]);
    }
    if !spec.play {
        argv.push("--gated".into());
    }
    if spec.loading {
        argv.push("--loading".into());
    }
    if spec.fresh {
        argv.push("--fresh".into());
    }
    argv
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::path::Path;

    use clap::Parser;
    use concinnity_core::platform::Platform;
    use concinnity_engine::components::AaMode;
    use concinnity_engine::launch::{LaunchArgs, LaunchCommand, ScreenshotAt};
    use concinnity_engine::settings::QualityPreset;
    use concinnity_engine::window::WindowMode;

    use super::*;
    use crate::cli::Cli;

    const PROJECT: &str = "/work/arena";

    // The spec `cn` reads back from the command line `spec` is run with.
    fn parsed(spec: &SessionSpec) -> SessionSpec {
        let cli = Cli::try_parse_from(std::iter::once("cn".into()).chain(argv(spec)))
            .unwrap_or_else(|e| panic!("{e}"));
        cli.session_spec(Path::new(PROJECT))
            .expect("a controlled run")
    }

    #[test]
    fn a_plain_open_reads_back_as_it_was() {
        let spec = SessionSpec::new(PROJECT, Source::App(None));
        assert_eq!(parsed(&spec), spec);
        let named = SessionSpec::new(PROJECT, Source::App(Some("Arena".to_string())));
        assert_eq!(parsed(&named), named);
    }

    #[test]
    fn a_played_run_with_every_field_reads_back_as_it_was() {
        let spec = SessionSpec {
            project: PROJECT.into(),
            source: Source::File("levels/arena.jsonl".into()),
            window_size: Some([640, 360]),
            launch: LaunchArgs {
                quiet: true,
                background: true,
                graphics_quality: Some(QualityPreset::High),
                graphics_api: Some(Platform::Vulkan),
                window_mode: Some(WindowMode::Borderless),
                graphics_validation: Some(false),
                aa_mode: Some(AaMode::Fxaa),
                upscaling: Some(true),
                ssao: Some(false),
                vsync: Some(false),
                hud: Some(true),
                fixed_frame_rate: NonZeroU32::new(30),
                screenshots_dir: Some("shots".to_string()),
                limit_frames: Some(9),
                limit_fps: Some(0),
                ..LaunchArgs::NONE
            },
            preferences: Preferences {
                graphics_api: Some(Platform::Metal),
                window_mode: Some(WindowMode::Fullscreen),
                hud: Some(false),
                limit_fps: NonZeroU32::new(60),
                max_memory_mb: NonZeroU32::new(2048),
                job_threads: NonZeroU32::new(4),
            },
            play: true,
            loading: true,
            fresh: true,
        };
        assert_eq!(parsed(&spec), spec);
    }

    #[test]
    fn a_benchmark_keeps_its_own_flags() {
        let spec = SessionSpec {
            launch: LaunchArgs {
                command: LaunchCommand::Bench,
                start_at_millis: Some(1_500),
                stop_at_millis: Some(20_000),
                screenshot_at: vec![ScreenshotAt::new(2.0, "a.png")],
                ..LaunchArgs::NONE
            },
            play: true,
            ..SessionSpec::new(PROJECT, Source::App(None))
        };
        assert_eq!(parsed(&spec), spec);
    }

    #[test]
    fn a_gated_session_says_so() {
        let spec = SessionSpec::new(PROJECT, Source::App(None));
        assert!(argv(&spec).contains(&"--gated".into()));
        assert!(!spec.play);
    }
}
