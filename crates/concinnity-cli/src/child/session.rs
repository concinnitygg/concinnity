//! A session's spec as the one argument its child is given.

use std::io;
use std::path::{Path, PathBuf};

use concinnity_engine::launch::{LaunchArgs, Preferences};
use serde::{Deserialize, Serialize};

use crate::session::{SessionSpec, Source};

// A spec as JSON, without its project, which is the child's working directory.
#[derive(Serialize, Deserialize)]
struct Written {
    source: Opens,
    window_size: Option<[u32; 2]>,
    // The launch's command, then its flags.
    launch: Vec<String>,
    preferences: Preferences,
    play: bool,
    loading: bool,
    fresh: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Opens {
    File(PathBuf),
    App(Option<String>),
}

/// `spec` as [`read`] takes it.
///
/// # Errors
///
/// When the file it names is not UTF-8.
pub(super) fn write(spec: &SessionSpec) -> io::Result<String> {
    // Every field is named, so one added later is not left out.
    let SessionSpec {
        project: _,
        source,
        window_size,
        launch,
        preferences,
        play,
        loading,
        fresh,
    } = spec;
    let mut args = vec![launch.command.name().to_string()];
    args.extend(launch.to_args());
    let written = Written {
        source: match source {
            Source::File(path) => Opens::File(path.clone()),
            Source::App(name) => Opens::App(name.clone()),
        },
        window_size: *window_size,
        launch: args,
        preferences: *preferences,
        play: *play,
        loading: *loading,
        fresh: *fresh,
    };
    Ok(serde_json::to_string(&written)?)
}

/// The spec `written` holds, for the project in `project`.
///
/// # Errors
///
/// When [`write`] did not write it.
pub(super) fn read(written: &str, project: &Path) -> io::Result<SessionSpec> {
    let Written {
        source,
        window_size,
        launch,
        preferences,
        play,
        loading,
        fresh,
    } = serde_json::from_str(written)?;
    Ok(SessionSpec {
        project: project.to_path_buf(),
        source: match source {
            Opens::File(path) => Source::File(path),
            Opens::App(name) => Source::App(name),
        },
        window_size,
        launch: LaunchArgs::parse(launch).map_err(|e| super::invalid(e.to_string()))?,
        preferences,
        play,
        loading,
        fresh,
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::path::Path;

    use concinnity_core::platform::Platform;
    use concinnity_engine::components::AaMode;
    use concinnity_engine::launch::{LaunchArgs, LaunchCommand, ScreenshotAt};
    use concinnity_engine::settings::QualityPreset;
    use concinnity_engine::window::WindowMode;

    use super::*;

    const PROJECT: &str = "/work/arena";

    // The spec a child reads back from the argument `spec` is written as.
    fn parsed(spec: &SessionSpec) -> SessionSpec {
        read(&write(spec).unwrap(), Path::new(PROJECT)).unwrap()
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
}
