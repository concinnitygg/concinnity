// The report a run ends with: the reduction, and what was left out of it.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use serde::Serialize;

use crate::frame_report::hidden::HiddenFrames;
use crate::frame_report::reduce::Report;
use crate::frame_report::report::write_report;
use crate::frame_report::sample::FrameRun;
use crate::simulation::camera::track::status::TrackPickup;
use crate::window::display_mode::DisplayRefresh;

/// What a benchmarked run cost: text for a person through [`Display`](fmt::Display),
/// and every number behind it for a program through [`Serialize`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RunReport {
    // Seconds at the start of the run that are not measured.
    warmup_seconds: f32,
    // The display the run presented to, when the renderer named one.
    display: Option<DisplayRefresh>,
    // What the run measured, `None` when no frame came after the warm-up.
    measured: Option<Report>,
    // Where the camera track picked its subject up, once it has.
    handover: Option<TrackPickup>,
    // Frames past the warm-up left out because the window was hidden.
    hidden: Vec<HiddenPhase>,
}

// Hidden frames in one phase of the run.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct HiddenPhase {
    phase: String,
    frames: u32,
}

impl RunReport {
    pub(super) fn of(
        run: &FrameRun,
        display: Option<DisplayRefresh>,
        handover: Option<TrackPickup>,
        hidden: &HiddenFrames,
    ) -> Self {
        Self {
            warmup_seconds: run.options.warmup_seconds,
            display,
            measured: Report::of(run),
            handover,
            hidden: hidden
                .by_phase()
                .map(|(phase, frames)| HiddenPhase {
                    phase: run.phase_name(phase).to_string(),
                    frames,
                })
                .collect(),
        }
    }
}

impl fmt::Display for RunReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.measured {
            Some(report) => write_report(f, report, self.display)?,
            None => writeln!(
                f,
                "frame report: no frames past the {:.1}s warm-up, so there is nothing to measure",
                self.warmup_seconds,
            )?,
        }
        if let Some(pickup) = self.handover {
            writeln!(
                f,
                "\nhandover: the track picked its subject up at {:.2} s, {:.2} m from its path, going {:.2} m/s",
                pickup.seconds, pickup.gap, pickup.speed,
            )?;
        }
        if self.hidden.is_empty() {
            return Ok(());
        }
        let total: u32 = self.hidden.iter().map(|h| h.frames).sum();
        write!(
            f,
            "frame report: the window was hidden, so {total} frame(s) past the warm-up ("
        )?;
        for (i, HiddenPhase { phase, frames }) in self.hidden.iter().enumerate() {
            let separator = if i == 0 { "" } else { ", " };
            write!(f, "{separator}{phase} {frames}")?;
        }
        writeln!(f, ") were left out of the measurement")
    }
}
