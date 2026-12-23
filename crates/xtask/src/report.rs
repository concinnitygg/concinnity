// The figures a comparison reads out of `cn bench --report`.

use std::path::Path;
use std::{fs, io};

use serde_json::Value;

/// What a run measured, times in milliseconds.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Report {
    /// Frames measured, none when the run ended within its warm-up.
    pub(crate) frames: u64,
    /// How long those frames took together.
    pub(crate) seconds: f64,
    /// Frames left out because the window was hidden.
    pub(crate) hidden: u64,
    /// One figure for each of [`Self::FIGURES`].
    pub(crate) figures: [f64; Self::FIGURES.len()],
}

impl Report {
    /// Each figure's name, and where the report holds its microseconds.
    pub(crate) const FIGURES: [(&'static str, &'static str); 4] = [
        ("frame p50", "/measured/overall/frame/p50_us"),
        ("frame p99", "/measured/overall/frame/p99_us"),
        ("cpu p50", "/measured/overall/cpu/p50_us"),
        ("gpu p50", "/measured/overall/gpu/p50_us"),
    ];

    pub(crate) fn read(path: &Path) -> io::Result<Self> {
        let failed = |e: io::Error| {
            io::Error::new(e.kind(), format!("could not read {}: {e}", path.display()))
        };
        let bytes = fs::read(path).map_err(failed)?;
        let report = serde_json::from_slice(&bytes).map_err(|e| failed(e.into()))?;
        Self::parse(&report).map_err(|e| failed(io::Error::other(e)))
    }

    fn parse(report: &Value) -> Result<Self, String> {
        let number = |at: &str| {
            report
                .pointer(at)
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("it has no number at {at}"))
        };
        let hidden = report["hidden"]
            .as_array()
            .ok_or("it does not list the hidden frames")?
            .iter()
            .filter_map(|phase| phase["frames"].as_u64())
            .sum();
        let mut figures = [0.0; Self::FIGURES.len()];
        if report["measured"].is_null() {
            return Ok(Self {
                frames: 0,
                seconds: 0.0,
                hidden,
                figures,
            });
        }
        for (figure, (_, at)) in figures.iter_mut().zip(Self::FIGURES) {
            *figure = number(at)? as f64 / 1000.0;
        }
        let frames = number("/measured/overall/frame/count")?;
        let mean = number("/measured/overall/frame/mean_us")?;
        Ok(Self {
            frames,
            seconds: (frames * mean) as f64 / 1e6,
            hidden,
            figures,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_report_reads_in_milliseconds_and_a_field_it_lacks_is_an_error() {
        let times = json!({ "count": 90, "mean_us": 10_000, "p50_us": 8_250, "p99_us": 12_000 });
        let mut report = json!({
            "measured": { "overall": { "frame": times, "cpu": times, "gpu": times } },
            "hidden": [{ "phase": "a", "frames": 2 }, { "phase": "b", "frames": 3 }],
        });
        let read = Report::parse(&report).unwrap();
        assert_eq!((read.frames, read.hidden), (90, 5));
        assert_eq!(read.seconds, 0.9);
        assert_eq!(read.figures, [8.25, 12.0, 8.25, 8.25]);

        report["measured"]["overall"]["gpu"] = json!({});
        let missing = Report::parse(&report).unwrap_err();
        assert!(missing.contains("/gpu/p50_us"), "{missing}");

        report["measured"] = Value::Null;
        assert_eq!(Report::parse(&report).unwrap().frames, 0);
    }
}
