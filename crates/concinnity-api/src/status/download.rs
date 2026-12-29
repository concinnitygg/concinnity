//! A download's progress as status lines, such as
//! "Downloading dxc 1.9.2607: 12.3 MB of 40.1 MB".

use std::time::Instant;

use super::{Pace, Reporter, fraction, megabytes};
use crate::download::Received;

/// Reports one download of `what`.
pub(crate) struct DownloadLines<'a> {
    what: String,
    status: &'a Reporter,
    pace: Pace,
}

impl<'a> DownloadLines<'a> {
    /// Report that the download of `what` has started.
    pub(crate) fn start(what: String, status: &'a Reporter) -> Self {
        Self::start_at(what, status, Instant::now())
    }

    fn start_at(what: String, status: &'a Reporter, now: Instant) -> Self {
        let mut pace = Pace::default();
        pace.due(now, false);
        status.running(&format!("Downloading {what}"), Some(0.0));
        Self { what, status, pace }
    }

    /// Report how much has arrived.
    pub(crate) fn received(&mut self, received: Received) {
        self.received_at(received, Instant::now());
    }

    fn received_at(&mut self, received: Received, now: Instant) {
        let last = received.total == Some(received.bytes);
        if !self.pace.due(now, last) {
            return;
        }
        let what = &self.what;
        let got = megabytes(received.bytes);
        let line = match received.total {
            Some(total) => format!("Downloading {what}: {got} of {}", megabytes(total)),
            None => format!("Downloading {what}: {got}"),
        };
        let progress = received
            .total
            .and_then(|total| fraction(received.bytes, total));
        self.status.running(&line, progress);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::status::tests::kept;

    #[test]
    fn a_download_reports_its_megabytes_and_fraction() {
        let (status, lines) = kept();
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut download = DownloadLines::start_at("dxc 1.9".to_string(), &status, start);
        let got = |bytes, total| Received { bytes, total };
        download.received_at(got(1_000_000, Some(4_000_000)), at(10));
        download.received_at(got(2_000_000, Some(4_000_000)), at(500));
        download.received_at(got(4_000_000, Some(4_000_000)), at(510));
        download.received_at(got(5_000_000, None), at(900));
        let shown: Vec<(String, Option<f32>)> = lines
            .lock()
            .unwrap()
            .iter()
            .map(|(line, progress, _)| (line.clone(), *progress))
            .collect();
        assert_eq!(
            shown,
            [
                ("Downloading dxc 1.9".to_string(), Some(0.0)),
                (
                    "Downloading dxc 1.9: 2.0 MB of 4.0 MB".to_string(),
                    Some(0.5)
                ),
                (
                    "Downloading dxc 1.9: 4.0 MB of 4.0 MB".to_string(),
                    Some(1.0)
                ),
                ("Downloading dxc 1.9: 5.0 MB".to_string(), None),
            ]
        );
    }
}
