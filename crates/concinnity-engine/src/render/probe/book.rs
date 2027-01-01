//! The bookkeeping of a renderer's reflection probes, shared by every backend:
//! where each probe is placed, the record of every probe whose cube has been
//! baked, and the queue handing placements to the staggered bake. The backends
//! hold only the GPU resources (the cube array and the record buffers).

use alloc::format;
use alloc::vec::Vec;
use core::fmt;

use crate::render::backend::error::{RenderError, RenderResult};
use crate::render::probe::bake::ProbeBakeQueue;
use crate::render::probe::capture::{PrefilterPlan, ProbePlacement};
use crate::render::probe::prop::PropProbeFrame;
use crate::render::uniforms::{IndirectSource, ProbeSet, ProbeUniforms};

/// A world's reflection probes: the placements, one parallax record per
/// installed probe, the bake queue over the placements, and the prop probe's
/// record after them with the object records of its prop.
///
/// Installs run in placement order, so record `i` (and cube `i` of the array
/// the backend bakes into) always describes placement `i`. The shaders read
/// the first [`ProbeBook::count`] records, so a probe that has not been baked
/// yet reflects the sky. The prop probe's cube is the one after the
/// placements', and its record joins once every placement has installed.
///
/// When a probe gives soft light, every placement is captured
/// [`BOUNCE_CAPTURES`] times, one whole pass after another: the first without
/// indirect light, and each later one lit by the cubes as they stand when it
/// starts. A later capture overwrites its probe's cube in place, so the records
/// stand, and the probes after it in the pass read the new cube. The camera's
/// views keep the sky's soft light until the last pass is done, and the probes'
/// then fades in over it.
pub struct ProbeBook {
    placements: Vec<ProbePlacement>,
    records: Vec<ProbeUniforms>,
    queue: ProbeBakeQueue,
    // The pass over the placements under way, and the installs it has had.
    pass: u32,
    pass_installs: usize,
    // Frames the finished bake's soft light has faded in for.
    soft_fade: u32,
    prop_probe: bool,
    prop_subject: [u32; 2],
    prop_ground: [f32; 4],
    revision: u64,
    requested: Option<(Vec<ProbePlacement>, bool)>,
}

/// How many times each placement is captured when a probe gives soft light:
/// each capture after the first adds a bounce.
pub const BOUNCE_CAPTURES: u32 = 3;

/// Frames the probes' soft light takes to replace the sky's once it is baked.
const SOFT_LIGHT_FADE_FRAMES: u32 = 60;

/// How far the bake has come: probes installed out of probes placed, in one
/// pass over the placements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeProgress {
    /// Probes whose cube this pass has baked.
    pub installed: usize,
    /// Probes placed.
    pub placed: usize,
    /// The pass under way, counted from 1.
    pub pass: u32,
    /// How many times each probe is captured.
    pub passes: u32,
}

impl fmt::Display for ProbeProgress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "baked {}/{}", self.installed, self.placed)?;
        if self.passes > 1 {
            write!(f, ", capture {} of {}", self.pass, self.passes)?;
        }
        Ok(())
    }
}

impl Default for ProbeBook {
    fn default() -> Self {
        Self::new()
    }
}

impl ProbeBook {
    /// No placements, so reflections read the sky.
    pub fn new() -> Self {
        Self {
            placements: Vec::new(),
            records: Vec::new(),
            queue: ProbeBakeQueue::new(0),
            pass: 0,
            pass_installs: 0,
            soft_fade: 0,
            prop_probe: false,
            prop_subject: [0; 2],
            prop_ground: [0.0; 4],
            revision: 0,
            requested: None,
        }
    }

    /// Ask for `placements` (and a prop probe's cube when `prop_probe`) to
    /// replace the current ones. The bake places them on its next step, which
    /// is when the cube array is grown for them; a later request before then
    /// replaces this one.
    pub fn request(&mut self, placements: Vec<ProbePlacement>, prop_probe: bool) {
        self.requested = Some((placements, prop_probe));
    }

    /// Bake every placement again, for cubes whose shaders or geometry a
    /// reload has since replaced. The bake's next step abandons a capture in
    /// flight before it draws another face, and the probes reflect the sky
    /// until they rebake. A request already waiting is kept, and a book
    /// without placements asks for nothing.
    pub fn rebake(&mut self) {
        if self.requested.is_none() && !self.placements.is_empty() {
            self.requested = Some((self.placements.clone(), self.prop_probe));
        }
    }

    /// The placements [`Self::request`] asked for and the bake has not placed.
    pub fn take_request(&mut self) -> Option<(Vec<ProbePlacement>, bool)> {
        self.requested.take()
    }

    /// Replace the placements, forgetting every installed probe and queueing
    /// every placement to bake, with a cube for a prop probe after theirs when
    /// `prop_probe`. An empty list leaves reflections on the sky.
    pub fn reset(&mut self, placements: Vec<ProbePlacement>, prop_probe: bool) {
        self.records.clear();
        self.placements = placements;
        self.start_pass(0);
        self.soft_fade = 0;
        self.prop_probe = prop_probe;
        self.revision += 1;
    }

    // Queue every placement for pass `pass` over them.
    fn start_pass(&mut self, pass: u32) {
        self.pass = pass;
        self.pass_installs = 0;
        self.queue = ProbeBakeQueue::new(self.placements.len());
    }

    // How many times each placement is captured.
    fn passes(&self) -> u32 {
        if self.placements.iter().any(|p| p.soft_light) {
            BOUNCE_CAPTURES
        } else {
            1
        }
    }

    /// Where the capture under way takes its indirect light from. Holds for a
    /// whole capture, since a pass ends only once its captures have installed.
    pub fn capture_source(&self) -> IndirectSource {
        match (self.passes(), self.pass) {
            (1, _) => IndirectSource::Sky,
            (_, 0) => IndirectSource::None,
            _ => IndirectSource::Probes,
        }
    }

    /// Whether the capture under way reads the probes' cubes.
    pub(crate) fn capture_reads_probes(&self) -> bool {
        self.capture_source() == IndirectSource::Probes
    }

    /// The header the capture under way reads the probes through: every
    /// placement once each has a cube, and none before. Leaves out the prop
    /// probe, whose prop may move.
    pub fn capture_header(&self) -> ProbeSet {
        if self.capture_reads_probes() {
            ProbeSet {
                soft_light: 1.0,
                ..ProbeSet::new(self.placements.len(), PrefilterPlan::RUNTIME.mips())
            }
        } else {
            ProbeSet::EMPTY
        }
    }

    /// The cube of the array the prop probe is captured into, after every
    /// placement's; `None` when the placements left it none.
    pub fn prop_cube(&self) -> Option<usize> {
        self.prop_probe.then_some(self.placements.len())
    }

    /// Set the prop probe's record from `frame`, which the shaders read once
    /// every placement has installed; `None` withdraws it. Changes the
    /// revision only when the records the shaders read change.
    pub fn set_prop_probe(&mut self, frame: Option<&PropProbeFrame>) {
        let Some(cube) = self.prop_cube() else {
            return;
        };
        if self.records.len() < cube {
            return;
        }
        self.prop_subject = frame.map_or([0; 2], |f| f.records);
        self.prop_ground = frame.map_or([0.0; 4], |f| f.ground);
        let record = frame.map(PropProbeFrame::record);
        let current = self.records.get(cube).copied();
        match (current, record) {
            (Some(old), Some(new)) if bytemuck::bytes_of(&old) == bytemuck::bytes_of(&new) => {
                return;
            }
            (Some(_), Some(new)) => self.records[cube] = new,
            (None, Some(new)) => self.records.push(new),
            (Some(_), None) => {
                self.records.truncate(cube);
            }
            (None, None) => return,
        }
        self.revision += 1;
    }

    /// The next placement to bake and its index, advancing the queue. `None`
    /// once every placement has been handed out.
    pub fn take_next(&mut self) -> Option<(usize, ProbePlacement)> {
        self.queue
            .take_next()
            .map(|index| (index, self.placements[index]))
    }

    /// Whether any placement is still waiting to bake.
    pub fn pending(&self) -> bool {
        self.queue.pending()
    }

    /// Abandon every placement not yet handed out, keeping what installed. A
    /// bake of several passes keeps nothing: its cubes are still missing
    /// bounces, so reflections read the sky instead.
    pub fn abort(&mut self) {
        self.queue.abort();
        if self.passes() > 1 && !self.records.is_empty() {
            self.records.clear();
            self.revision += 1;
        }
    }

    /// Install the probe at `index`, whose cube has finished baking, so the
    /// shaders read its record, and start the next pass once every placement
    /// has installed. Only the next probe in placement order can install:
    /// anything else would pair a record with another probe's cube.
    pub(crate) fn install(&mut self, index: usize) -> RenderResult<ProbeProgress> {
        let next = self.pass_installs;
        let placement = self.placements.get(index).filter(|_| index == next);
        let placement = placement.ok_or_else(|| {
            RenderError::Other(format!(
                "reflection probes: probe {index} baked while probe {next} of {} was next",
                self.placements.len()
            ))
        })?;
        if self.pass == 0 {
            self.records.push(placement.uniforms());
            self.revision += 1;
        }
        self.pass_installs += 1;
        let progress = self.progress();
        if self.pass_installs == self.placements.len() && progress.pass < progress.passes {
            self.start_pass(self.pass + 1);
        }
        Ok(progress)
    }

    /// Fade the probes' soft light in by a frame once every pass has baked.
    pub(crate) fn fade_in_soft_light(&mut self) {
        let passes = self.passes();
        let baked = self.pass + 1 == passes && self.pass_installs == self.placements.len();
        if passes > 1 && baked && self.soft_fade < SOFT_LIGHT_FADE_FRAMES {
            self.soft_fade += 1;
        }
    }

    /// Installed probes: the live count the shaders read.
    pub fn count(&self) -> usize {
        self.records.len()
    }

    // Placed probes, baked or not.
    fn placed(&self) -> usize {
        self.placements.len()
    }

    // This pass's installs out of placed.
    fn progress(&self) -> ProbeProgress {
        ProbeProgress {
            installed: self.pass_installs,
            placed: self.placed(),
            pass: self.pass + 1,
            passes: self.passes(),
        }
    }

    /// The record of every installed probe, in placement order.
    pub fn records(&self) -> &[ProbeUniforms] {
        &self.records
    }

    /// Changes whenever [`Self::records`] does, so a backend can skip
    /// rewriting a copy of them that is already current.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// The header the camera's views read the live count, the cubes' mip count
    /// and the soft light's share from, with the prop probe's prop and ground
    /// while its record is live.
    pub fn header(&self) -> ProbeSet {
        let set = ProbeSet {
            soft_light: self.soft_fade as f32 / SOFT_LIGHT_FADE_FRAMES as f32,
            ..ProbeSet::new(self.count(), PrefilterPlan::RUNTIME.mips())
        };
        let live = self
            .prop_cube()
            .is_some_and(|cube| self.records.len() > cube);
        if !live {
            return set;
        }
        ProbeSet {
            subject: self.prop_subject,
            ground: self.prop_ground,
            ..set
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn placement(x: f32) -> ProbePlacement {
        ProbePlacement::from_center_extents([x, 0.0, 0.0], [1.0; 3])
    }

    fn placed(n: usize) -> ProbeBook {
        let mut book = ProbeBook::new();
        book.reset((0..n).map(|i| placement(i as f32)).collect(), false);
        book
    }

    fn bake_all(book: &mut ProbeBook) {
        while let Some((index, _)) = book.take_next() {
            book.install(index).unwrap();
        }
    }

    #[test]
    fn an_empty_book_reads_the_sky() {
        let mut book = ProbeBook::new();
        assert_eq!(book.count(), 0);
        assert_eq!(book.header().count, 0);
        assert!(!book.pending());
        assert!(book.take_next().is_none());
    }

    // Each record describes the placement at its own index, which is the cube
    // the backend baked it into.
    #[test]
    fn records_stay_aligned_with_placements() {
        let mut book = placed(4);
        bake_all(&mut book);
        assert_eq!(book.count(), 4);
        for (i, record) in book.records().iter().enumerate() {
            assert_eq!(record.probe_pos[0], i as f32);
            assert_eq!(record.box_min[3], 1.0, "record {i} enables parallax");
        }
        let header = book.header();
        assert_eq!(header.count, 4);
        assert_eq!(header.mip_count, PrefilterPlan::RUNTIME.mips());
    }

    #[test]
    fn take_next_hands_out_placements_in_order() {
        let mut book = placed(3);
        let handed: Vec<(usize, f32)> = core::iter::from_fn(|| book.take_next())
            .map(|(i, p)| (i, p.position[0]))
            .collect();
        assert_eq!(handed, [(0, 0.0), (1, 1.0), (2, 2.0)]);
        assert!(!book.pending());
    }

    // An install out of order would pair one probe's record with another's
    // cube, so it is refused and leaves the book as it was.
    #[test]
    fn an_install_out_of_order_is_refused() {
        let mut book = placed(3);
        book.take_next();
        book.take_next();
        assert!(book.install(1).is_err());
        assert!(book.install(7).is_err());
        assert_eq!(book.count(), 0);
        book.install(0).unwrap();
        assert!(book.install(0).is_err(), "a probe installs once");
        assert_eq!(book.install(1).unwrap().installed, 2);
    }

    #[test]
    fn install_reports_progress() {
        let mut book = placed(2);
        book.take_next();
        let progress = book.install(0).unwrap();
        assert_eq!(
            progress,
            ProbeProgress {
                installed: 1,
                placed: 2,
                pass: 1,
                passes: 1,
            }
        );
        assert_eq!(format!("{progress}"), "baked 1/2");
    }

    // The first pass takes no indirect light and reads no probe; the ones after
    // it read every placement, never the prop probe, and leave the records be.
    #[test]
    fn soft_light_captures_start_dark_and_repeat_from_the_probes() {
        let mut book = ProbeBook::new();
        let soft = ProbePlacement {
            soft_light: true,
            ..placement(0.0)
        };
        book.reset(alloc::vec![soft, placement(1.0)], true);
        for pass in 0..BOUNCE_CAPTURES {
            let (source, count) = if pass == 0 {
                (IndirectSource::None, 0)
            } else {
                (IndirectSource::Probes, 2)
            };
            assert_eq!(book.capture_source(), source);
            let header = book.capture_header();
            assert_eq!(header.count, count);
            assert_eq!(header.soft_light, if pass == 0 { 0.0 } else { 1.0 });
            book.fade_in_soft_light();
            assert_eq!(book.header().soft_light, 0.0, "the camera waits");
            book.take_next().unwrap();
            book.take_next().unwrap();
            book.install(0).unwrap();
            assert_eq!(book.capture_source(), source, "one source a pass");
            let progress = book.install(1).unwrap();
            assert_eq!(
                format!("{progress}"),
                format!("baked 2/2, capture {} of {BOUNCE_CAPTURES}", pass + 1)
            );
            book.set_prop_probe(Some(&prop_frame(5.0)));
            assert_eq!(book.count(), 3);
        }
        assert!(!book.pending());
        assert_eq!(book.records()[0].box_min[3], 2.0);
        assert_eq!(book.records()[1].box_min[3], 1.0);
        let mut last = 0.0;
        for _ in 0..SOFT_LIGHT_FADE_FRAMES {
            book.fade_in_soft_light();
            let share = book.header().soft_light;
            assert!(share > last, "{share} after {last}");
            last = share;
        }
        book.fade_in_soft_light();
        assert_eq!(book.header().soft_light, 1.0);
        book.reset(alloc::vec![soft], false);
        assert_eq!(book.header().soft_light, 0.0, "a new bake starts over");
    }

    // A world whose probes give no soft light captures each once, by the sky.
    #[test]
    fn captures_without_soft_light_run_once_under_the_sky() {
        let mut book = placed(2);
        assert_eq!(book.capture_source(), IndirectSource::Sky);
        assert_eq!(book.capture_header().count, 0);
        bake_all(&mut book);
        assert!(!book.pending());
        book.fade_in_soft_light();
        assert_eq!(book.header().soft_light, 0.0);
    }

    // The cubes of an unfinished bake of several passes lack bounces, so none
    // is kept.
    #[test]
    fn an_abort_between_passes_drops_the_dark_probes() {
        let mut book = ProbeBook::new();
        let mut room = placement(0.0);
        room.soft_light = true;
        book.reset(alloc::vec![room], false);
        book.take_next();
        book.install(0).unwrap();
        let installed = book.revision();
        book.abort();
        assert!(!book.pending());
        assert_eq!(book.header().count, 0);
        assert_ne!(book.revision(), installed);
    }

    // An abort keeps what installed and hands nothing more out.
    #[test]
    fn abort_keeps_the_installed_probes() {
        let mut book = placed(3);
        let (index, _) = book.take_next().unwrap();
        book.install(index).unwrap();
        book.abort();
        assert!(!book.pending());
        assert!(book.take_next().is_none());
        assert_eq!(book.count(), 1);
        assert_eq!(book.placed(), 3);
    }

    // A re-placement forgets the installed probes and queues the new list.
    #[test]
    fn reset_forgets_installs_and_requeues() {
        let mut book = placed(2);
        bake_all(&mut book);
        book.reset(alloc::vec![placement(9.0)], false);
        assert_eq!(book.count(), 0);
        assert_eq!(book.placed(), 1);
        assert_eq!(
            book.take_next().map(|(i, p)| (i, p.position[0])),
            Some((0, 9.0))
        );
    }

    // A backend that cannot make room for the cubes resets to nothing, which
    // keeps the sky: nothing placed and nothing queued.
    #[test]
    fn a_reset_to_nothing_keeps_the_sky() {
        let mut book = placed(2);
        bake_all(&mut book);
        book.reset(Vec::new(), false);
        assert_eq!(book.count(), 0);
        assert_eq!(book.placed(), 0);
        assert!(!book.pending());
        assert!(book.take_next().is_none());
    }

    fn prop_frame(x: f32) -> PropProbeFrame {
        PropProbeFrame {
            bounds_min: [x - 1.0, -1.0, -1.0],
            bounds_max: [x + 1.0, 1.0, 1.0],
            ground: [0.0, 1.0, 0.0, -1.0],
            records: [4, 6],
            resolution: 128,
            capture_distance: None,
            sea: false,
        }
    }

    // The prop probe's cube follows the placements', so its record waits for
    // every placement to install and then rides after theirs.
    #[test]
    fn the_prop_record_joins_after_every_placement() {
        let mut book = ProbeBook::new();
        book.reset(alloc::vec![placement(0.0), placement(1.0)], true);
        assert_eq!(book.prop_cube(), Some(2));
        book.set_prop_probe(Some(&prop_frame(5.0)));
        assert_eq!(book.count(), 0, "the placements bake first");
        bake_all(&mut book);
        book.set_prop_probe(Some(&prop_frame(5.0)));
        assert_eq!(book.count(), 3);
        assert_eq!(book.records()[2].probe_pos[0], 5.0);
        book.set_prop_probe(Some(&prop_frame(6.0)));
        assert_eq!(book.count(), 3);
        assert_eq!(book.records()[2].probe_pos[0], 6.0);
        book.set_prop_probe(None);
        assert_eq!(book.count(), 2);
        assert_eq!(book.records()[1].probe_pos[0], 1.0);
    }

    // The header names the prop's records and ground only while its record
    // is live, so a world without one reads an empty range and no plane.
    #[test]
    fn the_header_names_the_prop_only_while_its_record_is_live() {
        let mut book = ProbeBook::new();
        book.reset(alloc::vec![placement(0.0)], true);
        book.set_prop_probe(Some(&prop_frame(5.0)));
        assert_eq!(book.header().subject, [0, 0], "the placement bakes first");
        assert_eq!(book.header().ground, [0.0; 4]);
        bake_all(&mut book);
        book.set_prop_probe(Some(&prop_frame(5.0)));
        assert_eq!(book.header().subject, [4, 6]);
        assert_eq!(book.header().ground, [0.0, 1.0, 0.0, -1.0]);
        book.set_prop_probe(None);
        assert_eq!(book.header().subject, [0, 0]);
        assert_eq!(book.header().ground, [0.0; 4]);
        assert_eq!(placed(1).header().subject, [0, 0]);
    }

    #[test]
    fn a_world_without_a_prop_probe_takes_no_prop_record() {
        let mut book = placed(1);
        bake_all(&mut book);
        assert_eq!(book.prop_cube(), None);
        book.set_prop_probe(Some(&prop_frame(5.0)));
        assert_eq!(book.count(), 1);
    }

    // The records are rewritten only when they change: a prop at rest costs
    // no buffer write.
    #[test]
    fn an_unchanged_prop_record_keeps_the_revision() {
        let mut book = ProbeBook::new();
        book.reset(Vec::new(), true);
        book.set_prop_probe(Some(&prop_frame(1.0)));
        let joined = book.revision();
        book.set_prop_probe(Some(&prop_frame(1.0)));
        assert_eq!(book.revision(), joined);
        book.set_prop_probe(Some(&prop_frame(2.0)));
        assert_ne!(book.revision(), joined);
        let moved = book.revision();
        book.set_prop_probe(None);
        book.set_prop_probe(None);
        assert_eq!(book.revision(), moved + 1);
    }

    // A backend skips its copy of the records while the revision holds, so it
    // must move with every change to them and with nothing else.
    #[test]
    fn the_revision_moves_exactly_when_the_records_do() {
        let mut book = ProbeBook::new();
        let start = book.revision();
        book.reset(alloc::vec![placement(0.0), placement(1.0)], false);
        let placed = book.revision();
        assert_ne!(placed, start);
        let (index, _) = book.take_next().unwrap();
        assert_eq!(
            book.revision(),
            placed,
            "handing out a bake changes no record"
        );
        book.install(index).unwrap();
        let installed = book.revision();
        assert_ne!(installed, placed);
        assert!(book.install(0).is_err());
        assert_eq!(
            book.revision(),
            installed,
            "a refused install changes nothing"
        );
        book.abort();
        assert_eq!(book.revision(), installed, "an abort keeps every record");
    }

    // A rebake asks for the same placements and prop probe again, keeps a
    // request already waiting, and asks for nothing without placements.
    #[test]
    fn a_rebake_requests_the_placements_again() {
        let mut book = placed(2);
        bake_all(&mut book);
        book.rebake();
        let (again, prop) = book.take_request().expect("a rebake request");
        assert_eq!(
            (again.len(), again[1].uniforms().probe_pos[0], prop),
            (2, 1.0, false)
        );
        book.reset(alloc::vec![placement(0.0)], true);
        book.rebake();
        assert_eq!(
            book.take_request().map(|(p, prop)| (p.len(), prop)),
            Some((1, true))
        );
        book.request(alloc::vec![placement(5.0); 3], false);
        book.rebake();
        assert_eq!(book.take_request().map(|(p, _)| p.len()), Some(3));
        let mut empty = ProbeBook::new();
        empty.rebake();
        assert!(empty.take_request().is_none());
    }
}
