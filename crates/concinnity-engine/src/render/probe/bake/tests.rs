use super::*;
use crate::render::probe::book::BOUNCE_CAPTURES;
use alloc::string::ToString;
use alloc::vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Start(usize),
    Face(usize, usize),
    Begin(usize),
    Mip(usize, u32),
    Finish(usize),
    Abandon {
        capture: Option<usize>,
        prefilter: Option<usize>,
    },
}

// What a failing step is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    Start,
    Face(usize),
    Begin,
    Mip(u32),
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "independent backend behaviors the tests toggle"
)]
struct Mock {
    scene: SceneState,
    events: Vec<Event>,
    supported: bool,
    ready: bool,
    // Whether a capture may start while a convolution is in flight.
    overlaps: bool,
    faces_retire: bool,
    mips_retire: bool,
    reserve_fails: bool,
    reserved: usize,
    fault: Option<Fault>,
    // The bake `with_probe_bake` lends out.
    bake: Bake,
}

impl Mock {
    // A device past its first frame, so captures may start.
    fn new() -> Self {
        let mut mock = Self::unfinished();
        crate::test_support::finish_a_frame(&mut mock.scene);
        mock
    }

    // A device before any frame has finished.
    fn unfinished() -> Self {
        Self {
            scene: crate::test_support::empty_scene(),
            events: Vec::new(),
            supported: true,
            ready: true,
            overlaps: true,
            faces_retire: true,
            mips_retire: true,
            reserve_fails: false,
            reserved: 0,
            fault: None,
            bake: Bake::default(),
        }
    }

    fn fails(&self, fault: Fault) -> RenderResult<()> {
        if self.fault == Some(fault) {
            Err(RenderError::Other("injected".to_string()))
        } else {
            Ok(())
        }
    }

    // The events since the last call.
    fn drain(&mut self) -> Vec<Event> {
        core::mem::take(&mut self.events)
    }
}

impl ProbeBakeDevice for Mock {
    type Capture = usize;
    type Prefilter = usize;
    type Frame<'f> = ();

    fn scene_state(&mut self) -> &mut SceneState {
        &mut self.scene
    }

    fn probe_bake_mut(&mut self) -> &mut Bake {
        &mut self.bake
    }

    fn capture_supported(&self) -> bool {
        self.supported
    }

    fn capture_ready(&self, prefilter_in_flight: bool) -> bool {
        self.ready && (self.overlaps || !prefilter_in_flight)
    }

    fn reserve_cubes(&mut self, count: usize) -> RenderResult<()> {
        self.reserved = count;
        if self.reserve_fails {
            Err(RenderError::Other(alloc::format!("no room for {count}")))
        } else {
            Ok(())
        }
    }

    fn start_capture(&mut self, (): &(), index: usize, _: ProbePlacement) -> RenderResult<usize> {
        self.fails(Fault::Start)?;
        self.events.push(Event::Start(index));
        Ok(index)
    }

    fn render_face(&mut self, (): &(), capture: &mut usize, face: usize) -> RenderResult<()> {
        self.fails(Fault::Face(face))?;
        self.events.push(Event::Face(*capture, face));
        Ok(())
    }

    fn capture_retired(&self, _: &usize) -> bool {
        self.faces_retire
    }

    fn begin_prefilter(&mut self, index: usize, capture: usize) -> RenderResult<usize> {
        assert_eq!(index, capture);
        self.fails(Fault::Begin)?;
        self.events.push(Event::Begin(index));
        Ok(index)
    }

    fn prefilter_mip(&mut self, prefilter: &mut usize, mip: u32) -> RenderResult<()> {
        self.fails(Fault::Mip(mip))?;
        self.events.push(Event::Mip(*prefilter, mip));
        Ok(())
    }

    fn prefilter_retired(&self, _: &usize) -> bool {
        self.mips_retire
    }

    fn finish_prefilter(&mut self, prefilter: usize) {
        self.events.push(Event::Finish(prefilter));
    }

    fn abandon(&mut self, capture: Option<usize>, prefilter: Option<usize>) {
        self.events.push(Event::Abandon { capture, prefilter });
    }
}

type Bake = ProbeBake<usize, usize>;

const MIPS: u32 = PrefilterPlan::RUNTIME.mips();

fn placements(n: usize) -> Vec<ProbePlacement> {
    (0..n)
        .map(|i| ProbePlacement::from_center_extents([i as f32, 0.0, 0.0], [1.0; 3]))
        .collect()
}

fn placed(n: usize) -> (Bake, Mock) {
    let mut bake = Bake::default();
    let mut mock = Mock::new();
    bake.place(&mut mock, placements(n), false).unwrap();
    (bake, mock)
}

// Advance one frame that should not fail.
fn step(bake: &mut Bake, mock: &mut Mock) {
    let report = bake.advance(mock, &());
    assert!(report.failed.is_none(), "{:?}", report.failed);
}

// Advance until the queue drains and nothing is in flight, failing a test that
// never gets there.
fn run_to_idle(bake: &mut Bake, mock: &mut Mock) -> Vec<BakeReport> {
    let mut reports = Vec::new();
    for _ in 0..1000 {
        if !mock.scene.probes.pending() && bake.capture().is_none() && bake.prefilter().is_none() {
            return reports;
        }
        reports.push(bake.advance(mock, &()));
    }
    panic!("the bake never drained");
}

fn one_probe_events(index: usize) -> Vec<Event> {
    let mut events = vec![Event::Start(index)];
    events.extend((0..CAPTURE_FACES).map(|f| Event::Face(index, f)));
    events.push(Event::Begin(index));
    events.extend((0..MIPS).map(|m| Event::Mip(index, m)));
    events.push(Event::Finish(index));
    events
}

#[test]
fn one_probe_renders_every_face_then_convolves_every_mip_then_installs() {
    let (mut bake, mut mock) = placed(1);
    let reports = run_to_idle(&mut bake, &mut mock);
    assert_eq!(mock.drain(), one_probe_events(0));
    assert_eq!(mock.scene.probes.count(), 1);
    let installs: Vec<ProbeProgress> = reports.iter().filter_map(|r| r.installed).collect();
    assert_eq!(
        installs,
        [ProbeProgress {
            installed: 1,
            placed: 1,
            pass: 1,
            passes: 1,
        }]
    );
    assert!(reports.iter().all(|r| r.failed.is_none()));
}

#[test]
fn each_frame_submits_at_most_one_face_and_one_mip() {
    let (mut bake, mut mock) = placed(3);
    for _ in 0..200 {
        step(&mut bake, &mut mock);
        let events = mock.drain();
        let faces = events
            .iter()
            .filter(|e| matches!(e, Event::Face(..)))
            .count();
        let mips = events
            .iter()
            .filter(|e| matches!(e, Event::Mip(..)))
            .count();
        let starts = events
            .iter()
            .filter(|e| matches!(e, Event::Start(_)))
            .count();
        assert!(faces <= 1 && mips <= 1 && starts <= 1, "{events:?}");
    }
    assert_eq!(mock.scene.probes.count(), 3);
}

// The first frame only builds the capture; mip 0 rides the frame that hands
// the capture over.
#[test]
fn the_budget_spreads_one_probe_over_its_faces_and_mips() {
    let (mut bake, mut mock) = placed(1);
    let frames = run_to_idle(&mut bake, &mut mock).len();
    let expected = 1 + CAPTURE_FACES + MIPS as usize + 1;
    assert_eq!(frames, expected);
}

#[test]
fn the_next_capture_overlaps_the_previous_convolution() {
    let (mut bake, mut mock) = placed(2);
    run_to_idle(&mut bake, &mut mock);
    let events = mock.drain();
    let second_start = events.iter().position(|e| *e == Event::Start(1)).unwrap();
    let first_finish = events.iter().position(|e| *e == Event::Finish(0)).unwrap();
    assert!(second_start < first_finish, "{events:?}");
    assert_eq!(mock.scene.probes.count(), 2);
}

#[test]
fn a_device_that_cannot_overlap_starts_after_the_install() {
    let (mut bake, mut mock) = placed(2);
    mock.overlaps = false;
    run_to_idle(&mut bake, &mut mock);
    let events = mock.drain();
    let mut expected = one_probe_events(0);
    expected.extend(one_probe_events(1));
    assert_eq!(events, expected);
}

#[test]
fn installs_follow_placement_order() {
    let (mut bake, mut mock) = placed(4);
    run_to_idle(&mut bake, &mut mock);
    let finished: Vec<usize> = mock
        .drain()
        .into_iter()
        .filter_map(|e| match e {
            Event::Finish(i) => Some(i),
            _ => None,
        })
        .collect();
    assert_eq!(finished, [0, 1, 2, 3]);
    for (i, record) in mock.scene.probes.records().iter().enumerate() {
        assert_eq!(record.probe_pos[0], i as f32);
    }
}

#[test]
fn the_convolution_waits_for_the_faces_to_retire() {
    let (mut bake, mut mock) = placed(1);
    mock.faces_retire = false;
    for _ in 0..20 {
        step(&mut bake, &mut mock);
    }
    let events = mock.drain();
    assert_eq!(events.len(), 1 + CAPTURE_FACES, "{events:?}");
    mock.faces_retire = true;
    step(&mut bake, &mut mock);
    assert_eq!(mock.drain(), [Event::Begin(0), Event::Mip(0, 0)]);
}

#[test]
fn the_install_waits_for_the_convolution_to_retire() {
    let (mut bake, mut mock) = placed(1);
    mock.mips_retire = false;
    for _ in 0..50 {
        step(&mut bake, &mut mock);
    }
    assert_eq!(mock.scene.probes.count(), 0);
    assert!(bake.prefilter().is_some());
    mock.mips_retire = true;
    let report = bake.advance(&mut mock, &());
    assert_eq!(report.installed.map(|p| p.installed), Some(1));
    assert_eq!(mock.drain().last(), Some(&Event::Finish(0)));
}

#[test]
fn a_capture_waits_for_a_free_convolution_slot() {
    let (mut bake, mut mock) = placed(2);
    mock.mips_retire = false;
    for _ in 0..50 {
        step(&mut bake, &mut mock);
    }
    // The second probe captured every face but cannot hand over while the
    // first still holds the convolution slot.
    let begins = mock
        .drain()
        .into_iter()
        .filter(|e| matches!(e, Event::Begin(_)))
        .count();
    assert_eq!(begins, 1);
    assert!(bake.capture().is_some());
}

#[test]
fn a_scene_that_is_not_ready_keeps_the_queue() {
    let (mut bake, mut mock) = placed(2);
    mock.ready = false;
    for _ in 0..10 {
        step(&mut bake, &mut mock);
    }
    assert!(mock.drain().is_empty());
    assert!(mock.scene.probes.pending());
    mock.ready = true;
    run_to_idle(&mut bake, &mut mock);
    assert_eq!(mock.scene.probes.count(), 2);
}

#[test]
fn an_unsupported_device_abandons_the_queue_and_keeps_what_installed() {
    let (mut bake, mut mock) = placed(3);
    while mock.scene.probes.count() < 1 {
        step(&mut bake, &mut mock);
    }
    // The install frame handed probe 1 to the convolution; the next one starts
    // probe 2's capture beside it.
    step(&mut bake, &mut mock);
    mock.drain();
    mock.supported = false;
    let report = bake.advance(&mut mock, &());
    assert!(report.failed.is_none() && report.installed.is_none());
    assert_eq!(
        mock.drain(),
        [Event::Abandon {
            capture: Some(2),
            prefilter: Some(1)
        }]
    );
    assert!(!mock.scene.probes.pending());
    assert_eq!(mock.scene.probes.count(), 1);
    assert!(bake.capture().is_none() && bake.prefilter().is_none());
}

#[test]
fn an_idle_bake_asks_the_device_nothing() {
    let (mut bake, mut mock) = placed(0);
    mock.supported = false;
    step(&mut bake, &mut mock);
    assert!(mock.drain().is_empty());
}

fn fail_at(fault: Fault) -> (Bake, Mock, Vec<BakeReport>) {
    let (mut bake, mut mock) = placed(3);
    // Let the first probe install so the failure has something to keep.
    while mock.scene.probes.count() < 1 {
        step(&mut bake, &mut mock);
    }
    mock.fault = Some(fault);
    let reports = run_to_idle(&mut bake, &mut mock);
    (bake, mock, reports)
}

#[test]
fn a_failed_step_abandons_both_slots_and_the_queue() {
    for fault in [
        Fault::Start,
        Fault::Face(3),
        Fault::Begin,
        Fault::Mip(0),
        Fault::Mip(4),
    ] {
        let (bake, mock, reports) = fail_at(fault);
        let failures: Vec<&BakeFailure> =
            reports.iter().filter_map(|r| r.failed.as_ref()).collect();
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].kept, mock.scene.probes.count());
        assert!(!mock.scene.probes.pending());
        assert!(bake.capture().is_none() && bake.prefilter().is_none());
        assert!(mock.scene.probes.count() >= 1);
    }
}

#[test]
fn a_failed_face_releases_the_capture_through_the_device() {
    let (mut bake, mut mock) = placed(1);
    mock.fault = Some(Fault::Face(2));
    run_to_idle(&mut bake, &mut mock);
    assert_eq!(
        mock.drain(),
        [
            Event::Start(0),
            Event::Face(0, 0),
            Event::Face(0, 1),
            Event::Abandon {
                capture: Some(0),
                prefilter: None
            },
        ]
    );
    assert_eq!(mock.scene.probes.count(), 0);
}

#[test]
fn a_failed_first_mip_releases_the_new_convolution() {
    let (mut bake, mut mock) = placed(1);
    mock.fault = Some(Fault::Mip(0));
    run_to_idle(&mut bake, &mut mock);
    assert_eq!(
        mock.drain().last(),
        Some(&Event::Abandon {
            capture: None,
            prefilter: Some(0)
        })
    );
}

#[test]
fn placing_again_abandons_the_bake_in_flight_and_requeues() {
    let (mut bake, mut mock) = placed(2);
    for _ in 0..3 {
        step(&mut bake, &mut mock);
    }
    mock.drain();
    bake.place(&mut mock, placements(1), false).unwrap();
    assert_eq!(
        mock.drain(),
        [Event::Abandon {
            capture: Some(0),
            prefilter: None
        }]
    );
    run_to_idle(&mut bake, &mut mock);
    assert_eq!(mock.drain(), one_probe_events(0));
    assert_eq!(mock.scene.probes.count(), 1);
}

// A rebake requested mid-capture stops it before it draws another face.
#[test]
fn a_rebake_abandons_the_capture_before_its_next_face() {
    let (mut bake, mut mock) = placed(1);
    for _ in 0..3 {
        step(&mut bake, &mut mock);
    }
    mock.drain();
    mock.scene.probes.rebake();
    step(&mut bake, &mut mock);
    assert_eq!(
        mock.drain().first(),
        Some(&Event::Abandon {
            capture: Some(0),
            prefilter: None
        })
    );
    run_to_idle(&mut bake, &mut mock);
    assert_eq!(mock.scene.probes.count(), 1);
}

// Every probe of a pass installs before the next pass captures anything. A later
// pass reads the cubes, so each of its captures also waits for the probe before
// it, and no cube changes between two faces of one capture.
#[test]
fn a_soft_light_probe_has_every_probe_captured_again_after_the_whole_pass() {
    let mut bake = Bake::default();
    let mut mock = Mock::new();
    let mut list = placements(2);
    list[1].soft_light = true;
    bake.place(&mut mock, list, false).unwrap();
    run_to_idle(&mut bake, &mut mock);
    let events = mock.drain();
    let first_pass: Vec<Event> = events
        .iter()
        .copied()
        .filter(|e| matches!(e, Event::Start(_) | Event::Finish(_)))
        .take(4)
        .collect();
    assert_eq!(
        first_pass,
        [
            Event::Start(0),
            Event::Start(1),
            Event::Finish(0),
            Event::Finish(1),
        ]
    );
    let mut later_pass = one_probe_events(0);
    later_pass.extend(one_probe_events(1));
    let later = later_pass.repeat(BOUNCE_CAPTURES as usize - 1);
    assert!(events.ends_with(&later), "{events:?}");
    assert_eq!(mock.scene.probes.count(), 2);
}

#[test]
fn a_cube_array_that_cannot_grow_keeps_the_sky() {
    let mut bake = Bake::default();
    let mut mock = Mock::new();
    mock.reserve_fails = true;
    assert!(bake.place(&mut mock, placements(3), false).is_err());
    assert!(!mock.scene.probes.pending());
    assert_eq!(mock.scene.probes.header().count, 0);
}

#[test]
fn a_prop_probe_reserves_its_cube_after_the_placements() {
    let mut bake = Bake::default();
    let mut mock = Mock::new();
    bake.place(&mut mock, placements(2), true).unwrap();
    assert_eq!(mock.reserved, 3);
    assert_eq!(mock.scene.probes.prop_cube(), Some(2));
    mock.reserve_fails = true;
    assert!(bake.place(&mut mock, placements(2), true).is_err());
    assert_eq!(mock.scene.probes.prop_cube(), None, "no room keeps the sky");
}

#[test]
fn the_capture_ring_slot_is_never_one_the_frame_cycles_through() {
    for frames_in_flight in 1..=4 {
        let slot = capture_ring_slot(frames_in_flight);
        assert!((0..64).all(|frame| frame % frames_in_flight != slot));
        assert!(slot < frames_in_flight + 1, "a ring of frames + 1 holds it");
    }
}

#[test]
fn bake_queue_hands_out_indices_in_order() {
    let mut q = ProbeBakeQueue::new(3);
    assert!(q.pending());
    assert_eq!(q.take_next(), Some(0));
    assert_eq!(q.take_next(), Some(1));
    assert!(q.pending());
    assert_eq!(q.take_next(), Some(2));
    assert!(!q.pending());
    assert_eq!(q.take_next(), None);
}

#[test]
fn bake_queue_empty_is_never_pending() {
    let mut q = ProbeBakeQueue::new(0);
    assert!(!q.pending());
    assert_eq!(q.take_next(), None);
}

#[test]
fn bake_queue_abort_skips_the_remainder() {
    let mut q = ProbeBakeQueue::new(4);
    assert_eq!(q.take_next(), Some(0));
    q.abort();
    assert!(!q.pending());
    assert_eq!(q.take_next(), None);
}

#[test]
fn bake_action_idle_starts_only_when_pending_and_eligible() {
    // Idle with work waiting and the world able to bake -> begin.
    assert_eq!(
        next_bake_action(
            BakePhase::Idle,
            BakeSignals {
                queue_pending: true,
                eligible: true,
                ..Default::default()
            }
        ),
        BakeAction::StartNext
    );
    // Idle but nothing queued -> stay put.
    assert_eq!(
        next_bake_action(
            BakePhase::Idle,
            BakeSignals {
                eligible: true,
                ..Default::default()
            }
        ),
        BakeAction::Idle
    );
    // Idle with work queued but the world not eligible this frame (e.g. the
    // cull is still empty while geometry streams in) -> wait, do not start.
    assert_eq!(
        next_bake_action(
            BakePhase::Idle,
            BakeSignals {
                queue_pending: true,
                ..Default::default()
            }
        ),
        BakeAction::Idle
    );
}

#[test]
fn bake_action_rendering_submits_faces_before_waiting_for_completion() {
    // While faces remain, submit the next one (one per frame) -- even if
    // `faces_done` somehow read true, more_faces takes precedence so the
    // capture finishes.
    assert_eq!(
        next_bake_action(
            BakePhase::Rendering,
            BakeSignals {
                faces_done: true,
                more_faces: true,
                ..Default::default()
            }
        ),
        BakeAction::RenderFace
    );
    // All six submitted, GPU not done yet -> wait.
    assert_eq!(
        next_bake_action(BakePhase::Rendering, BakeSignals::default()),
        BakeAction::Idle
    );
    // All six submitted and the GPU completion flag set -> convolve them.
    assert_eq!(
        next_bake_action(
            BakePhase::Rendering,
            BakeSignals {
                faces_done: true,
                ..Default::default()
            }
        ),
        BakeAction::StartPrefilter
    );
}

#[test]
fn bake_action_prefiltering_installs_only_once_every_mip_is_dispatched() {
    // A mip still owed -> convolve it, never install early: installing here
    // would publish a cube whose rough mips are still uninitialized.
    assert_eq!(
        next_bake_action(
            BakePhase::Prefiltering,
            BakeSignals {
                more_mips: true,
                mips_done: true,
                ..Default::default()
            }
        ),
        BakeAction::PrefilterMip
    );
    // Every mip dispatched but the GPU has not retired them -> wait. A backend
    // that frees each dispatch's recording resources at install would free them
    // out from under the GPU otherwise.
    assert_eq!(
        next_bake_action(BakePhase::Prefiltering, BakeSignals::default()),
        BakeAction::Idle
    );
    // Dispatched and retired -> publish the cube.
    assert_eq!(
        next_bake_action(
            BakePhase::Prefiltering,
            BakeSignals {
                mips_done: true,
                ..Default::default()
            }
        ),
        BakeAction::Install
    );
}

#[test]
fn bake_action_never_starts_a_second_bake_while_one_is_in_flight() {
    // With a probe rendering or prefiltering, a pending queue must not trigger
    // a second StartNext regardless of eligibility -- one bake in flight at a
    // time per slot.
    for phase in [BakePhase::Rendering, BakePhase::Prefiltering] {
        for more_faces in [false, true] {
            for more_mips in [false, true] {
                assert_ne!(
                    next_bake_action(
                        phase,
                        BakeSignals {
                            queue_pending: true,
                            eligible: true,
                            more_faces,
                            more_mips,
                            ..Default::default()
                        }
                    ),
                    BakeAction::StartNext
                );
            }
        }
    }
}

// Requested placements wait in the book until the bake's next step places them.
#[test]
fn a_request_is_placed_on_the_next_step() {
    let mut bake = Bake::default();
    let mut mock = Mock::new();
    mock.scene.probes.request(placements(2), true);
    assert!(!mock.scene.probes.pending());
    assert_eq!(mock.reserved, 0);
    let report = bake.advance(&mut mock, &());
    assert!(report.dropped.is_none());
    assert_eq!(mock.reserved, 3);
    assert!(mock.scene.probes.take_request().is_none());
    run_to_idle(&mut bake, &mut mock);
    assert_eq!(mock.scene.probes.count(), 2);
}

// A request the cube array cannot hold is dropped, and the step says why.
#[test]
fn a_request_the_cube_array_cannot_hold_is_dropped() {
    let mut bake = Bake::default();
    let mut mock = Mock::new();
    mock.reserve_fails = true;
    mock.scene.probes.request(placements(3), false);
    let report = bake.advance_prefilter(&mut mock);
    assert!(report.dropped.is_some());
    assert!(!mock.scene.probes.pending());
    assert_eq!(mock.scene.probes.header().count, 0);
}

// The device reads its slots as empty while it is lent the bake, and gets the
// bake back after.
#[test]
fn a_lent_bake_returns_to_the_device() {
    let (bake, mut mock) = placed(2);
    mock.bake = bake;
    let report = mock.with_probe_bake(|bake, mock| {
        assert!(mock.bake.capture().is_none());
        bake.advance(mock, &())
    });
    assert!(report.failed.is_none(), "{:?}", report.failed);
    assert!(mock.bake.capture().is_some());
}

// A queued probe waits for a finished frame, whose far shadow and clouds its
// faces shade with, and starts on the step after one.
#[test]
fn a_queued_capture_waits_for_a_finished_frame() {
    let mut bake = Bake::default();
    let mut mock = Mock::unfinished();
    bake.place(&mut mock, placements(1), false).unwrap();
    step(&mut bake, &mut mock);
    assert!(bake.capture().is_none());
    assert!(!mock.drain().contains(&Event::Start(0)));
    crate::test_support::finish_a_frame(&mut mock.scene);
    step(&mut bake, &mut mock);
    assert!(bake.capture().is_some());
    assert!(mock.drain().contains(&Event::Start(0)));
}
