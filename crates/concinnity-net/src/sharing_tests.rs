// Sharing what is in the world.

use std::time::Duration;

use concinnity_core::math::{quat_from_axis_angle, quat_mul};

use crate::client::{ClientOutput, EndReason};
use crate::host::{ConnectionId, HostEvent, HostOutput, LeaveReason};
use crate::message::{Change, ClientMessage, HostMessage, SessionMessage, UpdateMessage, decode};
use crate::received::Received;
use crate::rotation::Rotation;
use crate::test_net::{Net, SOON};
use crate::thing::{InvalidThing, MAX_THING_BYTES, MAX_THINGS, Motion, Thing, ThingId};
use crate::timing::UPDATE_INTERVAL;
use crate::view::WorldChange;
use crate::world::World;

const LEVEL: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

fn id(number: u16) -> ThingId {
    ThingId::new(number).unwrap()
}

fn still(x: f32, bytes: &[u8]) -> Thing<'_> {
    Thing {
        position: [x, 0.0, 0.0],
        velocity: [0.0; 3],
        rotation: LEVEL,
        bytes,
    }
}

// A thing rolling along x at 4 m/s.
fn rolling(x: f32) -> Thing<'static> {
    Thing {
        velocity: [4.0, 0.0, 0.0],
        ..still(x, b"ball")
    }
}

fn changes(net: &mut Net, index: usize) -> Vec<WorldChange> {
    let client = &mut net.peers[index].client;
    std::iter::from_fn(|| client.next_change()).collect()
}

fn things(net: &Net, index: usize) -> Vec<(u16, f32, Vec<u8>)> {
    let things = net.peers[index].client.things();
    let brief = things.map(|(id, thing)| (id.get(), thing.position[0], thing.bytes.to_vec()));
    brief.collect()
}

// Turned this many degrees about x.
fn tilted(degrees: f32) -> [f32; 4] {
    quat_from_axis_angle([1.0, 0.0, 0.0], degrees.to_radians())
}

// Rolls thing 0 for `time`, and returns where it was shown each frame.
fn roll(net: &mut Net, time: Duration) -> Vec<f32> {
    let frame = Duration::from_millis(10);
    let mut shown = Vec::new();
    let end = net.now + time;
    while net.now < end {
        let x = 4.0 * net.now.as_secs_f32();
        net.host.set_thing(id(0), rolling(x)).unwrap();
        net.run(frame);
        shown.extend(net.peers[0].client.thing(id(0)).map(|t| t.position[0]));
    }
    shown
}

#[test]
fn joining_late_brings_only_what_differs_from_the_start() {
    let mut start = World::new();
    for number in 0..4 {
        start.set(id(number), still(1.0, b"start")).unwrap();
    }
    let mut net = Net::starting_with(start, 8);
    net.host.set_thing(id(0), still(1.0, b"start")).unwrap();
    net.host.set_thing(id(1), still(2.0, b"start")).unwrap();
    assert!(net.host.remove_thing(id(2)));
    assert!(!net.host.remove_thing(id(2)));
    net.host.set_thing(id(9), still(3.0, b"new")).unwrap();

    let late = net.join();
    net.run(SOON);
    let expected = [(1, 2.0, b"start".to_vec()), (9, 3.0, b"new".to_vec())];
    assert_eq!(things(&net, late), expected);
    let news = [
        WorldChange::Set(id(1)),
        WorldChange::Removed(id(2)),
        WorldChange::Set(id(9)),
    ];
    assert_eq!(changes(&mut net, late), news);

    // Moving is not news, while new bytes are.
    net.host.set_thing(id(1), still(5.0, b"start")).unwrap();
    net.host.set_thing(id(9), still(3.0, b"newer")).unwrap();
    net.run(SOON);
    assert_eq!(changes(&mut net, late), [WorldChange::Set(id(9))]);
    let expected = [(1, 5.0, b"start".to_vec()), (9, 3.0, b"newer".to_vec())];
    assert_eq!(things(&net, late), expected);
}

#[test]
fn a_lossy_reordering_connection_ends_up_with_the_right_world() {
    let mut net = Net::new(8);
    let index = net.join();
    net.run(SOON);
    net.peers[index].to_client.keeps_one_in = 3;
    net.peers[index].to_client.reorders = true;
    net.peers[index].to_host.keeps_one_in = 2;
    for step in 0..60_u16 {
        // Numbers are given up and used again all the while.
        for number in 0..20 {
            if (step + number) % 7 == 0 {
                net.host.remove_thing(id(number));
            } else {
                let bytes = [u8::try_from(step / 10).unwrap()];
                let x = f32::from(step * number);
                // Each stops turning long before it stops moving.
                let thing = Thing {
                    rotation: tilted(f32::from(step.min(40) * number)),
                    ..still(x, &bytes)
                };
                net.host.set_thing(id(number), thing).unwrap();
            }
        }
        net.run(UPDATE_INTERVAL);
    }
    net.run(SOON * 6);
    // The last step was 59.
    let expected = (0..20).filter(|number| (59 + number) % 7 != 0);
    let expected: Vec<_> = expected
        .map(|number| (number, f32::from(59 * number), vec![5]))
        .collect();
    assert_eq!(things(&net, index), expected);
    for (id, thing) in net.peers[index].client.things() {
        let expected = Rotation::new(tilted(f32::from(40 * id.get()))).unwrap();
        assert_eq!(thing.rotation, expected.quat(), "{id:?}");
    }
    assert!(net.peers[index].is_open);
}

#[test]
fn everything_known_costs_nothing_more() {
    let mut net = Net::new(8);
    let index = net.join();
    net.host.set_thing(id(0), still(1.0, b"")).unwrap();
    net.run(SOON);
    // The player knows the thing by now, and setting it again changes nothing.
    net.host.set_thing(id(0), still(1.0, b"")).unwrap();
    let mut sent = 0;
    for step in 0..100 {
        net.now += UPDATE_INTERVAL;
        // Nor does jitter, on the very edge of rounding the other way.
        let off = if step % 2 == 0 { 0.4 } else { 0.6 } / 1024.0;
        let jitter = Thing {
            velocity: [off, 0.0, 0.0],
            rotation: tilted(off * 20.0).map(|x| if step % 2 == 0 { x } else { -x }),
            ..still(1.0 + off, b"")
        };
        net.host.set_thing(id(0), jitter).unwrap();
        net.host.tick(net.now);
        while let Some(output) = net.host.next_output() {
            if let HostOutput::Send { message, .. } = output {
                let message = decode::<HostMessage<'_>>(message);
                sent += usize::from(matches!(message, Some(HostMessage::Update { .. })));
            }
        }
    }
    assert_eq!(sent, 0);
    assert!(net.peers[index].is_open);
}

#[test]
fn a_reused_number_is_a_new_thing() {
    let mut net = Net::new(8);
    let index = net.join();
    net.host.set_thing(id(0), still(0.0, b"same")).unwrap();
    net.run(SOON);
    assert_eq!(changes(&mut net, index), [WorldChange::Set(id(0))]);
    // Between two updates, so the client never hears of the gap.
    net.host.remove_thing(id(0));
    net.host.set_thing(id(0), still(100.0, b"same")).unwrap();
    for _ in 0..50 {
        net.run(Duration::from_millis(10));
        let x = net.peers[index].client.thing(id(0)).unwrap().position[0];
        assert!([0.0, 100.0].contains(&x), "slid between two things at {x}");
    }
    let news = [WorldChange::Removed(id(0)), WorldChange::Set(id(0))];
    assert_eq!(changes(&mut net, index), news);
}

#[test]
fn a_returning_player_is_told_what_went_while_they_were_away() {
    let mut net = Net::new(8);
    let first = net.join();
    net.host.set_thing(id(0), still(1.0, b"")).unwrap();
    net.host.set_thing(id(1), still(1.0, b"")).unwrap();
    net.run(SOON);
    net.cut(first);
    net.host.remove_thing(id(0));
    let token = net.peers[first].client.return_token();
    let back = net.return_with(token);
    net.run(SOON);
    let news = [WorldChange::Removed(id(0)), WorldChange::Set(id(1))];
    assert_eq!(changes(&mut net, back), news);
    assert_eq!(things(&net, back), [(1, 1.0, vec![])]);
}

#[test]
fn movement_is_smooth_when_updates_go_missing() {
    let mut net = Net::new(8);
    net.join();
    for (keeps_one_in, reorders) in [(1, true), (2, false)] {
        roll(&mut net, SOON);
        net.peers[0].to_client.keeps_one_in = keeps_one_in;
        net.peers[0].to_client.reorders = reorders;
        let shown = roll(&mut net, SOON);
        net.peers[0].to_client.keeps_one_in = 1;
        net.peers[0].to_client.reorders = false;
        assert_eq!(shown.len(), 50);
        // 4 cm a frame at the host's pace, give or take playback's tenth.
        for pair in shown.windows(2) {
            let step = pair[1] - pair[0];
            assert!((0.03..0.05).contains(&step), "moved {step} m in a frame");
        }
    }

    // Setting off after a rest is not drawn out over the rest.
    let x = 4.0 * net.now.as_secs_f32();
    net.host.set_thing(id(0), still(x, b"ball")).unwrap();
    net.run(SOON * 10);
    net.host.set_thing(id(0), still(x + 1.0, b"ball")).unwrap();
    net.run(Duration::from_millis(80));
    assert_eq!(net.peers[0].client.thing(id(0)).unwrap().position[0], x);
    net.run(SOON);
    let shown = net.peers[0].client.thing(id(0)).unwrap().position[0];
    assert!((shown - x - 1.0).abs() < 0.001);
}

#[test]
fn a_fast_roll_turns_evenly_and_the_right_way() {
    let mut net = Net::new(8);
    net.join();
    // 4 turns a second is 72 degrees an update, or 144 when one goes missing.
    net.peers[0].to_client.keeps_one_in = 2;
    let frame = Duration::from_millis(10);
    let mut shown: Vec<[f32; 4]> = Vec::new();
    for step in 0..100_u16 {
        let rolling = Thing {
            rotation: tilted(f32::from(step) * 14.4),
            ..rolling(0.0)
        };
        net.host.set_thing(id(0), rolling).unwrap();
        net.run(frame);
        shown.extend(net.peers[0].client.thing(id(0)).map(|t| t.rotation));
    }
    for pair in shown.windows(2).skip(20) {
        let [x, y, z, w] = pair[0];
        let step = quat_mul(pair[1], [-x, -y, -z, w]);
        let degrees = 2.0 * (step[0] / step[3]).atan().to_degrees();
        assert!((12.0..17.0).contains(&degrees), "turned {degrees}");
    }
}

#[test]
fn a_thing_that_pushes_but_does_not_move_stays_put() {
    let mut net = Net::new(8);
    let index = net.join();
    net.run(SOON);
    // With no word back, the host sends the same thing again and again.
    net.peers[index].to_host.keeps_one_in = 0;
    net.host.set_thing(id(0), rolling(1.0)).unwrap();
    net.run(SOON);
    for _ in 0..100 {
        net.run(Duration::from_millis(10));
        let thing = net.peers[index].client.thing(id(0));
        assert_eq!(thing, Some(rolling(1.0)));
    }
}

#[test]
fn a_world_too_big_for_one_update_still_all_gets_its_turn() {
    let mut net = Net::new(8);
    let index = net.join();
    net.run(SOON);
    let bytes = [7; MAX_THING_BYTES];
    let count = 60;
    // Every thing changes all the time, and an update holds about 12 of them.
    for step in 0..40_u8 {
        for number in 0..count {
            let mut bytes = bytes;
            bytes[0] = step;
            let x = f32::from(step);
            net.host.set_thing(id(number), still(x, &bytes)).unwrap();
        }
        net.host
            .set_thing(id(count), still(f32::from(step), b""))
            .unwrap();
        net.run(UPDATE_INTERVAL);
    }
    for number in 0..=count {
        let thing = net.peers[index].client.thing(id(number));
        let x = thing.map(|thing| thing.position[0]);
        assert!(x.is_some_and(|x| x > 25.0), "{number} was left at {x:?}");
    }
}

#[test]
fn a_player_who_never_acknowledges_is_sent_a_bounded_amount() {
    let mut net = Net::new(8);
    let index = net.join();
    net.run(SOON);
    net.peers[index].to_host.keeps_one_in = 0;
    for number in 0..MAX_THINGS {
        let thing = still(1.0, &[1; MAX_THING_BYTES]);
        net.host
            .set_thing(id(u16::try_from(number).unwrap()), thing)
            .unwrap();
    }
    // The outputs of 20 updates, drained only once.
    for _ in 0..20 {
        net.now += UPDATE_INTERVAL;
        net.host.tick(net.now);
    }
    let size = |output: HostOutput<'_>| match output {
        HostOutput::Send { message, .. } => message.len(),
        _ => 0,
    };
    let sent: usize = std::iter::from_fn(|| net.host.next_output().map(size)).sum();
    assert!((3000..4200).contains(&sent), "sent {sent} bytes");
}

#[test]
fn an_acknowledgement_of_the_future_ends_only_that_connection() {
    let mut net = Net::new(8);
    let bad = net.join();
    let good = net.join();
    net.host.set_thing(id(0), still(1.0, b"")).unwrap();
    net.run(SOON);
    net.take_events();
    let ack = |number| SessionMessage::encode(&ClientMessage::Ack(Received::only(number)));
    let connection = ConnectionId(bad as u64);
    // One that says nothing new does nothing.
    net.host.receive(connection, ack(0).as_bytes(), net.now);
    assert!(net.host.next_output().is_none());
    net.host
        .receive(connection, ack(u64::MAX).as_bytes(), net.now);
    net.host.set_thing(id(0), still(2.0, b"")).unwrap();
    net.run(SOON);
    let player = net.peers[bad].client.player();
    assert_eq!(player, None);
    assert!(matches!(
        net.take_events()[..],
        [HostEvent::Left(_, LeaveReason::BadMessage)]
    ));
    assert_eq!(things(&net, good), [(0, 2.0, vec![])]);
}

#[test]
fn a_host_that_sends_a_bad_update_is_left() {
    let motion = Motion::new([1.0; 3], [0.0; 3]).unwrap();
    let set = |bytes| Change::Set {
        life: 0,
        motion,
        rotation: Rotation::default(),
        bytes,
    };
    let pack = |number: u16, change| UpdateMessage::encode(&(number, change)).as_bytes().to_vec();
    let too_many = [0; MAX_THING_BYTES + 1];
    // A thing whose x is the given number of steps.
    let far = |steps: i32| {
        let motion = ([steps, 0, 0], [0, 0, 0]);
        let change = UpdateMessage::encode(&(0_u16, 0_u8, motion));
        change.as_bytes().to_vec()
    };
    let bad = [
        ("a number too high", pack(4096, set(b""))),
        ("a move of nothing", pack(0, Change::Moved(motion))),
        ("too many bytes", pack(0, set(&too_many))),
        ("too far away", [pack(0, set(b"")), far(i32::MIN)].concat()),
        ("cut short", pack(0, set(b"123"))[..12].to_vec()),
    ];
    for (what, changes) in bad {
        let mut net = Net::new(8);
        let index = net.join();
        net.run(SOON);
        let update = UpdateMessage::encode(&HostMessage::Update {
            number: 1,
            time: u64::MAX,
            changes: &changes,
        });
        let client = &mut net.peers[index].client;
        client.receive(update.as_bytes(), net.now);
        net.run(SOON);
        assert_eq!(net.end_of(index), Some(&EndReason::BadMessage), "{what}");
    }
}

#[test]
fn a_thing_that_cannot_be_shared_leaves_the_world_as_it_was() {
    let mut world = World::new();
    world.set(id(0), still(1.0, b"")).unwrap();
    let bytes = [0; MAX_THING_BYTES + 1];
    let result = world.set(id(0), still(1.0, &bytes));
    assert_eq!(result, Err(InvalidThing::TooManyBytes));
    let slot = world.slot(id(0)).unwrap();
    assert_eq!((slot.changed, slot.remade), (1, 1));
}

#[test]
fn updates_and_their_acknowledgements_show_each_side_is_there() {
    let mut net = Net::new(8);
    let index = net.join();
    net.run(SOON);
    net.take_events();
    let connection = net.peers[index].connection;
    let client = &mut net.peers[index].client;
    let (mut update, mut ack) = (Vec::new(), Vec::new());
    let mut is_dropped = false;
    // Keep-alives never arrive. In the second half the last update and
    // acknowledgement come again and again, which shows nothing.
    let half = 250;
    for step in 0..half * 2_u16 {
        if step == half {
            assert!(client.player().is_some() && !is_dropped);
        }
        net.now += UPDATE_INTERVAL;
        let is_live = step < half;
        if is_live {
            net.host.set_thing(id(0), rolling(f32::from(step))).unwrap();
        }
        net.host.tick(net.now);
        while let Some(output) = net.host.next_output() {
            match output {
                HostOutput::Send { message, .. } if is_live && message.len() > 1 => {
                    update = message.to_vec();
                }
                HostOutput::Event(HostEvent::Dropped(_)) => is_dropped = true,
                _ => {}
            }
        }
        client.receive(&update, net.now);
        client.tick(net.now);
        while let Some(output) = client.next_output() {
            if let ClientOutput::Send { message, .. } = output
                && is_live
                && message.len() > 1
            {
                ack = message.to_vec();
            }
        }
        net.host.receive(connection, &ack, net.now);
    }
    assert!(client.player().is_none(), "old updates kept the host alive");
    assert!(is_dropped, "old acknowledgements kept the player alive");
}
