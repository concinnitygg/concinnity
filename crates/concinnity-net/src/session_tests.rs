// Joining, leaving and returning.

use std::time::Duration;

use crate::client::{Client, ClientEvent, ClientOutput, EndReason};
use crate::host::{ConnectionId, HostEvent, HostOutput, LeaveReason, MachineId};
use crate::message::{ClientMessage, HostMessage, PlayerId, Refusal, SessionMessage};
use crate::test_net::{Net, SOON, version};
use crate::timing::{JOIN_TIMEOUT, RETURN_WINDOW, SILENCE_TIMEOUT};
use crate::token::ReturnToken;

const FIRST: PlayerId = PlayerId(1);
const SECOND: PlayerId = PlayerId(2);

#[test]
fn a_player_joins_stays_and_leaves() {
    let mut net = Net::new(8);
    let index = net.join();
    net.run(SOON);
    assert_eq!(net.take_events(), [HostEvent::Joined(FIRST)]);
    assert_eq!(net.peers[index].events, [ClientEvent::Joined(FIRST)]);
    assert!(net.host.players().eq([PlayerId::HOST, FIRST]));

    // Two of every three keep-alives going missing is not a lost connection.
    net.peers[index].to_host.keeps_one_in = 3;
    net.peers[index].to_client.keeps_one_in = 3;
    net.run(SILENCE_TIMEOUT * 3);
    assert_eq!(net.take_events(), []);
    assert_eq!(net.peers[index].client.player(), Some(FIRST));

    net.peers[index].client.leave();
    net.run(SOON);
    let left = HostEvent::Left(FIRST, LeaveReason::Left);
    assert_eq!(net.take_events(), [left]);
    assert!(net.host.players().eq([PlayerId::HOST]));
}

#[test]
fn a_different_engine_or_app_is_turned_away_with_the_reason() {
    let mut net = Net::new(8);
    let engine = net.join_as(&version("2.0", 1), None);
    let app = net.join_as(&version("1.0", 2), None);
    net.run(SOON);
    let host = version("1.0", 1).engine;
    let expected = EndReason::Refused(Refusal::DifferentEngine { host });
    assert_eq!(net.end_of(engine), Some(&expected));
    let expected = EndReason::Refused(Refusal::DifferentApp);
    assert_eq!(net.end_of(app), Some(&expected));
    assert_eq!(net.take_events(), []);
}

#[test]
fn a_full_world_counts_the_host_and_places_being_held() {
    let mut net = Net::new(3);
    let first = net.join();
    net.join();
    net.run(SOON);
    net.cut(first);
    let late = net.join();
    net.run(SOON);
    let full = EndReason::Refused(Refusal::Full);
    assert_eq!(net.end_of(late), Some(&full));

    net.run(RETURN_WINDOW);
    let index = net.join();
    net.run(SOON);
    // A number is never handed out twice.
    assert_eq!(net.peers[index].client.player(), Some(PlayerId(3)));
}

#[test]
fn a_dropped_player_can_return_until_the_window_closes() {
    let mut net = Net::new(8);
    let first = net.join();
    net.run(SOON);
    net.take_events();
    net.cut(first);
    net.run(RETURN_WINDOW / 2);
    assert_eq!(net.end_of(first), Some(&EndReason::ConnectionLost));
    let token = net.peers[first].client.return_token();
    let back = net.return_with(token);
    net.run(SOON);
    assert_eq!(net.peers[back].client.player(), Some(FIRST));
    let expected = [HostEvent::Dropped(FIRST), HostEvent::Returned(FIRST)];
    assert_eq!(net.take_events(), expected);

    net.cut(back);
    net.run(RETURN_WINDOW + SOON);
    let left = HostEvent::Left(FIRST, LeaveReason::DidNotReturn);
    assert_eq!(net.take_events(), [HostEvent::Dropped(FIRST), left]);
    let late = net.return_with(token);
    net.run(SOON);
    let gone = EndReason::Refused(Refusal::PlaceGone);
    assert_eq!(net.end_of(late), Some(&gone));
    assert!(net.peers[late].client.return_token().is_none());
}

#[test]
fn returning_replaces_a_connection_the_host_still_thinks_is_alive() {
    let mut net = Net::new(8);
    let first = net.join();
    net.run(SOON);
    net.take_events();
    let token = net.peers[first].client.return_token();
    let back = net.return_with(token);
    net.run(SOON);
    assert_eq!(net.take_events(), [HostEvent::Returned(FIRST)]);
    assert!(!net.peers[first].is_open);
    assert_eq!(net.peers[back].client.player(), Some(FIRST));

    // The old connection ending does not touch the player on the new one.
    net.host.disconnect(ConnectionId(first as u64), net.now);
    net.run(SOON);
    assert_eq!(net.take_events(), []);
}

#[test]
fn silence_counts_as_a_lost_connection_on_both_sides() {
    let mut net = Net::new(8);
    let index = net.join();
    net.run(SOON);
    net.take_events();
    // The client hears nothing and gives up, while the host still hears it.
    net.peers[index].to_client.keeps_one_in = 0;
    net.run(SILENCE_TIMEOUT + SOON);
    assert_eq!(net.end_of(index), Some(&EndReason::ConnectionLost));
    assert_eq!(net.take_events(), []);
    // The client has gone quiet, and in time the host notices.
    net.run(SILENCE_TIMEOUT);
    assert_eq!(net.take_events(), [HostEvent::Dropped(FIRST)]);
}

#[test]
fn the_host_can_remove_a_player_but_not_itself() {
    let mut net = Net::new(8);
    let first = net.join();
    net.run(SOON);
    let second = net.join();
    net.run(SOON);
    net.take_events();
    let token = net.peers[first].client.return_token();

    assert!(!net.host.remove(PlayerId::HOST));
    assert!(net.host.remove(FIRST));
    assert!(!net.host.remove(FIRST));
    net.run(SOON);
    let left = HostEvent::Left(FIRST, LeaveReason::Removed);
    assert_eq!(net.take_events(), [left]);
    assert_eq!(net.end_of(first), Some(&EndReason::Removed));
    assert_eq!(net.peers[second].client.player(), Some(SECOND));

    let back = net.return_with(token);
    net.run(SOON);
    let gone = EndReason::Refused(Refusal::PlaceGone);
    assert_eq!(net.end_of(back), Some(&gone));

    // Joining as someone new from the same machine does not work either.
    let again = net.join_on(MachineId(first as u64), &version("1.0", 1), None);
    net.run(SOON);
    let removed = EndReason::Refused(Refusal::Removed);
    assert_eq!(net.end_of(again), Some(&removed));
}

#[test]
fn closing_the_world_ends_it_for_everyone() {
    let mut net = Net::new(8);
    let joined = net.join();
    net.run(SOON);
    let joining = net.join();
    net.host.close();
    net.run(SOON);
    assert_eq!(net.end_of(joined), Some(&EndReason::HostClosed));
    assert_eq!(net.end_of(joining), Some(&EndReason::HostClosed));
    assert!(!net.host.connect(ConnectionId(99), MachineId(99), net.now));
}

#[test]
fn a_bad_message_ends_only_the_connection_it_came_from() {
    let mut net = Net::new(8);
    let bad = net.join();
    net.run(SOON);
    let good = net.join();
    net.run(SOON);
    net.take_events();

    // Asking to join twice is out of place, though well formed.
    let hello = SessionMessage::encode(&ClientMessage::Hello {
        engine: version("1.0", 1).engine,
        request: &[],
    });
    net.host
        .receive(ConnectionId(bad as u64), hello.as_bytes(), net.now);
    let left = HostEvent::Left(FIRST, LeaveReason::BadMessage);
    net.run(SOON);
    assert_eq!(net.take_events(), [left]);
    assert_eq!(net.peers[good].client.player(), Some(SECOND));

    // A stranger with an unreadable request is told so.
    let stranger = ConnectionId(99);
    assert!(net.host.connect(stranger, MachineId(99), net.now));
    net.host.receive(stranger, hello.as_bytes(), net.now);
    let refused = SessionMessage::encode(&HostMessage::Refused(Refusal::Unreadable));
    assert!(matches!(
        net.host.next_output(),
        Some(HostOutput::Send { message, .. }) if message == refused.as_bytes()
    ));
    assert!(matches!(net.host.next_output(), Some(HostOutput::Close(c)) if c == stranger));
    // It has been forgotten, so what it still sends does nothing.
    net.host.receive(stranger, hello.as_bytes(), net.now);
    assert!(net.host.next_output().is_none());
}

#[test]
fn silent_connections_make_room_for_newer_ones_and_time_out() {
    let mut net = Net::new(8);
    let machine = |id: u64| MachineId(id / 4);
    for id in 0..1000 {
        assert!(net.host.connect(ConnectionId(id), machine(id), net.now));
    }
    let is_close = |output: HostOutput<'_>| matches!(output, HostOutput::Close(_));
    let closed = std::iter::from_fn(|| net.host.next_output().map(is_close));
    assert_eq!(closed.filter(|&is_close| is_close).count(), 1000 - 32);
    // Saying nothing useful does not buy more time.
    let keep_alive = SessionMessage::encode(&ClientMessage::KeepAlive);
    let later = JOIN_TIMEOUT;
    net.host
        .receive(ConnectionId(999), keep_alive.as_bytes(), later);
    net.host.tick(later);
    let closed = std::iter::from_fn(|| net.host.next_output().map(is_close));
    assert_eq!(closed.filter(|&is_close| is_close).count(), 32);
}

#[test]
fn a_machine_with_silent_connections_only_crowds_out_itself() {
    let mut net = Net::new(8);
    let joining = net.join();
    for id in 100..200 {
        let connection = ConnectionId(id);
        assert!(net.host.connect(connection, MachineId(99), net.now));
        let closed = std::iter::from_fn(|| match net.host.next_output() {
            Some(HostOutput::Close(connection)) => Some(connection),
            _ => None,
        });
        let oldest = (id >= 102).then(|| ConnectionId(id - 2));
        assert!(closed.eq(oldest));
    }
    net.run(SOON);
    assert_eq!(net.peers[joining].client.player(), Some(FIRST));
}

#[test]
fn a_machine_cannot_fill_the_world_by_joining_and_dropping() {
    let mut net = Net::new(8);
    let ours = version("1.0", 1);
    let machine = MachineId(99);
    for _ in 0..7 {
        let index = net.join_on(machine, &ours, None);
        net.run(SOON);
        assert!(net.peers[index].client.player().is_some());
        net.cut(index);
    }
    assert_eq!(net.host.players().count(), 3, "the host and two places");

    // Places in use are not given up for a third player.
    for _ in 0..2 {
        net.join_on(machine, &ours, None);
        net.run(SOON);
    }
    let third = net.join_on(machine, &ours, None);
    net.run(SOON);
    let too_many = EndReason::Refused(Refusal::TooManyFromMachine);
    assert_eq!(net.end_of(third), Some(&too_many));
}

#[test]
fn a_machine_cannot_gather_places_by_returning_to_ones_from_another() {
    let mut net = Net::new(8);
    let ours = version("1.0", 1);
    let (first, second) = (MachineId(98), MachineId(99));
    let return_to_second = |net: &mut Net| {
        let index = net.join_on(first, &ours, None);
        net.run(SOON);
        let token = net.peers[index].client.return_token();
        net.cut(index);
        let back = net.join_on(second, &ours, token);
        net.run(SOON);
        back
    };
    // There is room for two.
    let kept = [return_to_second(&mut net), return_to_second(&mut net)];
    let third = return_to_second(&mut net);
    let too_many = EndReason::Refused(Refusal::TooManyFromMachine);
    assert_eq!(net.end_of(third), Some(&too_many));
    for index in kept {
        assert!(net.peers[index].client.player().is_some());
    }

    // A place that is only held there makes room, and the token still works.
    net.cut(kept[0]);
    let token = net.peers[third].client.return_token();
    let fourth = net.join_on(second, &ours, token);
    net.run(SOON);
    assert_eq!(net.peers[fourth].client.player(), Some(PlayerId(3)));
    net.run(RETURN_WINDOW);
    assert_eq!(net.host.players().count(), 3, "the host and two places");
}

#[test]
fn a_player_without_a_token_takes_over_the_place_they_left_in_a_full_world() {
    let mut net = Net::new(2);
    let first = net.join();
    net.run(SOON);
    net.cut(first);
    let stranger = net.join();
    net.run(SOON);
    let full = EndReason::Refused(Refusal::Full);
    assert_eq!(net.end_of(stranger), Some(&full));
    net.take_events();

    let back = net.join_on(MachineId(first as u64), &version("1.0", 1), None);
    net.run(SOON);
    assert_eq!(net.peers[back].client.player(), Some(SECOND));
    let left = HostEvent::Left(FIRST, LeaveReason::DidNotReturn);
    assert_eq!(net.take_events(), [left, HostEvent::Joined(SECOND)]);
}

#[test]
fn the_host_stops_taking_connections_while_its_outputs_pile_up() {
    let mut net = Net::new(8);
    let accepted = (0..5000)
        .map(ConnectionId)
        .take_while(|&connection| {
            let accepted = net.host.connect(connection, MachineId(0), net.now);
            net.host.receive(connection, &[], net.now);
            accepted
        })
        .count();
    assert_eq!(accepted, 1024);
}

#[test]
fn a_client_gives_up_on_a_host_that_never_answers_or_answers_badly() {
    let ended = |client: &mut Client| {
        let reason = |output: ClientOutput<'_>| match output {
            ClientOutput::Event(ClientEvent::Ended(reason)) => Some(reason),
            _ => None,
        };
        std::iter::from_fn(|| client.next_output().map(reason)).find_map(|reason| reason)
    };
    let ours = version("1.0", 1);
    let mut client = Client::new(&ours, None, Duration::ZERO);
    // Keep-alives can arrive before the welcome.
    let keep_alive = SessionMessage::encode(&HostMessage::KeepAlive);
    client.receive(keep_alive.as_bytes(), JOIN_TIMEOUT / 2);
    client.tick(JOIN_TIMEOUT);
    assert_eq!(ended(&mut client), Some(EndReason::NoAnswer));

    // The host's own number, sent as if it were this player's.
    let welcome = SessionMessage::encode(&HostMessage::Welcome {
        player: PlayerId::HOST,
        token: ReturnToken::random().unwrap(),
    });
    let removed = SessionMessage::encode(&HostMessage::Removed);
    for bad in [&[] as &[u8], &[200], welcome.as_bytes(), removed.as_bytes()] {
        let mut client = Client::new(&ours, None, Duration::ZERO);
        client.receive(bad, Duration::ZERO);
        assert_eq!(ended(&mut client), Some(EndReason::BadMessage), "{bad:?}");
        client.receive(keep_alive.as_bytes(), Duration::ZERO);
        assert!(client.next_output().is_none(), "an ended client is quiet");
    }
}
