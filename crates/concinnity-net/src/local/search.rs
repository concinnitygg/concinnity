use std::net::UdpSocket;
use std::time::{Duration, Instant};

use tokio::sync::watch;
use tokio::time::{MissedTickBehavior, interval};

use super::address::{FindingSocket, MachineNumbers, Networks};
use super::announcement::{Answer, AppId, MAX_ANSWER_BYTES, Question};
use super::world_list::{FoundWorld, WorldList};
use super::{LocalError, thread};

const ASK_INTERVAL: Duration = Duration::from_secs(1);

/// Finds the worlds of one app on the local network, for as long as it exists.
#[derive(Debug)]
pub struct WorldSearch {
    found: watch::Receiver<Vec<FoundWorld>>,
    worlds: Vec<FoundWorld>,
}

impl WorldSearch {
    /// Starts asking the local network which worlds of `app` there are.
    ///
    /// # Errors
    ///
    /// When this computer is on no local network, or the system refuses.
    pub fn start(app: AppId) -> Result<Self, LocalError> {
        if Networks::read()?.is_empty() {
            return Err(LocalError::NoNetwork);
        }
        let question = Question::new(app);
        let question = question.ok_or(LocalError::System(std::io::ErrorKind::Other))?;
        let socket = FindingSocket::asking()?;
        let (report, found) = watch::channel(Vec::new());
        thread::run(move || search(question, socket, report))?;
        Ok(Self {
            found,
            worlds: Vec::new(),
        })
    }

    /// The worlds that answered lately, in the order they were found.
    pub fn worlds(&mut self) -> &[FoundWorld] {
        if self.found.has_changed().unwrap_or(false) {
            self.worlds.clone_from(&self.found.borrow_and_update());
        }
        &self.worlds
    }
}

// Runs until the caller drops the search.
async fn search(question: Question, socket: UdpSocket, report: watch::Sender<Vec<FoundWorld>>) {
    let Ok(socket) = FindingSocket::new(socket) else {
        return;
    };
    let start = Instant::now();
    let machines = MachineNumbers::default();
    let mut networks = Networks::read().unwrap_or_default();
    let mut list = WorldList::default();
    let mut ask = interval(ASK_INTERVAL);
    ask.set_missed_tick_behavior(MissedTickBehavior::Delay);
    // One byte more than the longest answer, to notice a longer packet.
    let mut answer = [0; MAX_ANSWER_BYTES + 1];
    loop {
        let has_changed = tokio::select! {
            () = report.closed() => return,
            _ = ask.tick() => {
                // The computer can move to another network.
                networks = Networks::read().unwrap_or(networks);
                socket.ask_everyone(&networks, &question.encode()).await;
                list.drop_silent(start.elapsed())
            }
            received = socket.receive(&mut answer) => {
                let Some((len, from)) = received else {
                    continue;
                };
                let answer = answer.get(..len).and_then(Answer::decode);
                let answer = answer.filter(|a| a.nonce == question.nonce);
                let Some(answer) = answer.filter(|_| networks.contains(from)) else {
                    continue;
                };
                let world = FoundWorld {
                    name: answer.name,
                    address: from.with_port(answer.port),
                    key: answer.key,
                };
                list.add(world, machines.number(from), start.elapsed())
            }
        };
        if has_changed {
            report.send_replace(list.worlds());
        }
    }
}
