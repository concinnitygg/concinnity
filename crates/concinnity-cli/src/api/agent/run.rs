//! One prompt's run: what the page is shown of it, and the steps it goes
//! through from the prompt to its end.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::adapter::Activity;
use super::check::capped;
use super::claim::Claim;
use super::journal::Recorded;

// How many of the latest steps a run keeps for its card.
const STEPS: usize = 6;

// How many times the agent is sent the check's problems before the run fails.
const RETRIES: u32 = 2;

/// Where a run stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::api) enum State {
    /// The project is noted and the agent is starting.
    Starting,
    Working,
    /// The agent asked the user something and waits for the answer.
    Asking,
    /// The server checks what the agent wrote.
    Checking,
    Done,
    Failed,
    Stopped,
    /// Its changes were put back.
    Undone,
}

impl State {
    /// Whether the run has ended.
    pub(super) fn is_over(self) -> bool {
        matches!(
            self,
            Self::Done | Self::Failed | Self::Stopped | Self::Undone
        )
    }
}

/// A question the agent asked the user, with the answers it offers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::api) struct Question {
    pub(super) question: String,
    pub(super) choices: Vec<String>,
}

/// How a run changed a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::api) enum Change {
    Added,
    Changed,
    Removed,
}

/// A file a run changed, by its path in the project.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::api) struct FileChange {
    pub(super) path: String,
    pub(super) change: Change,
}

/// What a run has cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(in crate::api) struct Spend {
    pub(super) usd: f64,
    /// Whether it is an estimate at list price, as under a subscription.
    pub(super) estimate: bool,
}

/// A run as the page shows it. Each change raises `rev`, so an older copy
/// never replaces a newer one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(in crate::api) struct RunView {
    pub(super) id: String,
    pub(super) folder: String,
    pub(super) prompt: String,
    pub(super) state: State,
    pub(super) rev: u64,
    pub(super) started: u64,
    pub(super) ended: Option<u64>,
    /// The latest steps, oldest first.
    pub(super) steps: Vec<String>,
    /// The latest text the agent said.
    pub(super) said: Option<String>,
    pub(super) asked: Option<Question>,
    pub(super) spend: Spend,
    pub(super) summary: Option<String>,
    /// What the agent noted for later prompts.
    pub(super) decisions: Vec<String>,
    /// The files its agent changed, which an undo puts back.
    pub(super) files: Vec<FileChange>,
    /// The files something else changed while it ran, which no undo touches.
    #[serde(default)]
    pub(super) others: Vec<FileChange>,
    pub(super) error: Option<String>,
    /// Whether its changes can be put back.
    pub(super) undoable: bool,
    /// What its task holds.
    #[serde(default)]
    pub(super) claim: Claim,
    /// What the last check found that the run did not break, which is not its
    /// to fix: the first 50, then how many more. While any is left, the
    /// application is not cooked.
    #[serde(default)]
    pub(super) elsewhere: Vec<String>,
    /// How many problems that is in all.
    #[serde(default)]
    pub(super) elsewhere_count: usize,
}

/// What follows the end of one of the agent's turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TurnEnd {
    /// Another message is on its way to the agent; its turn follows.
    Pending,
    /// The user has a question to answer.
    AwaitAnswer,
    /// The work is in: check it.
    Check,
    /// The run is over.
    Over,
}

/// What follows the check.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum AfterCheck {
    /// Send the agent the problems found.
    Retry(String),
    Over,
}

/// A run, folded from what its agent does and what the user and server say.
pub(super) struct Run {
    view: RunView,
    // Messages sent whose turn has not ended.
    owed: u32,
    retries: u32,
    // The files its agent was let write, and those the server wrote for its
    // task, such as a new area's, as the project names them.
    wrote: BTreeSet<String>,
    // Whether the agent was told of problems that appeared outside its files.
    told_elsewhere: bool,
}

impl Run {
    pub(super) fn new(id: String, folder: String, prompt: String, now: u64) -> Self {
        Self {
            view: RunView {
                id,
                folder,
                prompt,
                state: State::Starting,
                rev: 1,
                started: now,
                ended: None,
                steps: Vec::new(),
                said: None,
                asked: None,
                spend: Spend::default(),
                summary: None,
                decisions: Vec::new(),
                files: Vec::new(),
                others: Vec::new(),
                error: None,
                undoable: false,
                claim: Claim::default(),
                elsewhere: Vec::new(),
                elsewhere_count: 0,
            },
            owed: 0,
            retries: 0,
            wrote: BTreeSet::new(),
            told_elsewhere: false,
        }
    }

    pub(super) fn view(&self) -> &RunView {
        &self.view
    }

    pub(super) fn state(&self) -> State {
        self.view.state
    }

    /// The prompt went to the agent.
    pub(super) fn sent_prompt(&mut self) {
        self.owed += 1;
        self.set(State::Working);
    }

    /// Fold in what the agent did, and say what follows when its turn ended.
    pub(super) fn fold(&mut self, activity: Activity) -> Option<TurnEnd> {
        match activity {
            Activity::Step(step) => {
                if self.view.steps.len() == STEPS {
                    self.view.steps.remove(0);
                }
                self.view.steps.push(step);
            }
            Activity::Said(text) => self.view.said = Some(text),
            Activity::Spend { usd, estimate } => {
                self.view.spend = Spend {
                    usd: usd.max(self.view.spend.usd),
                    estimate,
                };
            }
            Activity::TurnEnded { error } => return Some(self.turn_ended(error)),
            Activity::Wrote(path) => {
                self.wrote.insert(path);
                return None;
            }
            // The run's driver answers it.
            Activity::Permit { .. } => return None,
        }
        self.view.rev += 1;
        None
    }

    /// The agent asked the user `question`.
    pub(super) fn ask(&mut self, question: Question) {
        if self.view.state.is_over() {
            return;
        }
        self.view.asked = Some(question);
        self.set(State::Asking);
    }

    /// The user answered, and the answer went to the agent. False when no
    /// question waits.
    pub(super) fn answered(&mut self) -> bool {
        if self.view.state != State::Asking {
            return false;
        }
        self.view.asked = None;
        self.owed += 1;
        self.set(State::Working);
        true
    }

    /// The agent says it is done, with what it did and what to remember.
    pub(super) fn done(&mut self, summary: String, decisions: Vec<String>) {
        self.view.summary = Some(summary);
        self.view.decisions = decisions;
        self.view.rev += 1;
    }

    // One turn ended, with `error` when it failed.
    fn turn_ended(&mut self, error: Option<String>) -> TurnEnd {
        self.owed = self.owed.saturating_sub(1);
        if self.view.state.is_over() {
            return TurnEnd::Over;
        }
        if let Some(error) = error {
            self.fail(error);
            return TurnEnd::Over;
        }
        if self.owed > 0 {
            self.view.rev += 1;
            return TurnEnd::Pending;
        }
        if self.view.state == State::Asking {
            self.view.rev += 1;
            return TurnEnd::AwaitAnswer;
        }
        self.set(State::Checking);
        TurnEnd::Check
    }

    /// What the check found: nothing, or the problems.
    pub(super) fn checked(&mut self, result: Result<(), String>) -> AfterCheck {
        match result {
            Ok(()) => {
                if self.view.summary.is_none() {
                    self.view.summary = self.view.said.clone();
                }
                self.set(State::Done);
                AfterCheck::Over
            }
            Err(problems) if self.retries < RETRIES => {
                self.retries += 1;
                self.owed += 1;
                self.set(State::Working);
                AfterCheck::Retry(format!(
                    "The check found problems. Fix them, then call done again.\n\n{problems}"
                ))
            }
            Err(problems) => {
                self.fail(format!("the check still fails: {problems}"));
                AfterCheck::Over
            }
        }
    }

    /// The check found nothing that is the run's, but `problems` appeared in
    /// files it did not write, which its change may have caused. The agent is
    /// told once, while a retry is left; otherwise the run is done.
    pub(super) fn checked_elsewhere(&mut self, problems: &[String]) -> AfterCheck {
        if self.told_elsewhere || self.retries >= RETRIES {
            return self.checked(Ok(()));
        }
        self.told_elsewhere = true;
        self.retries += 1;
        self.owed += 1;
        self.set(State::Working);
        AfterCheck::Retry(format!(
            "These problems appeared in files you do not hold. If your change caused \
             them, claim those files and fix them; otherwise call done.\n\n{}",
            capped(problems).join("\n")
        ))
    }

    /// The run cannot go on, for `why`.
    pub(super) fn failed(&mut self, why: String) {
        if !self.view.state.is_over() {
            self.fail(why);
        }
    }

    /// The user stopped the run.
    pub(super) fn stopped(&mut self) {
        if !self.view.state.is_over() {
            self.view.asked = None;
            self.set(State::Stopped);
        }
    }

    /// The agent ended before the run did, for `why`.
    pub(super) fn exited(&mut self, why: String) {
        if !self.view.state.is_over() {
            self.fail(why);
        }
    }

    /// Its task now holds `claim`, and the server wrote `wrote` for it, which
    /// are the run's changes.
    pub(super) fn claimed(&mut self, claim: Claim, wrote: Vec<String>) {
        self.view.claim = claim;
        self.wrote.extend(wrote);
        self.view.rev += 1;
    }

    /// What its task holds.
    pub(super) fn claim(&self) -> &Claim {
        &self.view.claim
    }

    /// What the check found that is not the run's to fix: the first 50, then
    /// how many more, and the count of them all.
    pub(super) fn found_elsewhere(&mut self, problems: &[String]) {
        let kept = capped(problems);
        if self.view.elsewhere != kept {
            self.view.elsewhere = kept;
            self.view.elsewhere_count = problems.len();
            self.view.rev += 1;
        }
    }

    /// The project's files its agent was let write, and those the server wrote
    /// for its task.
    pub(super) fn wrote(&self) -> &BTreeSet<String> {
        &self.wrote
    }

    /// The run is over: note the files that changed, failing it for any its
    /// agent wrote outside what it may write, which an undo cannot put back.
    pub(super) fn finish(&mut self, changed: Recorded, outside: &[String], now: u64) {
        let Recorded {
            agent: files,
            others,
        } = changed;
        if !self.view.state.is_over() {
            self.fail("the agent ended without finishing".to_string());
        }
        // A guard: every write the run counts was allowed, and so in scope.
        if !outside.is_empty() {
            self.fail(format!(
                "the agent wrote files it may not, which undo cannot put back: {}",
                outside.join(", ")
            ));
        }
        self.view.undoable = files.iter().any(|file| !outside.contains(&file.path));
        self.view.files = files;
        self.view.others = others;
        self.view.ended = Some(now);
        self.view.rev += 1;
    }

    fn fail(&mut self, error: String) {
        self.view.asked = None;
        self.view.error = Some(error);
        self.set(State::Failed);
    }

    fn set(&mut self, state: State) {
        self.view.state = state;
        self.view.rev += 1;
    }
}

impl RunView {
    /// This run, with its changes put back.
    pub(super) fn undone(&self) -> Self {
        Self {
            state: State::Undone,
            undoable: false,
            rev: self.rev + 1,
            ..self.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run() -> Run {
        let mut run = Run::new("1".into(), "/p".into(), "add a lamp".into(), 5);
        run.sent_prompt();
        run
    }

    fn end(run: &mut Run) -> Option<TurnEnd> {
        run.fold(Activity::TurnEnded { error: None })
    }

    #[test]
    fn a_turn_that_ends_is_checked_and_a_clean_check_is_done() {
        let mut run = run();
        assert_eq!(run.state(), State::Working);
        run.fold(Activity::Said("Added a lamp.".into()));
        assert_eq!(end(&mut run), Some(TurnEnd::Check));
        assert_eq!(run.state(), State::Checking);
        assert_eq!(run.checked(Ok(())), AfterCheck::Over);
        assert_eq!(run.state(), State::Done);
        assert_eq!(run.view().summary.as_deref(), Some("Added a lamp."));
    }

    #[test]
    fn the_summary_done_names_wins_over_what_was_said() {
        let mut run = run();
        run.fold(Activity::Said("thinking aloud".into()));
        run.done("Added a lamp.".into(), vec!["lamps are warm".into()]);
        end(&mut run);
        run.checked(Ok(()));
        assert_eq!(run.view().summary.as_deref(), Some("Added a lamp."));
        assert_eq!(run.view().decisions, ["lamps are warm"]);
    }

    #[test]
    fn a_failed_check_goes_back_to_the_agent_twice_then_fails() {
        let mut run = run();
        for _ in 0..RETRIES {
            assert_eq!(end(&mut run), Some(TurnEnd::Check));
            let AfterCheck::Retry(message) = run.checked(Err("bad field".into())) else {
                panic!("retried");
            };
            assert!(message.contains("bad field"), "{message}");
            assert_eq!(run.state(), State::Working);
        }
        end(&mut run);
        assert_eq!(run.checked(Err("bad field".into())), AfterCheck::Over);
        assert_eq!(run.state(), State::Failed);
        assert!(run.view().error.as_deref().unwrap().contains("bad field"));
    }

    #[test]
    fn problems_that_appeared_elsewhere_are_told_once_as_a_retry() {
        let mut told = run();
        end(&mut told);
        let appeared = ["scenes/hall.jsonl:2: mesh 'stall' not found".to_string()];
        let AfterCheck::Retry(message) = told.checked_elsewhere(&appeared) else {
            panic!("told");
        };
        assert!(message.contains("files you do not hold"), "{message}");
        assert!(message.contains("scenes/hall.jsonl:2:"), "{message}");
        assert_eq!(told.state(), State::Working);
        end(&mut told);
        assert_eq!(told.checked_elsewhere(&appeared), AfterCheck::Over);
        assert_eq!(told.state(), State::Done);
        // Not when no retry is left.
        let mut spent = run();
        for _ in 0..RETRIES {
            end(&mut spent);
            spent.checked(Err("bad".into()));
        }
        end(&mut spent);
        assert_eq!(spent.checked_elsewhere(&appeared), AfterCheck::Over);
        assert_eq!(spent.state(), State::Done);
    }

    #[test]
    fn the_problems_left_elsewhere_are_kept_to_fifty_and_a_count() {
        let mut run = run();
        let problems: Vec<String> = (0..53).map(|i| format!("problem {i}")).collect();
        run.found_elsewhere(&problems);
        assert_eq!(run.view().elsewhere.len(), 51);
        assert_eq!(run.view().elsewhere.last().unwrap(), "and 3 more");
        assert_eq!(run.view().elsewhere_count, 53);
        end(&mut run);
        let AfterCheck::Retry(message) = run.checked_elsewhere(&problems) else {
            panic!("told");
        };
        assert!(message.ends_with("problem 49\nand 3 more"), "{message}");
    }

    #[test]
    fn a_question_waits_for_its_answer_and_the_answer_starts_a_turn() {
        let mut run = run();
        run.ask(Question {
            question: "Which color?".into(),
            choices: vec!["red".into(), "blue".into()],
        });
        assert_eq!(run.state(), State::Asking);
        assert_eq!(end(&mut run), Some(TurnEnd::AwaitAnswer));
        assert!(run.answered());
        assert_eq!(run.state(), State::Working);
        assert!(run.view().asked.is_none());
        assert!(!run.answered(), "no question waits");
        assert_eq!(end(&mut run), Some(TurnEnd::Check));
    }

    // An answer sent before the turn that asked had ended owes a turn of its own.
    #[test]
    fn a_turn_still_owed_holds_off_the_check() {
        let mut run = run();
        run.ask(Question {
            question: "Which?".into(),
            choices: Vec::new(),
        });
        assert!(run.answered());
        assert_eq!(end(&mut run), Some(TurnEnd::Pending));
        assert_eq!(end(&mut run), Some(TurnEnd::Check));
    }

    #[test]
    fn a_turn_that_fails_ends_the_run() {
        let mut run = run();
        let ended = run.fold(Activity::TurnEnded {
            error: Some("over budget".into()),
        });
        assert_eq!(ended, Some(TurnEnd::Over));
        assert_eq!(run.state(), State::Failed);
        assert_eq!(run.view().error.as_deref(), Some("over budget"));
    }

    #[test]
    fn a_stopped_run_stays_stopped_when_its_agent_exits() {
        let mut run = run();
        run.stopped();
        run.exited("killed".into());
        assert_eq!(run.state(), State::Stopped);
        assert_eq!(end(&mut run), Some(TurnEnd::Over));
    }

    #[test]
    fn an_agent_that_exits_mid_run_fails_it() {
        let mut run = run();
        run.exited("exited with code 1".into());
        assert_eq!(run.state(), State::Failed);
    }

    #[test]
    fn the_card_keeps_the_latest_steps_and_the_most_spent() {
        let mut run = run();
        for n in 0..10 {
            run.fold(Activity::Step(format!("step {n}")));
        }
        assert_eq!(run.view().steps.len(), STEPS);
        assert_eq!(run.view().steps[0], "step 4");
        run.fold(Activity::Spend {
            usd: 0.5,
            estimate: true,
        });
        run.fold(Activity::Spend {
            usd: 0.25,
            estimate: true,
        });
        assert!((run.view().spend.usd - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn a_write_outside_its_files_fails_a_finished_run_and_only_its_own_files_undo() {
        let file = |path: &str| FileChange {
            path: path.into(),
            change: Change::Added,
        };
        let outside = ["notes.txt".to_string()];
        let mut run = run();
        end(&mut run);
        run.checked(Ok(()));
        let changed = Recorded {
            agent: vec![file("notes.txt"), file("scene.jsonl")],
            others: Vec::new(),
        };
        run.finish(changed, &outside, 9);
        assert_eq!(run.state(), State::Failed);
        assert!(run.view().undoable);
        assert_eq!(run.view().ended, Some(9));
        let error = run.view().error.as_deref().unwrap();
        assert!(error.contains("notes.txt") && error.contains("cannot put back"));
        let mut alone = self::run();
        end(&mut alone);
        alone.checked(Ok(()));
        let changed = Recorded {
            agent: vec![file("notes.txt")],
            others: Vec::new(),
        };
        alone.finish(changed, &outside, 9);
        assert!(!alone.view().undoable, "nothing of it can be put back");
    }

    #[test]
    fn every_change_raises_the_revision() {
        let mut run = run();
        let mut last = run.view().rev;
        let mut raised = |run: &Run| {
            assert!(run.view().rev > last);
            last = run.view().rev;
        };
        run.fold(Activity::Step("Reading".into()));
        raised(&run);
        run.fold(Activity::Said("hi".into()));
        raised(&run);
        end(&mut run);
        raised(&run);
        run.checked(Ok(()));
        raised(&run);
        run.finish(Recorded::default(), &[], 1);
        raised(&run);
        assert!(run.view().undone().rev > last);
    }
}
