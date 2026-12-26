//! One agent of a prompt, the coordinator, the planner or a task's worker: what the page
//! is shown of it, and the steps it goes through from its first message to
//! its end.

use std::collections::BTreeSet;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::claim::Claim;
use super::problem::{Problem, capped, cut, listed};
use super::provider::Activity;

// How many of the latest steps a run keeps for its card.
const STEPS: usize = 6;

// How many times the agent is sent the check's problems before the run fails.
const RETRIES: u32 = 2;

// How many of the latest failed checks a run keeps, and the most of each, in
// bytes.
const CHECKS: usize = 20;
const CHECK: usize = 2000;

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde passes a reference"
)]
fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// Where a prompt, or one of its agents, stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::api) enum State {
    /// The project is noted and the agent is starting.
    Starting,
    /// A task waits for those before it.
    Pending,
    /// The planner plans the prompt's tasks.
    Planning,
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
    /// A task that never ran: the prompt ended first, or a new plan replaced
    /// it.
    Skipped,
}

impl State {
    /// Whether the run has ended.
    pub(super) fn is_over(self) -> bool {
        matches!(
            self,
            Self::Done | Self::Failed | Self::Stopped | Self::Undone | Self::Skipped
        )
    }
}

/// A question the agent asked the user, with the answers it offers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[expect(clippy::struct_field_names, reason = "the page reads them so")]
pub(in crate::api) struct Question {
    pub(super) question: String,
    pub(super) choices: Vec<String>,
    /// Whether it says that what the user asked for will not be built as they
    /// asked, rather than only wanting a detail. No task starts while one is
    /// open.
    pub(super) issue: bool,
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

/// What a run has used: the tokens its agents read afresh and wrote. Input
/// read back from a program's cache is left out, as it is read again on
/// every call and would count many times over.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::api) struct Spend {
    pub(super) tokens: u64,
}

/// What a worker says as it finishes its task.
#[derive(Clone, Debug, Default, Deserialize)]
pub(in crate::api) struct Report {
    /// What was done, for the user.
    pub(super) summary: String,
    /// What later tasks and prompts keep to.
    #[serde(default)]
    pub(super) decisions: Vec<String>,
    /// The problems it saw and left.
    #[serde(default)]
    pub(super) unsolved: Vec<String>,
}

/// A small fix the coordinator sent straight to a worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(in crate::api) enum Fix {
    /// Sent, and not handed back.
    Sent,
    /// Its worker handed it to the planner, which planned the request in its
    /// place: it ended as failed, with its changes put back.
    Handed,
}

/// One agent as the page shows it: the coordinator, the planner, or one
/// task's worker. Each change raises `rev`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(in crate::api) struct TaskView {
    /// The prompt's number and the task's, `PROMPT.N`; the coordinator's is
    /// the prompt's own, and the planner's `PROMPT.plan`.
    pub(super) id: String,
    /// What the user sees of the task.
    pub(super) title: String,
    /// Which of the prompt's plans it came from, counted from 1; 0 for the
    /// coordinator and the planner, and in a record from before plans.
    #[serde(default)]
    pub(super) plan: u32,
    /// Whether it is the prompt's polish task, which looks at the whole
    /// application once the plan's tasks are done.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) polish: bool,
    /// Whether it is a small fix the coordinator sent straight to a worker,
    /// and whether that worker handed it to the planner; none when not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) fix: Option<Fix>,
    /// How long its agent worked, in milliseconds: not while it waited for an
    /// answer, nor for a task to end.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub(super) took: u64,
    /// Whether a check of its work has run, so what it found elsewhere is
    /// what a check said, not what none did.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) checked: bool,
    pub(super) state: State,
    pub(super) rev: u64,
    /// The latest steps, oldest first.
    pub(super) steps: Vec<String>,
    /// The latest text the agent said.
    pub(super) said: Option<String>,
    pub(super) asked: Option<Question>,
    pub(super) spend: Spend,
    pub(super) summary: Option<String>,
    /// What the agent noted for later prompts.
    pub(super) decisions: Vec<String>,
    /// The problems the agent saw and left, which later tasks are told.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) unsolved: Vec<String>,
    /// The files its agent changed.
    pub(super) files: Vec<FileChange>,
    pub(super) error: Option<String>,
    /// What its task holds.
    pub(super) claim: Claim,
    /// What its last check found that the task did not break, which is not
    /// its to fix: the first 50, then how many more. While any is left, the
    /// application is not cooked.
    pub(super) elsewhere: Vec<String>,
    /// How many problems that is in all.
    pub(super) elsewhere_count: usize,
    /// The areas and files its last check found no application uses, whose
    /// problems are not looked for: the first 50, then how many more.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) unused: Vec<String>,
    /// What each of its latest failed checks found, oldest first: those the
    /// agent ran and the server's, a cook's failure among them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) failed_checks: Vec<String>,
}

impl TaskView {
    /// A task of plan `plan` not run yet.
    pub(super) fn pending(id: String, title: String, plan: u32) -> Self {
        Self {
            id,
            title,
            plan,
            polish: false,
            fix: None,
            took: 0,
            checked: false,
            state: State::Pending,
            rev: 1,
            steps: Vec::new(),
            said: None,
            asked: None,
            spend: Spend::default(),
            summary: None,
            decisions: Vec::new(),
            unsolved: Vec::new(),
            files: Vec::new(),
            error: None,
            claim: Claim::default(),
            elsewhere: Vec::new(),
            elsewhere_count: 0,
            unused: Vec::new(),
            failed_checks: Vec::new(),
        }
    }

    /// This task, as the prompt's polish task when `polish` says so.
    pub(super) fn polishing(mut self, polish: bool) -> Self {
        self.polish = polish;
        self
    }

    /// This task, as the prompt's small fix when `fix` says so.
    pub(super) fn fixing(mut self, fix: bool) -> Self {
        self.fix = fix.then_some(Fix::Sent);
        self
    }

    /// This task, never run.
    pub(super) fn skipped(mut self) -> Self {
        self.state = State::Skipped;
        self.rev += 1;
        self
    }
}

/// What follows the end of one of the agent's turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TurnEnd {
    /// Another message is on its way to the agent; its turn follows.
    Pending,
    /// The user has a question to answer.
    AwaitAnswer,
    /// The turn is over with nothing owed: a worker's work is checked, a
    /// planner's plan or the coordinator's choice is read.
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

/// One agent, folded from what it does and what the user and server say.
pub(super) struct Run {
    view: TaskView,
    // Messages sent whose turn has not ended.
    owed: u32,
    retries: u32,
    // The files its agent was let write, and those the server wrote for its
    // task, such as a new area's, as the project names them.
    wrote: BTreeSet<String>,
    // The areas the server made for it.
    made: Vec<String>,
    // Whether the agent was told of problems that appeared outside its files.
    told_elsewhere: bool,
    // Whether it was told of files its application no longer includes.
    told_dropped: bool,
    // What its earlier programs used, once it is started again: a program
    // reports what it used from its own start.
    spent_before: u64,
    // Why it failed, before any note on what became of its changes.
    cause: Option<String>,
    // The numbers of the tasks it waited for.
    after: Vec<String>,
    // Since when its agent works, while it does.
    since: Option<Instant>,
}

impl Run {
    /// An agent starting: the coordinator or the planner, at plan 0, or a
    /// task of plan `plan`.
    pub(super) fn new(id: String, title: String, plan: u32) -> Self {
        let mut view = TaskView::pending(id, title, plan);
        view.state = State::Starting;
        Self {
            view,
            owed: 0,
            retries: 0,
            wrote: BTreeSet::new(),
            made: Vec::new(),
            told_elsewhere: false,
            told_dropped: false,
            spent_before: 0,
            cause: None,
            after: Vec::new(),
            since: None,
        }
    }

    /// This task, started once those numbered `after` were done.
    pub(super) fn after(mut self, after: Vec<String>) -> Self {
        self.after = after;
        self
    }

    /// The numbers of the tasks it waited for.
    pub(super) fn waited_for(&self) -> &[String] {
        &self.after
    }

    /// It is the prompt's polish task.
    pub(super) fn polishes(&mut self) {
        self.view.polish = true;
    }

    /// It is the prompt's small fix.
    pub(super) fn fixes(&mut self) {
        self.view.fix = Some(Fix::Sent);
    }

    /// Its worker hands the fix to the planner, for `why`: it ends as failed,
    /// so what it changed is put back. Whether it did, as only a small fix
    /// still going can be handed back.
    pub(super) fn hand_back(&mut self, why: &str) -> bool {
        if self.view.state.is_over() || self.view.fix != Some(Fix::Sent) {
            return false;
        }
        self.view.fix = Some(Fix::Handed);
        self.fail(format!("it needs more than a small fix: {why}"));
        true
    }

    /// A new program carries it on, such as a planner started to plan
    /// again: what that one uses adds to what this one has.
    pub(super) fn restarted(&mut self) {
        self.spent_before = self.view.spend.tokens;
    }

    pub(super) fn view(&self) -> &TaskView {
        &self.view
    }

    pub(super) fn state(&self) -> State {
        self.view.state
    }

    /// A message went to the agent, which starts a turn: its first, or the
    /// planner's once a task fails.
    pub(super) fn sent(&mut self) {
        self.owed += 1;
        self.set(State::Working);
    }

    /// The planner's plan, or the coordinator's choice, is in: it is done,
    /// unless a task fails and the planner is started again to plan anew.
    pub(super) fn idle(&mut self) {
        if !self.view.state.is_over() {
            self.set(State::Done);
        }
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
            Activity::Spend { tokens } => {
                self.view.spend.tokens = (self.spent_before + tokens).max(self.view.spend.tokens);
            }
            Activity::TurnEnded { error } => return Some(self.turn_ended(error)),
            Activity::Wrote(path) => {
                self.wrote.insert(path);
                return None;
            }
        }
        self.view.rev += 1;
        None
    }

    /// The agent asked the user `question`. One that takes the place of an
    /// issue still open is that issue asked again.
    pub(super) fn ask(&mut self, mut question: Question) {
        if self.view.state.is_over() {
            return;
        }
        question.issue |= self.raises_issue();
        self.view.asked = Some(question);
        self.set(State::Asking);
    }

    /// Whether the question it waits on is an issue.
    pub(super) fn raises_issue(&self) -> bool {
        self.view.asked.as_ref().is_some_and(|asked| asked.issue)
    }

    /// Whether the turn going on began before the last message for it, so what
    /// it does was decided without reading that.
    pub(super) fn has_unread(&self) -> bool {
        self.owed > 1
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

    /// The agent says it is done.
    pub(super) fn done(&mut self, report: Report) {
        self.view.summary = Some(report.summary);
        self.view.decisions = report.decisions;
        self.view.unsolved = report.unsolved;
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
        self.view.rev += 1;
        TurnEnd::Check
    }

    /// The server checks what the agent wrote.
    pub(super) fn checking(&mut self) {
        if !self.view.state.is_over() {
            self.set(State::Checking);
        }
    }

    /// Keep what a failed check found in the run's record.
    pub(super) fn check_failed(&mut self, problems: &str) {
        let kept = &mut self.view.failed_checks;
        if kept.len() == CHECKS {
            kept.remove(0);
        }
        kept.push(cut(problems, CHECK));
        self.view.rev += 1;
    }

    /// What the check found: nothing, or the problems.
    pub(super) fn checked(&mut self, result: Result<(), String>) -> AfterCheck {
        if let Err(problems) = &result {
            self.check_failed(problems);
        }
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

    /// The check found nothing that is the run's, but its change may have
    /// caused what it found elsewhere: `problems` that appeared in files it did
    /// not write, and files `dropped` from the application. The agent is told
    /// of each kind once, while a retry is left; otherwise the run is done.
    pub(super) fn checked_elsewhere(
        &mut self,
        problems: &[Problem],
        dropped: &[String],
    ) -> AfterCheck {
        let mut parts = Vec::new();
        if !problems.is_empty() && !self.told_elsewhere {
            parts.push(format!(
                "These problems appeared in files you do not hold. If your change caused \
                 them, claim those files and fix them; otherwise call done.\n\n{}",
                listed(problems).join("\n")
            ));
        }
        if !dropped.is_empty() && !self.told_dropped {
            parts.push(format!(
                "An application included these files when your task began, and none does \
                 now. If your change took them out, put the `Include` back unless the \
                 request was to remove them; otherwise call done.\n\n{}",
                capped(dropped).join("\n")
            ));
        }
        if parts.is_empty() || self.retries >= RETRIES {
            return self.checked(Ok(()));
        }
        self.told_elsewhere |= !problems.is_empty();
        self.told_dropped |= !dropped.is_empty();
        self.retries += 1;
        self.owed += 1;
        self.set(State::Working);
        let message = parts.join("\n\n");
        self.check_failed(&message);
        AfterCheck::Retry(message)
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
    pub(super) fn claimed(&mut self, claim: Claim, wrote: Vec<String>, made: &[String]) {
        self.view.claim = claim;
        self.wrote.extend(wrote);
        self.made.extend_from_slice(made);
        self.view.rev += 1;
    }

    /// The areas the server made for it, which joined the application's file.
    pub(super) fn made(&self) -> &[String] {
        &self.made
    }

    /// What its task holds.
    pub(super) fn claim(&self) -> &Claim {
        &self.view.claim
    }

    /// What the check found that is not the run's to fix: the first 50, then
    /// how many more, and the count of them all; and `unused`, what it found
    /// no application uses.
    pub(super) fn found_elsewhere(&mut self, problems: &[Problem], unused: &[String]) {
        let kept = listed(problems);
        let unused = capped(unused);
        if !self.view.checked || self.view.elsewhere != kept || self.view.unused != unused {
            self.view.checked = true;
            self.view.elsewhere = kept;
            self.view.elsewhere_count = problems.len();
            self.view.unused = unused;
            self.view.rev += 1;
        }
    }

    /// The project's files its agent was let write, and those the server wrote
    /// for its task.
    pub(super) fn wrote(&self) -> &BTreeSet<String> {
        &self.wrote
    }

    /// The task is over: note the files its agent changed, failing it for any
    /// it wrote outside what it may write, which an undo cannot put back.
    pub(super) fn finish(&mut self, files: Vec<FileChange>, outside: &[String]) {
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
        self.view.files = files;
        self.view.rev += 1;
    }

    /// The task failed and what its agent changed was put back, or stays
    /// for `refused`.
    pub(super) fn put_back(&mut self, refused: Option<String>) {
        let note = match refused {
            None => {
                self.view.files.clear();
                "; its changes were put back".to_string()
            }
            Some(why) => format!("; its changes stay, as {why}"),
        };
        if let Some(error) = &mut self.view.error {
            error.push_str(&note);
        }
        self.view.rev += 1;
    }

    /// Its changes were put back but for what `why` names.
    pub(super) fn left_behind(&mut self, why: &str) {
        if let Some(error) = &mut self.view.error {
            error.push_str(", but ");
            error.push_str(why);
        }
        self.view.rev += 1;
    }

    /// Why it failed, without what became of its changes.
    pub(super) fn cause(&self) -> Option<&str> {
        self.cause.as_deref()
    }

    fn fail(&mut self, error: String) {
        self.view.asked = None;
        self.cause = Some(error.clone());
        self.view.error = Some(error);
        self.set(State::Failed);
    }

    fn set(&mut self, state: State) {
        let works = |state: State| matches!(state, State::Working | State::Checking);
        match (works(self.view.state), works(state)) {
            (false, true) => self.since = Some(Instant::now()),
            (true, false) => {
                if let Some(since) = self.since.take() {
                    let took = u64::try_from(since.elapsed().as_millis()).unwrap_or(u64::MAX);
                    self.view.took = self.view.took.saturating_add(took);
                }
            }
            _ => {}
        }
        self.view.state = state;
        self.view.rev += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run() -> Run {
        let mut run = Run::new("1.1".into(), "Lamp".into(), 1);
        run.sent();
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
        run.checking();
        assert_eq!(run.state(), State::Checking);
        assert_eq!(run.checked(Ok(())), AfterCheck::Over);
        assert_eq!(run.state(), State::Done);
        assert_eq!(run.view().summary.as_deref(), Some("Added a lamp."));
    }

    #[test]
    fn the_summary_done_names_wins_over_what_was_said() {
        let mut run = run();
        run.fold(Activity::Said("thinking aloud".into()));
        run.done(Report {
            summary: "Added a lamp.".into(),
            decisions: vec!["lamps are warm".into()],
            unsolved: vec!["the road ends early".into()],
        });
        end(&mut run);
        run.checked(Ok(()));
        assert_eq!(run.view().summary.as_deref(), Some("Added a lamp."));
        assert_eq!(run.view().decisions, ["lamps are warm"]);
        assert_eq!(run.view().unsolved, ["the road ends early"]);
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
    fn the_latest_failed_checks_are_kept_once_the_run_is_done() {
        let mut run = run();
        for n in 0..CHECKS {
            run.check_failed(&format!("its own {n}"));
        }
        end(&mut run);
        run.checked(Err("bad field\n".repeat(CHECK)));
        end(&mut run);
        run.checked(Ok(()));
        assert_eq!(run.state(), State::Done);
        let kept = &run.view().failed_checks;
        assert_eq!(kept.len(), CHECKS);
        assert_eq!(kept[0], "its own 1");
        let last = kept.last().unwrap();
        assert!(last.starts_with("bad field\n"), "{last}");
        assert!(last.ends_with("(the rest is left out)"), "{last}");
    }

    #[test]
    fn problems_that_appeared_elsewhere_are_told_once_as_a_retry() {
        let mut told = run();
        end(&mut told);
        let appeared = [Problem {
            file: Some("assets/scenes/hall.jsonl".into()),
            line: Some(2),
            diagnostic: "mesh 'stall' not found".into(),
        }];
        let AfterCheck::Retry(message) = told.checked_elsewhere(&appeared, &[]) else {
            panic!("told");
        };
        assert!(message.contains("files you do not hold"), "{message}");
        assert!(message.contains("assets/scenes/hall.jsonl:2:"), "{message}");
        assert_eq!(told.state(), State::Working);
        end(&mut told);
        // A file it then took out of the application is another matter.
        let dropped = ["assets/areas/lamps/lamps.jsonl".to_string()];
        let AfterCheck::Retry(message) = told.checked_elsewhere(&appeared, &dropped) else {
            panic!("told");
        };
        assert!(
            message.contains("assets/areas/lamps/lamps.jsonl"),
            "{message}"
        );
        assert!(!message.contains("assets/scenes/hall.jsonl"), "{message}");
        end(&mut told);
        assert_eq!(
            told.checked_elsewhere(&appeared, &dropped),
            AfterCheck::Over
        );
        assert_eq!(told.state(), State::Done);
        // Not when no retry is left.
        let mut spent = run();
        for _ in 0..RETRIES {
            end(&mut spent);
            spent.checked(Err("bad".into()));
        }
        end(&mut spent);
        assert_eq!(spent.checked_elsewhere(&appeared, &[]), AfterCheck::Over);
        assert_eq!(spent.state(), State::Done);
    }

    #[test]
    fn the_problems_left_elsewhere_are_kept_to_fifty_and_a_count() {
        let mut run = run();
        let problems: Vec<Problem> = (0..53)
            .map(|i| Problem::unplaced(format!("problem {i}")))
            .collect();
        run.found_elsewhere(&problems, &[]);
        assert_eq!(run.view().elsewhere.len(), 51);
        assert_eq!(run.view().elsewhere.last().unwrap(), "and 3 more");
        assert_eq!(run.view().elsewhere_count, 53);
        end(&mut run);
        let AfterCheck::Retry(message) = run.checked_elsewhere(&problems, &[]) else {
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
            issue: false,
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
            issue: false,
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
        run.fold(Activity::Spend { tokens: 500 });
        run.fold(Activity::Spend { tokens: 250 });
        assert_eq!(run.view().spend.tokens, 500);
        // A program started again counts from nothing, and adds to it.
        run.restarted();
        run.fold(Activity::Spend { tokens: 250 });
        assert_eq!(run.view().spend.tokens, 750);
    }

    #[test]
    fn a_write_outside_its_files_fails_a_finished_task() {
        let file = |path: &str| FileChange {
            path: path.into(),
            change: Change::Added,
        };
        let outside = ["notes.txt".to_string()];
        let mut run = run();
        end(&mut run);
        run.checked(Ok(()));
        run.finish(vec![file("notes.txt"), file("scene.jsonl")], &outside);
        assert_eq!(run.state(), State::Failed);
        assert_eq!(run.view().files.len(), 2);
        let error = run.view().error.as_deref().unwrap();
        assert!(error.contains("notes.txt") && error.contains("cannot put back"));
    }

    #[test]
    fn a_failed_task_says_whether_its_changes_were_put_back() {
        let file = |path: &str| FileChange {
            path: path.into(),
            change: Change::Changed,
        };
        let mut back = run();
        back.failed("the check still fails".into());
        back.finish(vec![file("a.jsonl")], &[]);
        back.put_back(None);
        assert!(back.view().files.is_empty());
        assert_eq!(
            back.view().error.as_deref(),
            Some("the check still fails; its changes were put back")
        );
        let mut kept = run();
        kept.failed("the check still fails".into());
        kept.finish(vec![file("a.jsonl")], &[]);
        kept.put_back(Some("these changed since: a.jsonl".into()));
        assert_eq!(kept.view().files, [file("a.jsonl")]);
        assert!(
            kept.view()
                .error
                .as_deref()
                .unwrap()
                .ends_with("changed since: a.jsonl")
        );
    }

    #[test]
    fn a_planner_done_with_its_plan_takes_up_a_new_message() {
        let mut run = run();
        assert_eq!(end(&mut run), Some(TurnEnd::Check));
        run.idle();
        assert_eq!(run.state(), State::Done);
        run.sent();
        assert_eq!(run.state(), State::Working);
        assert_eq!(end(&mut run), Some(TurnEnd::Check));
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
        run.finish(Vec::new(), &[]);
        raised(&run);
    }
}
