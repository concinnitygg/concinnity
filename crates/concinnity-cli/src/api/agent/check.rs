//! The server's check of a run's work: validate the project, send each problem
//! to whoever owns the file it is in, and cook the application once nothing
//! is left that is the run's to fix.

use concinnity_host::store::source::Root;
use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use concinnity_cook::Diagnostic;

use super::area;
use super::claim::Claim;
use super::problem::{Problem, cut, listed};
use super::used::Used;
use crate::api::host::group::{Cut, end_group, read_all, start_group, wait_group};
use crate::api::host::{Exit, Spawned};
use crate::authoring::named;
use crate::authoring::{locate, validate};
use crate::command::apps_under;
use crate::project::Layout;

// How long a cook may take before it is ended.
const COOK_LIMIT: Duration = Duration::from_mins(15);

/// What the check of a project found.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Checked {
    /// How many asset files it read.
    pub(super) files: usize,
    /// Those in what the applications use.
    pub(super) problems: Vec<Problem>,
    /// The files the applications use.
    pub(super) used: BTreeSet<String>,
    /// The files no application uses.
    pub(super) unused: Vec<Unused>,
}

/// Files no application uses, checked apart from those that are.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Unused {
    /// What the user is told is not used.
    pub(super) name: String,
    files: Vec<String>,
    problems: Vec<Problem>,
}

/// What a task's problems are told apart by.
#[derive(Clone, Debug, Default)]
pub(in crate::api) struct Routing {
    /// The files it wrote.
    pub(super) wrote: BTreeSet<String>,
    /// The files the prompt's earlier tasks wrote.
    pub(super) earlier: BTreeSet<String>,
    /// What it holds.
    pub(super) holds: Claim,
    /// The project before it began.
    pub(super) before: Known,
    /// The problems there before the prompt's first task began.
    pub(super) outset: Vec<Problem>,
    /// The prompt's other running tasks.
    pub(super) others: Vec<Other>,
    /// What tasks still to come see to: the plan's that have not run, and,
    /// once a task has failed, what it changed.
    pub(super) later: Claim,
}

/// What a check found, kept to tell a later one's findings apart by.
#[derive(Clone, Debug, Default)]
pub(super) struct Known {
    /// Every problem, in what an application used or not.
    pub(super) problems: Vec<Problem>,
    /// The files the applications used.
    pub(super) used: BTreeSet<String>,
}

/// What of a check a task has to do with.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Judged {
    /// The problems in what the applications use and in what the task wrote.
    pub(super) problems: Vec<Problem>,
    /// What no application uses, each once.
    pub(super) unused: Vec<String>,
    /// The files an application used before the task and none does now, which
    /// the task did not write.
    pub(super) dropped: Vec<String>,
}

impl Checked {
    /// All it found, in what an application uses or not.
    pub(super) fn known(self) -> Known {
        let unused = self.unused.into_iter().flat_map(|unused| unused.problems);
        Known {
            problems: self.problems.into_iter().chain(unused).collect(),
            used: self.used,
        }
    }

    /// This check for the task of `routing`. Files no application uses may
    /// lack what they need from ones that are gone, and are never cooked, so
    /// their problems count only once the prompt writes there. What another
    /// task holds is that one's to include.
    pub(super) fn judged(self, routing: &Routing) -> Judged {
        let wrote = |file: &String| routing.wrote.contains(file);
        let held = |file: &String| holder(&routing.others, file).is_some();
        let mut judged = Judged {
            problems: self.problems,
            unused: Vec::new(),
            dropped: Vec::new(),
        };
        for unused in self.unused {
            let dropped = unused
                .files
                .iter()
                .filter(|file| routing.before.used.contains(*file) && !wrote(file) && !held(file));
            for file in dropped {
                if !judged.dropped.contains(file) {
                    judged.dropped.push(file.clone());
                }
            }
            let own = |file: &String| wrote(file) || routing.earlier.contains(file);
            if unused.files.iter().any(own) {
                judged.problems.extend(unused.problems);
            } else if unused.files.iter().any(held) {
                continue;
            }
            if !judged.unused.contains(&unused.name) {
                judged.unused.push(unused.name);
            }
        }
        judged
    }
}

/// Validate every asset file of the project at `at`: each application, and each
/// file neither one nor another file includes, as a whole, which checks the
/// files it includes within it. Each problem once, prefixed with the file and
/// line it is in, and each `$id` in an area that lacks its area's prefix.
pub(super) fn check(at: &Layout) -> Checked {
    let root = at.root();
    let found = at.files();
    let name = |path: &Path| named(root, path);
    let mut problems: Vec<Problem> = found
        .unreadable
        .iter()
        .map(|(dir, e)| Problem::unplaced(format!("{}: {e}", name(dir))))
        .collect();
    let used = Used::of(&found.files, at);
    let root = &at.held(at.seen());
    for top in &used.tops {
        add(&mut problems, whole(top, root));
    }
    let mut unused: Vec<Unused> = Vec::new();
    for tree in used.unused {
        let mut own = Vec::new();
        add(&mut own, whole(&tree.top, root));
        own.retain(|p| !problems.contains(p) && !unused.iter().any(|u| u.problems.contains(p)));
        unused.push(Unused {
            name: tree.name,
            files: tree.files,
            problems: own,
        });
    }
    let paths: Vec<String> = found.files.iter().map(|file| name(file)).collect();
    for (file, line, diagnostic) in area::unprefixed_ids(at, paths.iter().map(String::as_str)) {
        let list = unused
            .iter_mut()
            .find(|unused| unused.files.contains(&file))
            .map_or(&mut problems, |unused| &mut unused.problems);
        let problem = Problem {
            file: Some(file),
            line: Some(line),
            diagnostic,
        };
        add(list, [problem]);
    }
    Checked {
        files: found.files.len(),
        problems,
        used: used.included,
        unused,
    }
}

// Put each of `more` in `problems` that is not there yet.
fn add(problems: &mut Vec<Problem>, more: impl IntoIterator<Item = Problem>) {
    for problem in more {
        if !problems.contains(&problem) {
            problems.push(problem);
        }
    }
}

// The problems of the file `top` in the project an agent reads from `held` and
// of those it includes, checked as a whole.
fn whole(top: &Path, held: &Root) -> Vec<Problem> {
    let root = held.dir();
    let label = named(root, top);
    let errors = match validate(top, Some(held)) {
        Ok(Ok(_)) => return Vec::new(),
        Ok(Err(errors)) => errors,
        Err(e) => {
            return vec![Problem {
                file: Some(label),
                line: None,
                diagnostic: Diagnostic::world(e.to_string()),
            }];
        }
    };
    locate(top, Some(held), errors)
        .into_iter()
        .map(|error| match &error.file {
            Some(at) => Problem {
                file: Some(named(root, at)),
                line: error.line,
                diagnostic: error.diagnostic,
            },
            None => Problem::unplaced(format!("{label}: {}", error.diagnostic)),
        })
        .collect()
}

/// The problems a check found, by whose they are.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Routed {
    /// The prompt's, in a file the run wrote, or there before it in one it
    /// holds: the run's to fix.
    pub(super) mine: Vec<Problem>,
    /// The prompt's, in a file the run did not write: its doing, maybe, or an
    /// earlier task's.
    pub(super) appeared: Vec<Problem>,
    /// There before the prompt's first task began, or the prompt's and for a
    /// task still to come: never sent.
    pub(super) noted: Vec<Problem>,
    /// In files another live task of the prompt holds: that task's, so
    /// neither sent nor noted here.
    pub(super) theirs: Vec<Problem>,
    /// The number of the first task `theirs` waits on.
    pub(super) waits_for: Option<String>,
    /// What no application uses, whose problems are left out.
    pub(super) unused: Vec<String>,
    /// The files an application used until the run began, which it did not
    /// write: its change may have taken them out.
    pub(super) dropped: Vec<String>,
}

/// Another task of the prompt that is running: its number, its title and
/// what it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Other {
    pub(super) id: String,
    pub(super) title: String,
    pub(super) claim: Claim,
}

// The task of `others` that holds `file`.
fn holder<'a>(others: &'a [Other], file: &str) -> Option<&'a Other> {
    others.iter().find(|other| other.claim.covers(file))
}

impl Routed {
    /// Every problem that is not the run's to fix.
    pub(super) fn elsewhere(&self) -> Vec<Problem> {
        self.appeared.iter().chain(&self.noted).cloned().collect()
    }
}

/// `found` split by whose each problem is, for the task of `routing`. One in a
/// file its agent wrote is the task's, however old. Of the others, one there
/// before the prompt's first task began is only noted, and the rest are the
/// prompt's own, one an earlier task of it left among them. One in a file
/// another running task holds is that task's.
///
/// A problem is the same one as an earlier one when its file and what it says
/// are, whatever line it moved to, and each earlier one matches one found. A
/// new one no file is named for is the run's when it wrote anything and no
/// other task runs; while one does, it may be either's, so it is not the run's,
/// which keeps the cook from running.
pub(super) fn route(found: &[Problem], routing: &Routing) -> Routed {
    let mut outset: Vec<&Problem> = routing.outset.iter().collect();
    let mut before: Vec<&Problem> = routing.before.problems.iter().collect();
    let mut routed = Routed::default();
    for problem in found {
        let own = problem.clone();
        let file = problem.file.as_deref();
        let there = taken(&mut before, problem);
        let old = taken(&mut outset, problem);
        let other = file.and_then(|file| holder(&routing.others, file));
        // The server writes the application's file for a task that may not
        // touch it, so what is old there is not the task's.
        let mine = file.map_or(
            !old && !there && !routing.wrote.is_empty() && routing.others.is_empty(),
            |file| {
                let wrote = routing.wrote.contains(file);
                let holds = routing.holds.covers(file);
                (wrote && (holds || !old)) || (holds && there && !old)
            },
        );
        let later = file.map_or_else(
            || there && routing.later != Claim::default(),
            |file| routing.later.covers(file),
        );
        // One that was there before the prompt never makes the task wait.
        if let Some(other) = other.filter(|_| !old) {
            routed.waits_for.get_or_insert_with(|| other.id.clone());
            routed.theirs.push(own);
        } else if mine {
            routed.mine.push(own);
        } else if old || later {
            routed.noted.push(own);
        } else {
            routed.appeared.push(own);
        }
    }
    routed
}

// Whether `problem` is one of `known`, which each match takes one out of.
fn taken(known: &mut Vec<&Problem>, problem: &Problem) -> bool {
    let at = known.iter().position(|known| known.same(problem));
    at.map(|at| known.swap_remove(at)).is_some()
}

/// The problems of the project at `at` that a prompt left there, whose tasks
/// wrote `wrote`, with `outset` those there before its first task began.
pub(super) fn left_by(at: &Layout, wrote: BTreeSet<String>, outset: &[Problem]) -> Vec<Problem> {
    let routing = Routing {
        earlier: wrote,
        outset: outset.to_vec(),
        ..Routing::default()
    };
    route(&check(at).judged(&routing).problems, &routing).appeared
}

/// What follows a run's check.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    /// Nothing is the run's to fix. The application cooked, unless problems
    /// that are not the run's are left, which would fail the cook too.
    Clean,
    /// These are the run's to fix.
    Fix(String),
    /// The run cannot go on, for this.
    Fail(String),
    /// Nothing is the run's, but the running task with this number holds
    /// problems that keep the application from cooking: check again once
    /// that one checks or ends.
    Wait(String),
    /// The cook failed on an id in an area the running task `id` holds: it
    /// is that one's to fix, and this run waits.
    Theirs { id: String, why: String },
}

/// Why a cook did not pass.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum CookFailed {
    /// The application did not cook, for this; the agent may fix it.
    Broken(String),
    /// The cook was ended before it finished, for this.
    Ended(String),
}

/// Check the project at `at` for the run of `routing`, and cook it with `cook`
/// once nothing is left to fix. The problems come back beside the
/// verdict, by whose they are; while any is left, nothing is cooked.
pub(super) fn verify(
    at: &Layout,
    routing: &Routing,
    cook: &dyn Fn(&Path) -> Result<(), CookFailed>,
) -> (Verdict, Routed) {
    let Judged {
        problems,
        unused,
        dropped,
    } = check(at).judged(routing);
    let mut routed = Routed {
        unused,
        dropped,
        ..route(&problems, routing)
    };
    if !routed.mine.is_empty() {
        return (Verdict::Fix(listed(&routed.mine).join("\n")), routed);
    }
    if let Some(other) = &routed.waits_for {
        return (Verdict::Wait(other.clone()), routed);
    }
    // The cook checks each application whole, so it cannot pass while a
    // problem is left in what one uses.
    if !routed.elsewhere().is_empty() {
        return (Verdict::Clean, routed);
    }
    let verdict = match cook(at.root()) {
        Ok(()) => Verdict::Clean,
        Err(CookFailed::Broken(e)) => {
            let other = routing.others.iter().find(|other| names(&other.claim, &e));
            if let Some(other) = other {
                Verdict::Theirs {
                    id: other.id.clone(),
                    why: e,
                }
            } else if names(&routing.later, &e) && !names(&routing.holds, &e) {
                routed
                    .noted
                    .push(Problem::unplaced(format!("The cook failed: {e}")));
                Verdict::Clean
            } else {
                Verdict::Fix(format!("The cook failed: {e}"))
            }
        }
        Err(CookFailed::Ended(e)) => Verdict::Fail(format!("the cook was ended: {e}")),
    };
    (verdict, routed)
}

// Whether `error` names an id in an area `claim` holds: such an id starts with
// the area's name and a dot. Only the first line names an asset; those under it
// may quote a shader, where `lamps.x` is no id.
fn names(claim: &Claim, error: &str) -> bool {
    let error = error.lines().next().unwrap_or_default();
    claim.areas.iter().any(|area| {
        error
            .match_indices(&area::id_prefix(area::name_of(area)))
            .any(|(at, _)| {
                // The name starts there, not inside a longer one.
                error[..at]
                    .chars()
                    .next_back()
                    .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
            })
    })
}

/// The cook going on now, which the server ends as it stops: in a group of
/// its own, a cook is out of reach of the Ctrl+C that stops the server.
#[derive(Default)]
pub(super) struct Cooking(Mutex<Option<u32>>);

impl Cooking {
    /// End the cook going on, with all it started.
    pub(super) fn end(&self) {
        if let Some(pid) = *self.0.lock().unwrap_or_else(PoisonError::into_inner) {
            end_group(pid);
        }
    }

    fn set(&self, pid: Option<u32>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = pid;
    }
}

// Forgets the cook once it is over, however that came.
struct Cooked<'a>(&'a Cooking);

impl Drop for Cooked<'_> {
    fn drop(&mut self) {
        self.0.set(None);
    }
}

/// Cook each application of the project at `project` with the `cn` at `cn`, in a
/// process of its own run there, as `cn cook` would, kept in `cooking` while it
/// runs: nothing, or why one failed. A cook is ended, with all it started, once
/// `stop` is set or once it has taken 15 minutes.
pub(super) fn cook(
    cn: &Path,
    project: &Path,
    stop: &AtomicBool,
    cooking: &Cooking,
) -> Result<(), CookFailed> {
    for app in apps_under(project) {
        let mut command = Command::new(cn);
        command
            .args(["cook", "--seen", "-f"])
            .arg(&app.path)
            .current_dir(project);
        let Spawned {
            pid,
            input,
            output,
            errors,
            process,
        } = start_group(command, |_| Ok(()))
            .map_err(|e| CookFailed::Broken(format!("the cook did not start: {e}")))?;
        cooking.set(Some(pid));
        let _cooked = Cooked(cooking);
        drop(input);
        drop(read_all(output));
        let stderr = read_all(errors);
        let exit = wait_group(pid, process, stop, Some(COOK_LIMIT)).map_err(|cut| {
            let why = match cut {
                Cut::Stopped => "it was stopped",
                Cut::TooLong => "it took longer than 15 minutes",
                Cut::Unwatched => "it could not be watched",
            };
            CookFailed::Ended(format!("{}: {why}", app.name))
        })?;
        if exit != Exit::Code(0) {
            let stderr = stderr.join().unwrap_or_default();
            let why =
                reason(&stderr).unwrap_or_else(|| "it failed with no reason given".to_string());
            return Err(CookFailed::Broken(format!("{}: {why}", app.name)));
        }
    }
    Ok(())
}

// The most of a cook's error an agent is sent, in bytes.
const REASON: usize = 4000;

// Why a cook that printed `stderr` failed: its error, which comes last, with
// the lines under it, such as where in a shader the compiler stopped.
fn reason(stderr: &str) -> Option<String> {
    const LABEL: &str = "Error: ";
    let start = stderr
        .rmatch_indices(LABEL)
        .map(|(at, _)| at)
        .find(|&at| at == 0 || stderr[..at].ends_with('\n'))?;
    let why = stderr[start + LABEL.len()..].trim();
    Some(cut(why, REASON))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::BTreeSet;
    #[cfg(unix)]
    use std::sync::atomic::Ordering;
    #[cfg(unix)]
    use std::time::Instant;

    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::agent::scope::tests::layout;

    const APP: &str = concat!(
        r#"["AppConfig",{"name":"arena"}]"#,
        "\n",
        r#"["Material",{"$id":"warm"}]"#,
        "\n",
        r#"["ProceduralMesh",{"$id":"cube","generator":"box"}]"#,
        "\n",
        r#"["Include",{"path":"assets/areas/market/market.jsonl"}]"#,
        "\n",
    );

    const INDEX: &str = "assets/areas/market/market.jsonl";

    // What a run that wrote the market's index file wrote.
    fn market() -> BTreeSet<String> {
        BTreeSet::from([INDEX.to_string()])
    }

    // The routing of the first task of a prompt, which wrote `wrote`, where no
    // file an application used before it is told of.
    fn routing(wrote: &BTreeSet<String>, before: &[Problem], others: &[Other]) -> Routing {
        Routing {
            wrote: wrote.clone(),
            before: Known {
                problems: before.to_vec(),
                used: BTreeSet::new(),
            },
            outset: before.to_vec(),
            holds: Claim {
                areas: BTreeSet::new(),
                files: wrote.clone(),
            },
            others: others.to_vec(),
            ..Routing::default()
        }
    }

    // The verdict on the task `routing` is of.
    fn judge(
        tree: &TempTree,
        wrote: &BTreeSet<String>,
        before: &[Problem],
        others: &[Other],
        cook: &dyn Fn(&Path) -> Result<(), CookFailed>,
    ) -> (Verdict, Routed) {
        verify(&layout(tree.path()), &routing(wrote, before, others), cook)
    }

    fn problem(file: Option<&str>, line: usize, what: &str) -> Problem {
        Problem {
            file: file.map(str::to_string),
            line: Some(line),
            diagnostic: Diagnostic::world(what),
        }
    }

    #[test]
    fn a_problem_is_the_runs_when_it_is_in_a_file_the_run_wrote() {
        let found = [
            problem(Some(INDEX), 1, "mine"),
            problem(Some(INDEX), 4, "old and moved"),
            problem(Some("app.jsonl"), 3, "the user's"),
            problem(None, 0, "unplaced and old"),
            problem(None, 0, "unplaced and new"),
        ];
        let before = [
            problem(Some(INDEX), 2, "old and moved"),
            problem(None, 0, "unplaced and old"),
        ];
        let of = |problems: &[usize]| -> Vec<Problem> {
            problems.iter().map(|&i| found[i].clone()).collect()
        };
        let routed = route(&found, &routing(&market(), &before, &[]));
        // An old one in a file the run wrote is the run's too.
        assert_eq!(routed.mine, of(&[0, 1, 4]));
        assert_eq!(routed.appeared, of(&[2]));
        assert_eq!(routed.noted, of(&[3]));
        // Not where only the server wrote, as an area's line in the
        // application's file, which the run may not touch.
        let server = Routing {
            holds: Claim::default(),
            ..routing(&market(), &before, &[])
        };
        let routed = route(&found, &server);
        assert_eq!(routed.mine, of(&[0, 4]));
        assert_eq!(routed.noted, of(&[1, 3]));
        let routed = route(&found, &routing(&BTreeSet::new(), &before, &[]));
        assert!(
            routed.mine.is_empty(),
            "a run that wrote nothing broke nothing"
        );
        assert_eq!(routed.elsewhere().len(), found.len());
    }

    fn lamps() -> Other {
        Other {
            id: "7.2".into(),
            title: "Lamps".into(),
            claim: Claim {
                areas: BTreeSet::from(["assets/areas/lamps".to_string()]),
                files: BTreeSet::new(),
            },
        }
    }

    #[test]
    fn a_problem_in_what_another_running_task_holds_is_that_ones() {
        let found = [
            problem(Some(INDEX), 1, "mine"),
            problem(Some("assets/areas/lamps/lamps.jsonl"), 2, "half done"),
            problem(None, 0, "unplaced and new"),
            problem(None, 0, "unplaced and old"),
        ];
        let before = [problem(None, 0, "unplaced and old")];
        let routed = route(&found, &routing(&market(), &before, &[lamps()]));
        assert_eq!(routed.mine, found[0..=0]);
        assert_eq!(routed.theirs, found[1..=1]);
        // An unplaced new one may be either task's while both run, so it is
        // noted, never waited on: two tasks would wait on each other.
        assert_eq!(routed.appeared, found[2..=2]);
        assert_eq!(routed.noted, found[3..=3]);
        assert_eq!(routed.waits_for.as_deref(), Some("7.2"));
        assert_eq!(routed.elsewhere().len(), 2, "theirs are not noted here");
        let alone = route(&found[2..3], &routing(&market(), &[], &[]));
        assert_eq!(
            alone.mine.len(),
            1,
            "with no other running, it is the run's"
        );
    }

    // What an earlier task of the prompt left is the prompt's own, and stays
    // apart from what was there before it.
    #[test]
    fn a_problem_an_earlier_task_left_goes_to_the_task_that_takes_its_file() {
        let hall = "assets/areas/hall/hall.jsonl";
        let found = [
            problem(Some(INDEX), 1, "left"),
            problem(Some(hall), 1, "there before the prompt"),
            problem(None, 0, "left, in no file"),
        ];
        let there = Routing {
            outset: found[1..=1].to_vec(),
            ..routing(&BTreeSet::new(), &found, &[])
        };
        let holding = |area: &str| Claim {
            areas: BTreeSet::from([format!("assets/areas/{area}")]),
            files: BTreeSet::new(),
        };
        // Nobody takes it: the task is told of it.
        let routed = route(&found, &there);
        assert_eq!(routed.noted, found[1..=1]);
        assert_eq!(routed.appeared, [found[0].clone(), found[2].clone()]);
        // The task that holds the file fixes it, though it wrote nothing yet.
        let routed = route(
            &found,
            &Routing {
                holds: holding("market"),
                ..there.clone()
            },
        );
        assert_eq!(routed.mine, found[0..=0]);
        // One a task to come will hold is left to it, and still keeps the
        // application from cooking.
        let routed = route(
            &found,
            &Routing {
                later: holding("market"),
                ..there
            },
        );
        assert_eq!(routed.noted, found);
        assert!(routed.appeared.is_empty() && routed.mine.is_empty());
    }

    // A check for an agent reads the applications' own files and the assets
    // folder alone: what an application names elsewhere in the project is a
    // problem, and nothing of it is told.
    #[test]
    fn a_check_tells_nothing_of_a_file_an_agent_may_not_see() {
        let tree = TempTree::new();
        for (line, file) in [
            (
                "[\"Include\",{\"path\":\"src/data.jsonl\"}]",
                "src/data.jsonl",
            ),
            (
                "[\"Include\",{\"path\":\"assets/.kept/data.jsonl\"}]",
                "assets/.kept/data.jsonl",
            ),
            ("[\"StoryImport\",{\"source\":\"notes.md\"}]", "notes.md"),
        ] {
            let app = format!("[\"AppConfig\",{{\"name\":\"arena\"}}]\n{line}\n");
            tree.write("app.jsonl", &app);
            tree.write(file, "[\"SECRET_MARK\",{}]\n");
            let checked = check(&layout(tree.path()));
            let said: Vec<String> = checked
                .problems
                .iter()
                .map(|p| p.diagnostic.to_string())
                .collect();
            assert!(
                said.iter().any(|p| p.contains("may be used here")),
                "{file}: {said:?}"
            );
            assert!(
                said.iter().all(|p| !p.contains("SECRET_MARK")),
                "{file}: {said:?}"
            );
            // The same file is read where a person's own check reads it.
            let root = crate::project::root_of(tree.path());
            let own = validate(&tree.path().join("app.jsonl"), Some(&root)).unwrap();
            let own = format!("{:?}", own.unwrap_err());
            assert!(
                own.contains("SECRET_MARK") || file == "notes.md",
                "{file}: {own}"
            );
        }
    }

    #[test]
    fn a_clean_task_waits_while_another_holds_problems_and_is_not_cooked() {
        let tree = TempTree::new();
        let app = format!("{APP}[\"Include\",{{\"path\":\"assets/areas/lamps/lamps.jsonl\"}}]\n");
        tree.write("app.jsonl", &app);
        tree.write(
            INDEX,
            "[\"Prop\",{\"$id\":\"market.stall\",\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        tree.write("assets/areas/lamps/lamps.jsonl", "[\"NoSuchType\",{}]\n");
        let cooked = Cell::new(0);
        let cook = |_: &Path| {
            cooked.set(cooked.get() + 1);
            Ok(())
        };
        let (verdict, routed) = judge(&tree, &market(), &[], &[lamps()], &cook);
        assert_eq!(verdict, Verdict::Wait("7.2".into()), "{routed:?}");
        assert_eq!(cooked.get(), 0);
        // A problem there before the task began is old, wherever it is, so
        // it never makes the task wait.
        let before = check(&layout(tree.path())).known().problems;
        let (verdict, routed) = judge(&tree, &market(), &before, &[lamps()], &cook);
        assert_eq!(verdict, Verdict::Clean, "{routed:?}");
        assert_eq!(routed.noted.len(), 1);
        assert_eq!(cooked.get(), 0);
    }

    #[test]
    fn a_cook_error_naming_another_tasks_id_is_that_ones() {
        let others = [lamps()];
        let named = |e: &str| {
            others
                .iter()
                .find(|o| names(&o.claim, e))
                .map(|o| o.id.clone())
        };
        assert_eq!(named("mesh for 'lamps.post' not found"), Some("7.2".into()));
        assert_eq!(named("streetlamps.post is missing"), None, "a longer name");
        assert_eq!(named("market.stall is missing"), None);
        let quoted = "Shader 'market.neon': compiling 'f':\nneon.hlsl:3:1: error: lamps.x";
        assert_eq!(named(quoted), None, "a shader's own line names no id");
    }

    // Two of the same problem where one was before: one is new.
    #[test]
    fn old_problems_are_counted_off_one_by_one() {
        let found = [problem(None, 0, "twice"), problem(None, 0, "twice")];
        let before = [problem(None, 0, "twice")];
        let routed = route(&found, &routing(&market(), &before, &[]));
        assert_eq!(routed.noted.len(), 1);
        assert_eq!(routed.mine.len(), 1);
    }

    #[test]
    fn the_check_names_each_problem_by_its_file_and_area_ids_by_their_prefix() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\",\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        let checked = check(&layout(tree.path()));
        assert_eq!((checked.files, checked.problems), (2, Vec::new()));
        assert_eq!(
            checked.used,
            BTreeSet::from(["app.jsonl".to_string(), INDEX.to_string()])
        );
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"stall\",\"mesh\":\"cone\",\"material\":\"warm\"}]\n",
        );
        let checked = check(&layout(tree.path()));
        assert!(!checked.problems.is_empty());
        for p in &checked.problems {
            assert_eq!(
                p.file.as_deref(),
                Some("assets/areas/market/market.jsonl"),
                "{p:?}"
            );
            assert_eq!(p.line, Some(1), "{p:?}");
        }
        assert!(
            checked
                .problems
                .iter()
                .any(|p| p.diagnostic.message().contains("must start with 'market.'"))
        );
    }

    // A shader's error says where it is under its first line, and what the
    // cook printed before its error is left out.
    #[test]
    fn a_cooks_error_is_kept_whole() {
        let stderr = "Building app.jsonl\nError: not this\nFailed after 1ms\n\
                      Error: Shader 'market.neon': compiling 'f':\n\
                      assets/areas/market/neon.hlsl:3:12: error: undeclared 'glow'\n    glow;\n";
        assert_eq!(
            reason(stderr).unwrap(),
            "Shader 'market.neon': compiling 'f':\n\
             assets/areas/market/neon.hlsl:3:12: error: undeclared 'glow'\n    glow;"
        );
        assert_eq!(reason("Failed after 1ms\nan Error: inside a line\n"), None);
    }

    #[test]
    fn a_long_error_ends_at_a_line_and_says_so() {
        let long = format!("Error: first\n{}", "a line\n".repeat(REASON));
        let kept = reason(&long).unwrap();
        assert!(kept.starts_with("first\na line\n"));
        assert!(kept.ends_with("\na line\n(the rest is left out)"));
        assert!(kept.len() < REASON + 50);
        let one = reason(&format!("Error: {}", "x".repeat(2 * REASON))).unwrap();
        assert!(one.starts_with("xxx") && one.len() < REASON + 50);
    }

    #[test]
    fn the_cook_runs_only_once_nothing_is_left_to_fix() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\",\"mesh\":\"cone\"}]\n",
        );
        let cooked = Cell::new(0);
        let cook = |_: &Path| {
            cooked.set(cooked.get() + 1);
            Ok(())
        };
        let (verdict, _) = judge(&tree, &market(), &[], &[], &cook);
        assert!(
            matches!(verdict, Verdict::Fix(ref p) if p.contains("cone")),
            "{verdict:?}"
        );
        assert_eq!(cooked.get(), 0);
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\",\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        assert_eq!(
            judge(&tree, &market(), &[], &[], &cook),
            (Verdict::Clean, Routed::default())
        );
        assert_eq!(cooked.get(), 1);
        let failing = |_: &Path| Err(CookFailed::Broken("no texture".to_string()));
        assert_eq!(
            judge(&tree, &market(), &[], &[], &failing).0,
            Verdict::Fix("The cook failed: no texture".to_string())
        );
        let ended = |_: &Path| Err(CookFailed::Ended("arena: it took longer".to_string()));
        assert_eq!(
            judge(&tree, &market(), &[], &[], &ended).0,
            Verdict::Fail("the cook was ended: arena: it took longer".to_string())
        );
    }

    // A problem the user leaves in a file the run did not write is noted, and
    // the run is not sent to fix it; nothing cooks while it is there.
    #[test]
    fn a_problem_the_run_did_not_make_is_noted_and_not_cooked_over() {
        let tree = TempTree::new();
        let app = format!("{APP}[\"Include\",{{\"path\":\"assets/scenes/mine.jsonl\"}}]\n");
        tree.write("app.jsonl", app);
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"Prop\",{\"$id\":\"market.stall\",\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        tree.write(
            "assets/scenes/mine.jsonl",
            "[\"Prop\",{\"mesh\":\"cone\"}]\n",
        );
        let cook =
            |_: &Path| -> Result<(), CookFailed> { panic!("nothing cooks over a broken project") };
        let (verdict, routed) = judge(&tree, &market(), &[], &[], &cook);
        assert_eq!(verdict, Verdict::Clean);
        assert_eq!(routed.appeared.len(), 1, "{routed:?}");
        let shown = listed(&routed.appeared);
        assert!(
            shown[0].starts_with("assets/scenes/mine.jsonl:1: "),
            "{shown:?}"
        );
    }

    // The areas of an application that is gone, one of which declared what the
    // other reads, are named in one line and cooked past, until a task writes
    // in one.
    #[test]
    fn files_no_application_uses_are_named_and_keep_nothing_from_cooking() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write(INDEX, "");
        tree.write(
            "assets/areas/car/car.jsonl",
            "[\"Variables\",{\"$id\":\"car.vars\",\"vars\":[{\"name\":\"phase\",\"value\":{\"float\":0.0}}]}]\n",
        );
        let coin = "[\"Behavior\",{\"do\":[{\"if\":{\"cond\":{\"eq\":[{\"var\":\"phase\"},{\"float\":0.0}]}}}]}]\n";
        tree.write("assets/areas/coins/coins.jsonl", coin);
        tree.write(
            "assets/areas/coins/spare.jsonl",
            "[\"Prop\",{\"$id\":\"stray\"}]\n",
        );
        let before = check(&layout(tree.path())).known().problems;
        assert!(!before.is_empty());
        let cooked = Cell::new(0);
        let cook = |_: &Path| {
            cooked.set(cooked.get() + 1);
            Ok(())
        };
        let (verdict, routed) = judge(&tree, &market(), &before, &[], &cook);
        assert_eq!(verdict, Verdict::Clean);
        assert_eq!(cooked.get(), 1);
        let left = Routed {
            unused: vec![
                "assets/areas/car".to_string(),
                "assets/areas/coins".to_string(),
            ],
            ..Routed::default()
        };
        assert_eq!(routed, left);
        // Written in, its problems count again, the old one too: they are the
        // task's, and keep the application from cooking.
        let coins = "assets/areas/coins/coins.jsonl".to_string();
        let wrote = BTreeSet::from([coins.clone()]);
        let (verdict, routed) = judge(&tree, &wrote, &before, &[], &cook);
        assert!(matches!(verdict, Verdict::Fix(_)), "{routed:?}");
        assert_eq!((routed.mine.len(), cooked.get()), (1, 1), "{routed:?}");
        tree.write(&coins, format!("{coin}[\"NoSuchType\",{{}}]\n"));
        let (verdict, routed) = judge(&tree, &wrote, &before, &[], &cook);
        assert!(matches!(verdict, Verdict::Fix(_)), "{routed:?}");
        assert_eq!(cooked.get(), 1);
        // While another task holds it, it is that one's to include.
        let other = Other {
            claim: Claim {
                areas: BTreeSet::from(["assets/areas/coins".to_string()]),
                files: BTreeSet::new(),
            },
            ..lamps()
        };
        let (verdict, routed) = judge(&tree, &market(), &before, &[other], &cook);
        assert_eq!(verdict, Verdict::Clean, "{routed:?}");
        assert_eq!(routed.unused, ["assets/areas/car"]);
    }

    // Whether the task's change is in the application's file or in one it
    // includes, the file it takes out is told, and its own is not.
    #[test]
    fn a_file_the_task_took_out_of_the_application_is_told() {
        let tree = TempTree::new();
        let stalls = "assets/areas/market/stalls.jsonl";
        let lamps_file = "assets/areas/lamps/lamps.jsonl";
        let include = |path: &str| format!("[\"Include\",{{\"path\":\"{path}\"}}]\n");
        let prop = |id: &str| {
            format!("[\"Prop\",{{\"$id\":\"{id}\",\"mesh\":\"cube\",\"material\":\"warm\"}}]\n")
        };
        tree.write("app.jsonl", format!("{APP}{}", include(lamps_file)));
        tree.write(INDEX, include(stalls));
        tree.write(stalls, prop("market.stall"));
        tree.write(lamps_file, prop("lamps.post"));
        let before = check(&layout(tree.path())).known();
        let wrote = |files: &[&str]| Routing {
            wrote: files.iter().map(ToString::to_string).collect(),
            before: before.clone(),
            ..Routing::default()
        };
        let cook = |_: &Path| Ok(());
        tree.write(INDEX, "");
        let (verdict, routed) = verify(&layout(tree.path()), &wrote(&[INDEX]), &cook);
        assert_eq!(verdict, Verdict::Clean, "{routed:?}");
        assert_eq!(routed.dropped, [stalls]);
        let (_, routed) = verify(&layout(tree.path()), &wrote(&[INDEX, stalls]), &cook);
        assert_eq!(routed.dropped, [""; 0], "its own");
        tree.write(INDEX, include(stalls));
        tree.write("app.jsonl", APP);
        let (_, routed) = verify(&layout(tree.path()), &wrote(&["app.jsonl"]), &cook);
        assert_eq!(routed.dropped, [lamps_file]);
        let held = Routing {
            others: vec![lamps()],
            ..wrote(&["app.jsonl"])
        };
        let (_, routed) = verify(&layout(tree.path()), &held, &cook);
        assert_eq!(routed.dropped, [""; 0], "the running task's to include");
    }

    // What an earlier task of the prompt left out of the application is still
    // the prompt's, so a later task that breaks it hears of it.
    #[test]
    fn a_problem_in_an_unused_file_an_earlier_task_wrote_is_noted() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write(INDEX, "");
        let extra = "assets/areas/market/extra.jsonl";
        tree.write(extra, "[\"Prop\",{\"mesh\":\"cone\"}]\n");
        let routing = Routing {
            wrote: BTreeSet::from(["app.jsonl".to_string()]),
            earlier: BTreeSet::from([extra.to_string()]),
            ..Routing::default()
        };
        let cook = |_: &Path| -> Result<(), CookFailed> { panic!("a problem is left") };
        let (_, routed) = verify(&layout(tree.path()), &routing, &cook);
        assert_eq!(routed.appeared.len(), 1, "{routed:?}");
    }

    // A `cn` that cooks forever and starts a ticker of its own, which counts
    // into `tick` in the tree for as long as it lives.
    #[cfg(unix)]
    fn endless(tree: &TempTree) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;
        tree.write("app.jsonl", APP);
        tree.write(
            "cn",
            format!(
                "#!/bin/sh\n(i=0; while :; do i=$((i+1)); echo $i > '{}'; sleep 0.02; done) &\n\
                 wait\n",
                tree.join("tick").display()
            ),
        );
        let cn = tree.join("cn");
        std::fs::set_permissions(&cn, std::fs::Permissions::from_mode(0o755)).unwrap();
        cn
    }

    // Whether what the `endless` cook started has stopped counting, judged by
    // its count, not by whether its process is gone, which waits on whoever
    // adopted it to reap it.
    #[cfg(unix)]
    fn stopped_ticking(tree: &TempTree) -> bool {
        let tick = || std::fs::read_to_string(tree.join("tick")).unwrap_or_default();
        let first = tick();
        std::thread::sleep(Duration::from_millis(300));
        tree.join("tick").exists() && tick() == first
    }

    #[cfg(unix)]
    #[test]
    fn a_cook_is_ended_with_what_it_started_when_the_run_stops() {
        let tree = TempTree::new();
        let cn = endless(&tree);
        let stop = AtomicBool::new(false);
        let started = Instant::now();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !tree.join("tick").exists() {
                    std::thread::sleep(Duration::from_millis(20));
                }
                stop.store(true, Ordering::Relaxed);
            });
            let failed = cook(&cn, tree.path(), &stop, &Cooking::default()).unwrap_err();
            assert!(
                matches!(&failed, CookFailed::Ended(why) if why.ends_with("it was stopped")),
                "{failed:?}"
            );
        });
        assert!(started.elapsed() < Duration::from_secs(10));
        assert!(
            stopped_ticking(&tree),
            "what the cook started was ended with it"
        );
    }

    #[cfg(unix)]
    #[test]
    fn the_server_ending_ends_the_cook_and_what_it_started() {
        let tree = TempTree::new();
        let cn = endless(&tree);
        let (stop, cooking) = (AtomicBool::new(false), Cooking::default());
        std::thread::scope(|scope| {
            let cooked = scope.spawn(|| cook(&cn, tree.path(), &stop, &cooking));
            while std::fs::read_to_string(tree.join("tick")).is_err() {
                std::thread::sleep(Duration::from_millis(20));
            }
            cooking.end();
            assert!(cooked.join().unwrap().is_err());
        });
        assert!(
            stopped_ticking(&tree),
            "what the cook started was ended with it"
        );
    }

    #[test]
    fn a_problem_that_was_there_before_is_noted_and_not_cooked_over() {
        let tree = TempTree::new();
        tree.write(
            "app.jsonl",
            format!("{APP}[\"Prop\",{{\"mesh\":\"cone\"}}]\n"),
        );
        tree.write("assets/areas/market/market.jsonl", "");
        let before = check(&layout(tree.path())).known().problems;
        assert!(!before.is_empty());
        let cook =
            |_: &Path| -> Result<(), CookFailed> { panic!("nothing cooks over a broken project") };
        let (verdict, routed) = judge(&tree, &market(), &before, &[], &cook);
        assert_eq!(verdict, Verdict::Clean);
        assert_eq!(routed.noted.len(), before.len());
    }
}
