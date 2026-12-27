//! Claims: what each live task may write, held whole and by one task at a
//! time. A task holds areas, and loose files outside them such as the
//! application's own file. Its claim is granted all or nothing, refused at
//! once when another live task holds any of it, and let go when its run ends.

use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use super::area;
use super::lock;
use super::provider::{in_project, project_path};
use super::scope::{FOLDS_CASE, Scope};
use super::writes::Writes;
use crate::authoring::named;
use crate::command::App;
use crate::project::Layout;

/// What one task holds.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::api) struct Claim {
    /// Its areas, each by its folder, as the project names it.
    pub(super) areas: BTreeSet<String>,
    /// Its loose files, as the project names them.
    pub(super) files: BTreeSet<String>,
}

impl Claim {
    /// Whether it holds the project's file at `path`, which on a system whose
    /// file names ignore case is matched so too.
    pub(super) fn covers(&self, path: &str) -> bool {
        self.files.iter().any(|held| same(held, path))
            || self.areas.iter().any(|area| {
                path.split_at_checked(area.len())
                    .is_some_and(|(top, rest)| {
                        same(top, area) && rest.starts_with('/') && rest.len() > 1
                    })
            })
    }

    /// What it holds, as other agents are told of it.
    pub(super) fn parts(&self) -> Vec<String> {
        self.areas.iter().chain(&self.files).cloned().collect()
    }

    /// The first area or file it shares with `other`, files matched as the
    /// system matches file names.
    fn shared(&self, other: &Self) -> Option<String> {
        let mut areas = self.areas.intersection(&other.areas);
        let mut files = self
            .files
            .iter()
            .filter(|file| other.files.iter().any(|theirs| same(file, theirs)));
        areas.next().or_else(|| files.next()).cloned()
    }

    pub(super) fn take(&mut self, other: Self) {
        self.areas.extend(other.areas);
        self.files.extend(other.files);
    }
}

// Whether `a` and `b` are one path to the system.
fn same(a: &str, b: &str) -> bool {
    if FOLDS_CASE {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

/// What a task asks to hold, in one call.
#[derive(Clone, Debug, Default, Deserialize)]
pub(in crate::api) struct Ask {
    /// Areas to make.
    #[serde(default)]
    pub(super) new_areas: Vec<String>,
    /// Areas there already.
    #[serde(default)]
    pub(super) areas: Vec<String>,
    /// Loose files, made or there already.
    #[serde(default)]
    pub(super) files: Vec<String>,
}

impl Ask {
    /// The areas and files it names in the project at `at`, each area by its
    /// folder, as the project names them, folded to lowercase where file names
    /// ignore case.
    pub(super) fn parts(&self, at: &Layout) -> BTreeSet<String> {
        let fold = |part: String| {
            if FOLDS_CASE {
                part.to_ascii_lowercase()
            } else {
                part
            }
        };
        self.new_areas
            .iter()
            .chain(&self.areas)
            .map(|name| area::folder_of(at, name))
            .chain(
                self.files
                    .iter()
                    .map(|f| project_file(f).unwrap_or_else(|| f.clone())),
            )
            .map(fold)
            .collect()
    }
}

/// A claim granted: all the task now holds, and the files the server wrote to
/// make its new areas and to start a new project's application, which are the
/// run's changes.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Granted {
    pub(super) claim: Claim,
    pub(super) wrote: Vec<String>,
    /// Whether it started the application of a new project.
    pub(super) started: bool,
}

// One live task's claim in one project.
struct Held {
    folder: PathBuf,
    run: String,
    claim: Claim,
}

/// The claims of every live task.
#[derive(Default)]
pub(super) struct Claims(Mutex<Vec<Held>>);

impl Claims {
    /// Grant `ask` to the task of run `run` in the project of `scope`, which
    /// its agents may write within, all or nothing, and make its new areas, and
    /// the application of a project that has none yet, by `writes`. New areas join the
    /// application in the file `app`, which the prompt is about, or the
    /// project's only one.
    ///
    /// # Errors
    ///
    /// Why nothing was granted: a name or path it may not hold, an area that is
    /// or is not there already, or another live task holding part of it or,
    /// for a new area, the application's file.
    pub(super) fn grant(
        &self,
        app: Option<&str>,
        run: &str,
        ask: &Ask,
        scope: &Scope,
        writes: &mut Writes,
    ) -> Result<Granted, String> {
        let at = scope.layout();
        let folder = at.root();
        let wanted = wanted(ask, scope)?;
        // The walk that finds the application is made before the claims are
        // locked, and not at all when the ask neither joins nor starts it.
        let joins = !ask.new_areas.is_empty() || !area::has_app(folder);
        let found = joins.then(|| area::app_of(folder, app));
        let mut held = lock(&self.0);
        if let Some((other, shared)) = held
            .iter()
            .filter(|h| h.folder == folder && h.run != run)
            .find_map(|h| Some((&h.run, wanted.shared(&h.claim)?)))
        {
            return Err(format!(
                "{shared} is held by the task of run {other}; claim something else, or ask the user"
            ));
        }
        let (wrote, started) = match found {
            Some(found) => {
                let join = Join {
                    held: &held,
                    at,
                    chosen: app,
                    run,
                    new: &ask.new_areas,
                };
                join.make(found, writes)?
            }
            None => (Vec::new(), false),
        };
        let claim = if let Some(h) = held.iter_mut().find(|h| h.run == run) {
            h.claim.take(wanted);
            h.claim.clone()
        } else {
            held.push(Held {
                folder: folder.to_path_buf(),
                run: run.to_string(),
                claim: wanted.clone(),
            });
            wanted
        };
        Ok(Granted {
            claim,
            wrote,
            started,
        })
    }

    /// Let go of what task `task` holds.
    pub(super) fn release(&self, task: &str) {
        lock(&self.0).retain(|h| h.run != task);
    }

    /// Let go of what every task of prompt `prompt` holds, its tasks being
    /// numbered `PROMPT.N`.
    pub(super) fn release_prompt(&self, prompt: &str) {
        lock(&self.0).retain(|h| {
            h.run
                .strip_prefix(prompt)
                .is_none_or(|rest| !rest.is_empty() && !rest.starts_with('.'))
        });
    }

    /// What run `run`'s task holds.
    #[cfg(test)]
    pub(super) fn held(&self, run: &str) -> Claim {
        lock(&self.0)
            .iter()
            .find(|h| h.run == run)
            .map_or_else(Claim::default, |h| h.claim.clone())
    }
}

// New areas to make for run `run` and join to the application of the project at
// `at`, `chosen` or its only one, while others hold `held`.
struct Join<'a> {
    held: &'a [Held],
    at: &'a Layout,
    chosen: Option<&'a str>,
    run: &'a str,
    new: &'a [String],
}

impl Join<'_> {
    // Make them, the application found as `app`, and start the application of a
    // new project: the files written, and whether it started one.
    fn make(
        self,
        app: Result<Option<App>, String>,
        writes: &mut Writes,
    ) -> Result<(Vec<String>, bool), String> {
        let Self { at, run, new, .. } = self;
        let folder = at.root();
        // A project with no application is looked at again now that no other
        // task can be starting it.
        let app = match app {
            Ok(None) => area::app_of(folder, self.chosen),
            found => found,
        };
        if new.is_empty() && !matches!(app, Ok(None)) {
            return Ok((Vec::new(), false));
        }
        let (app, starts) = match app? {
            Some(app) => (app.path, false),
            None => (area::app_file(folder, self.chosen)?, true),
        };
        // A new area joins the application's file, which no other task may be
        // writing meanwhile.
        let name = named(folder, &app);
        if let Some(other) = self
            .held
            .iter()
            .find(|h| h.folder == folder && h.run != run && h.claim.covers(&name))
        {
            return Err(format!(
                "{name} is held by the task of run {}, so a new area cannot join it yet; \
                 claim it once that task ends, or ask the user",
                other.run
            ));
        }
        area::may_join(at, &app, new)?;
        // The first task of a new project starts its application.
        if starts {
            area::start(folder, writes, run)?;
        }
        let mut wrote = area::create(at, &app, new, writes, run)?;
        if !wrote.contains(&name) {
            wrote.push(name);
        }
        Ok((wrote, starts))
    }
}

/// Whether the agent may write the file at `path`, whose task holds `claim` and
/// may write within `scope`: that file as the project names it, or why it may
/// not. Only one the claim holds may be written.
pub(super) fn writable(path: &str, claim: &Claim, scope: &Scope) -> Result<String, String> {
    // The agent names every file in full; a relative name would be judged by
    // where the server runs, not where the write lands.
    if !Path::new(path).is_absolute() {
        return Err(format!("{path} is not a full path; name the file in full"));
    }
    let path = project_path(path, scope.layout().root());
    if !in_project(Path::new(&path)) {
        return Err(format!("{path} is outside the project"));
    }
    if !scope.allows(&path) {
        return Err(scope.unwritable(&path));
    }
    if claim.covers(&path) {
        return Ok(path);
    }
    let holding = if claim == &Claim::default() {
        "you hold nothing yet".to_string()
    } else {
        let areas: Vec<String> = claim.areas.iter().map(|area| format!("{area}/")).collect();
        let held: Vec<&str> = areas
            .iter()
            .map(String::as_str)
            .chain(claim.files.iter().map(String::as_str))
            .collect();
        format!("you hold {}", held.join(", "))
    };
    Err(format!(
        "{path} is outside your claim ({holding}); call the claim tool for it first"
    ))
}

// `file` as the project names it: `/` between its parts, no `.` parts, and
// none that climb out of the project or start at a root.
fn project_file(file: &str) -> Option<String> {
    let mut parts = Vec::new();
    for part in Path::new(&file.replace('\\', "/")).components() {
        match part {
            Component::Normal(part) => parts.push(part.to_str()?.to_string()),
            Component::CurDir => {}
            _ => return None,
        }
    }
    (!parts.is_empty()).then(|| parts.join("/"))
}

/// `ask` as a claim, once each part of it may be held in the project of `scope`.
///
/// # Errors
///
/// Why a part of it may not be held, or that it names nothing.
pub(super) fn wanted(ask: &Ask, scope: &Scope) -> Result<Claim, String> {
    let at = scope.layout();
    let mut claim = Claim::default();
    for (name, new) in ask
        .new_areas
        .iter()
        .map(|n| (n, true))
        .chain(ask.areas.iter().map(|n| (n, false)))
    {
        if !area::valid_name(name) {
            return Err(format!(
                "'{name}' cannot name an area: use lowercase letters, digits and dashes, \
                 starting with a letter, at most 32"
            ));
        }
        if new && !area::is_free(at, name) {
            return Err(format!(
                "area {name} is there already; claim it under `areas`"
            ));
        }
        if !new && !area::exists(at, name) {
            return Err(format!(
                "there is no area {name}; claim it under `new_areas` to make it"
            ));
        }
        if !claim.areas.insert(area::folder_of(at, name)) {
            return Err(format!("area {name} is named twice"));
        }
    }
    for asked in &ask.files {
        let file =
            project_file(asked).ok_or_else(|| format!("{asked} is not a file in the project"))?;
        if area::in_areas(at, &file).is_some() {
            return Err(format!(
                "{file} is in {}/; claim its area instead",
                area::areas_in(at)
            ));
        }
        if !scope.allows(&file) {
            return Err(scope.unwritable(&file));
        }
        claim.files.insert(file);
    }
    if claim == Claim::default() {
        return Err("the claim names nothing".to_string());
    }
    Ok(claim)
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::agent::scope::tests::scope;
    use crate::api::agent::writes::tests::writes;

    const APP: &str = "[\"AppConfig\",{\"name\":\"arena\"}]\n";

    fn ask(new_areas: &[&str], areas: &[&str], files: &[&str]) -> Ask {
        let list = |names: &[&str]| names.iter().map(|n| (*n).to_string()).collect();
        Ask {
            new_areas: list(new_areas),
            areas: list(areas),
            files: list(files),
        }
    }

    fn project() -> TempTree {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write("assets/areas/hall/hall.jsonl", "");
        tree
    }

    #[test]
    fn a_claim_covers_its_areas_and_its_files() {
        let claim = Claim {
            areas: BTreeSet::from(["assets/areas/market".to_string()]),
            files: BTreeSet::from(["app.jsonl".to_string()]),
        };
        assert!(claim.covers("assets/areas/market/market.jsonl"));
        assert!(claim.covers("assets/areas/market/stalls/a.jsonl"));
        assert!(claim.covers("app.jsonl"));
        assert!(!claim.covers("assets/areas/hall/hall.jsonl"));
        assert!(!claim.covers("assets/areas/market"));
        assert!(!claim.covers("assets/areas/market-2/a.jsonl"));
        assert!(!claim.covers("assets/scenes/app.jsonl"));
    }

    #[test]
    fn a_claim_is_granted_whole_and_makes_its_new_areas() {
        let tree = project();
        let claims = Claims::default();
        let granted = claims
            .grant(
                None,
                "1",
                &ask(&["market"], &["hall"], &["app.jsonl"]),
                &scope(tree.path()),
                &mut writes(tree.path()),
            )
            .unwrap();
        assert_eq!(
            granted.wrote,
            ["assets/areas/market/market.jsonl", "app.jsonl"]
        );
        assert!(granted.claim.covers("assets/areas/hall/x.jsonl"));
        assert_eq!(claims.held("1"), granted.claim);
        // A second call adds to what is held.
        let more = claims
            .grant(
                None,
                "1",
                &ask(&["lamps"], &[], &[]),
                &scope(tree.path()),
                &mut writes(tree.path()),
            )
            .unwrap();
        assert!(
            more.claim.covers("assets/areas/hall/x.jsonl")
                && more.claim.covers("assets/areas/lamps/l.jsonl")
        );
    }

    #[test]
    fn the_first_claim_in_a_new_project_starts_its_application() {
        let claims = Claims::default();
        let tree = TempTree::new();
        tree.write("garden/notes.txt", "");
        let root = tree.join("garden");
        let scope = scope(&root);
        let grant = |run: &str, ask: &Ask| claims.grant(None, run, ask, &scope, &mut writes(&root));
        let granted = grant("1", &ask(&["market"], &[], &[])).unwrap();
        assert_eq!(
            granted.wrote,
            ["assets/areas/market/market.jsonl", "garden.jsonl"]
        );
        let app = std::fs::read_to_string(root.join("garden.jsonl")).unwrap();
        let lines: Vec<&str> = app.lines().collect();
        assert!(lines[0].starts_with("[\"AppConfig\""), "{app}");
        assert_eq!(
            lines[1..],
            [r#"["Include",{"path":"assets/areas/market/market.jsonl"}]"#]
        );
        assert!(granted.started);
        // The next one joins it.
        let joined = grant("2", &ask(&["lamps"], &[], &[])).unwrap();
        assert!(!joined.started);
        let app = std::fs::read_to_string(root.join("garden.jsonl")).unwrap();
        assert_eq!(app.matches("AppConfig").count(), 1, "{app}");
        // A task on a file of its own finds it started too.
        std::fs::remove_dir_all(&root).unwrap();
        std::fs::create_dir(&root).unwrap();
        let granted = Claims::default()
            .grant(
                None,
                "1",
                &ask(&[], &[], &["assets/sky.jsonl"]),
                &scope,
                &mut writes(&root),
            )
            .unwrap();
        assert_eq!(granted.wrote, ["garden.jsonl"]);
        assert!(area::has_app(&root));
    }

    #[test]
    fn a_claim_with_one_bad_part_grants_nothing() {
        let tree = project();
        let claims = Claims::default();
        for (bad, why) in [
            (ask(&["market"], &["nowhere"], &[]), "no area nowhere"),
            (ask(&["hall"], &[], &[]), "there already"),
            (ask(&["Market"], &[], &[]), "cannot name an area"),
            (
                ask(&["market"], &[], &["notes.txt"]),
                "not a file an agent may write",
            ),
            (
                ask(&[], &[], &["assets/areas/hall/hall.jsonl"]),
                "claim its area",
            ),
            (
                ask(&[], &[], &["./assets/areas/hall/x.jsonl"]),
                "claim its area",
            ),
            (
                ask(&[], &[], &["../app.jsonl"]),
                "not a file in the project",
            ),
            (ask(&[], &[], &["/app.jsonl"]), "not a file in the project"),
            (ask(&["market", "market"], &[], &[]), "named twice"),
            (ask(&[], &[], &[]), "names nothing"),
        ] {
            let refused = claims
                .grant(
                    None,
                    "1",
                    &bad,
                    &scope(tree.path()),
                    &mut writes(tree.path()),
                )
                .unwrap_err();
            assert!(refused.contains(why), "{refused}");
        }
        assert_eq!(claims.held("1"), Claim::default());
        assert!(!tree.join("assets/areas/market").exists());
    }

    #[test]
    fn a_new_area_waits_while_another_task_holds_the_applications_file() {
        let tree = project();
        let claims = Claims::default();
        let scope = scope(tree.path());
        claims
            .grant(
                None,
                "7.1",
                &ask(&[], &[], &["app.jsonl"]),
                &scope,
                &mut writes(tree.path()),
            )
            .unwrap();
        let refused = claims
            .grant(
                None,
                "7.2",
                &ask(&["market"], &[], &[]),
                &scope,
                &mut writes(tree.path()),
            )
            .unwrap_err();
        assert!(
            refused.starts_with("app.jsonl is held by the task of run 7.1"),
            "{refused}"
        );
        assert!(!tree.join("assets/areas/market").exists());
        claims.release("7.1");
        claims
            .grant(
                None,
                "7.2",
                &ask(&["market"], &[], &[]),
                &scope,
                &mut writes(tree.path()),
            )
            .unwrap();
    }

    #[test]
    fn a_claimed_file_is_held_as_the_project_names_it() {
        let tree = project();
        let granted = Claims::default()
            .grant(
                None,
                "1",
                &ask(&[], &[], &["./assets//scenes/hall.jsonl"]),
                &scope(tree.path()),
                &mut writes(tree.path()),
            )
            .unwrap();
        assert_eq!(
            granted.claim.files,
            BTreeSet::from(["assets/scenes/hall.jsonl".to_string()])
        );
        assert!(granted.claim.covers("assets/scenes/hall.jsonl"));
        assert_eq!(granted.claim.covers("assets/Scenes/Hall.jsonl"), FOLDS_CASE);
    }

    #[test]
    fn a_clash_is_refused_naming_the_holder_until_it_lets_go() {
        let tree = project();
        let claims = Claims::default();
        let scope = scope(tree.path());
        claims
            .grant(
                None,
                "1",
                &ask(&[], &["hall"], &["app.jsonl"]),
                &scope,
                &mut writes(tree.path()),
            )
            .unwrap();
        let refused = claims
            .grant(
                None,
                "2",
                &ask(&["market"], &["hall"], &[]),
                &scope,
                &mut writes(tree.path()),
            )
            .unwrap_err();
        assert!(
            refused.contains("assets/areas/hall is held by the task of run 1"),
            "{refused}"
        );
        assert!(!tree.join("assets/areas/market").exists());
        let refused = claims
            .grant(
                None,
                "2",
                &ask(&[], &[], &["app.jsonl"]),
                &scope,
                &mut writes(tree.path()),
            )
            .unwrap_err();
        assert!(refused.contains("app.jsonl is held"), "{refused}");
        let folded = claims.grant(
            None,
            "2",
            &ask(&[], &[], &["App.jsonl"]),
            &scope,
            &mut writes(tree.path()),
        );
        // In another case it is not the application's own file, whether or not
        // the file system folds case.
        let folded = folded.unwrap_err();
        assert!(folded.contains("not a file an agent may write"), "{folded}");
        // Another project's claims never clash.
        let other = project();
        claims
            .grant(
                None,
                "3",
                &ask(&[], &["hall"], &[]),
                &self::scope(other.path()),
                &mut writes(other.path()),
            )
            .unwrap();
        claims.release("1");
        assert_eq!(claims.held("1"), Claim::default());
        claims
            .grant(
                None,
                "2",
                &ask(&[], &["hall"], &[]),
                &scope,
                &mut writes(tree.path()),
            )
            .unwrap();
    }

    #[test]
    fn a_write_is_allowed_only_where_the_claim_holds_it() {
        let tree = project();
        let folder = tree.path().canonicalize().unwrap();
        let scope = scope(tree.path());
        let full = |path: &str| folder.join(path).to_string_lossy().into_owned();
        let claim = Claim {
            areas: BTreeSet::from(["assets/areas/market".to_string()]),
            files: BTreeSet::from(["app.jsonl".to_string()]),
        };
        let write = |path: &str| writable(&full(path), &claim, &scope);
        let index = "assets/areas/market/market.jsonl";
        assert_eq!(write(index).as_deref(), Ok(index));
        assert_eq!(write("app.jsonl").as_deref(), Ok("app.jsonl"));
        let refused = write("assets/areas/hall/hall.jsonl").unwrap_err();
        assert!(
            refused.contains("outside your claim (you hold assets/areas/market/, app.jsonl)"),
            "{refused}"
        );
        let refused = writable(&full("app.jsonl"), &Claim::default(), &scope).unwrap_err();
        assert!(refused.contains("you hold nothing yet"), "{refused}");
        for other in ["assets/areas/market/notes.txt", "new.jsonl", "src/main.rs"] {
            let refused = write(other).unwrap_err();
            assert!(
                refused.contains("not a file an agent may write"),
                "{refused}"
            );
        }
        let elsewhere = TempTree::new();
        for outside in [
            elsewhere.join("x.jsonl").to_string_lossy().into_owned(),
            full("../x.jsonl"),
        ] {
            let refused = writable(&outside, &claim, &scope).unwrap_err();
            assert!(refused.contains("outside the project"), "{refused}");
        }
        let refused = writable("app.jsonl", &claim, &scope).unwrap_err();
        assert!(refused.contains("not a full path"), "{refused}");
    }

    #[test]
    fn a_new_area_among_several_applications_joins_the_one_the_prompt_is_about() {
        let tree = TempTree::new();
        tree.write("a.jsonl", APP);
        let bench = "[\"AppConfig\",{\"name\":\"bench\"}]\n";
        tree.write("b.jsonl", bench);
        let claims = Claims::default();
        let scope = scope(tree.path());
        let grant = |app: Option<&str>| {
            let ask = ask(&["market"], &[], &[]);
            claims.grant(app, "1", &ask, &scope, &mut writes(tree.path()))
        };
        let refused = grant(None).unwrap_err();
        assert!(refused.contains("several applications"), "{refused}");
        let refused = grant(Some("c.jsonl")).unwrap_err();
        assert_eq!(refused, "no application is in c.jsonl");
        let granted = grant(Some("b.jsonl")).unwrap();
        assert_eq!(
            granted.wrote,
            ["assets/areas/market/market.jsonl", "b.jsonl"]
        );
        assert!(!granted.started);
        assert_eq!(std::fs::read_to_string(tree.join("a.jsonl")).unwrap(), APP);
        assert_eq!(
            std::fs::read_to_string(tree.join("b.jsonl")).unwrap(),
            format!("{bench}[\"Include\",{{\"path\":\"assets/areas/market/market.jsonl\"}}]\n")
        );
    }
}
