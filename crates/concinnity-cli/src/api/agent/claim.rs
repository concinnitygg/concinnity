//! Claims: what each live task may write, held whole and by one task at a
//! time. A task holds areas, and loose files outside them such as the
//! application's own file. Its claim is granted all or nothing, refused at
//! once when another live task holds any of it, and let go when its run ends.

use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use super::area::{self, AREAS};
use super::lock;
use super::provider::{Wants, in_project, project_path};
use super::scope::{FOLDS_CASE, Scope};
use crate::authoring::named;
use crate::command::App;

/// What one task holds.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::api) struct Claim {
    /// Its areas, by name.
    pub(super) areas: BTreeSet<String>,
    /// Its loose files, as the project names them.
    pub(super) files: BTreeSet<String>,
}

impl Claim {
    /// Whether it holds the project's file at `path`, which on a system whose
    /// file names ignore case is matched so too.
    pub(super) fn covers(&self, path: &str) -> bool {
        let file = |held: &String| {
            if FOLDS_CASE {
                held.eq_ignore_ascii_case(path)
            } else {
                held == path
            }
        };
        self.files.iter().any(file) || area::area_of(path).is_some_and(|a| self.areas.contains(&a))
    }

    /// What it holds, as other agents are told of it.
    pub(super) fn parts(&self) -> Vec<String> {
        self.areas
            .iter()
            .map(|area| format!("{AREAS}/{area}"))
            .chain(self.files.iter().cloned())
            .collect()
    }

    /// The first area or file it shares with `other`, files matched as the
    /// system matches file names.
    fn shared(&self, other: &Self) -> Option<String> {
        let same = |a: &String, b: &String| {
            if FOLDS_CASE {
                a.eq_ignore_ascii_case(b)
            } else {
                a == b
            }
        };
        self.areas
            .intersection(&other.areas)
            .map(|a| format!("{AREAS}/{a}"))
            .chain(
                self.files
                    .iter()
                    .filter(|file| other.files.iter().any(|theirs| same(file, theirs)))
                    .cloned(),
            )
            .next()
    }

    fn take(&mut self, other: Self) {
        self.areas.extend(other.areas);
        self.files.extend(other.files);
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
    /// The areas and files it names, each as `areas/NAME` or the file as the
    /// project names it, folded to lowercase where file names ignore case.
    pub(super) fn parts(&self) -> BTreeSet<String> {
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
            .map(|a| format!("{AREAS}/{a}"))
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
    /// Grant `ask` to the task of run `run` in the assets folder `folder` of
    /// the project at `project`, all or nothing, and make its new areas, and the application of a project that
    /// has none yet. New areas join the application in the file `app`, which
    /// the prompt is about, or the project's only one.
    ///
    /// # Errors
    ///
    /// Why nothing was granted: a name or path it may not hold, an area that is
    /// or is not there already, or another live task holding part of it or,
    /// for a new area, the application's file.
    pub(super) fn grant(
        &self,
        project: &Path,
        folder: &Path,
        app: Option<&str>,
        run: &str,
        ask: &Ask,
        scope: &Scope,
    ) -> Result<Granted, String> {
        let wanted = wanted(folder, ask, scope)?;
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
            Some(found) => join(&held, project, folder, app, run, &ask.new_areas, found)?,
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

// Make areas `new` for run `run` and join them to the project at `folder`'s
// application, `chosen` or its only one, found as `app`, starting the
// application of a new project:
// the files written, and whether it started one.
fn join(
    held: &[Held],
    project: &Path,
    folder: &Path,
    chosen: Option<&str>,
    run: &str,
    new: &[String],
    app: Result<Option<App>, String>,
) -> Result<(Vec<String>, bool), String> {
    // A project with no application is looked at again now that no other task
    // can be starting it.
    let app = match app {
        Ok(None) => area::app_of(folder, chosen),
        found => found,
    };
    if new.is_empty() && !matches!(app, Ok(None)) {
        return Ok((Vec::new(), false));
    }
    let app = app?;
    let starts = app.is_none();
    // A new area joins the application's file, which no other task may be
    // writing meanwhile.
    let app = match app {
        Some(app) => app.path,
        None => area::app_file(project, folder, chosen)?,
    };
    let name = named(folder, &app);
    if let Some(other) = held
        .iter()
        .find(|h| h.folder == folder && h.run != run && h.claim.covers(&name))
    {
        return Err(format!(
            "{name} is held by the task of run {}, so a new area cannot join it yet; \
             claim it once that task ends, or ask the user",
            other.run
        ));
    }
    // The first task of a new project starts its application.
    let started = starts.then(|| area::start(project, folder)).transpose()?;
    let app = started.as_ref().map_or(app, |new| folder.join(&new.file));
    let name = named(folder, &app);
    match area::create(folder, &app, new) {
        Ok(mut wrote) => {
            if !wrote.contains(&name) {
                wrote.push(name);
            }
            Ok((wrote, starts))
        }
        Err(e) => {
            if let Some(started) = started {
                drop(started.take_away(folder));
            }
            Err(e)
        }
    }
}

/// Whether the agent may do what it `wants` in the project at `folder`, whose
/// task holds `claim` and may write within `scope`: the project's file it
/// writes, as the project names it, or why it may not. Only a write may be
/// allowed: one to a file the claim holds.
pub(super) fn permitted(
    wants: &Wants,
    folder: &Path,
    claim: &Claim,
    scope: &Scope,
) -> Result<String, String> {
    let path = match wants {
        // A read in the project never asks; only one outside it does.
        Wants::Read => {
            return Err(
                "that read reaches outside the project; read only the project's files".to_string(),
            );
        }
        Wants::Other(tool) => return Err(format!("{tool} is not a tool this task may run")),
        Wants::Write(None) => return Err("the write names no file".to_string()),
        Wants::Write(Some(path)) => path,
    };
    // The agent names every file in full; a relative name would be judged by
    // where the server runs, not where the write lands.
    if !Path::new(path).is_absolute() {
        return Err(format!("{path} is not a full path; name the file in full"));
    }
    let path = project_path(path, folder);
    if !in_project(Path::new(&path)) {
        return Err(format!("{path} is outside the project"));
    }
    if !scope.allows(&path) {
        return Err(format!(
            "{path} is not a file an agent may write: only `.jsonl` files, `.hlsl` \
             shaders and the story files the application names"
        ));
    }
    if claim.covers(&path) {
        return Ok(path);
    }
    let holding = if claim == &Claim::default() {
        "you hold nothing yet".to_string()
    } else {
        let areas: Vec<String> = claim
            .areas
            .iter()
            .map(|a| format!("{AREAS}/{a}/"))
            .collect();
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

/// `ask` as a claim, once each part of it may be held in the project at
/// `folder`.
///
/// # Errors
///
/// Why a part of it may not be held, or that it names nothing.
pub(super) fn wanted(folder: &Path, ask: &Ask, scope: &Scope) -> Result<Claim, String> {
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
        if new && !area::is_free(folder, name) {
            return Err(format!(
                "area {name} is there already; claim it under `areas`"
            ));
        }
        if !new && !area::exists(folder, name) {
            return Err(format!(
                "there is no area {name}; claim it under `new_areas` to make it"
            ));
        }
        if !claim.areas.insert(name.clone()) {
            return Err(format!("area {name} is named twice"));
        }
    }
    for asked in &ask.files {
        let file =
            project_file(asked).ok_or_else(|| format!("{asked} is not a file in the project"))?;
        if area::in_areas(&file).is_some() {
            return Err(format!("{file} is in {AREAS}/; claim its area instead"));
        }
        if !scope.allows(&file) {
            return Err(format!(
                "{file} is not a file an agent may write: only `.jsonl` files, `.hlsl` \
                 shaders and the story files the application names"
            ));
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
        tree.write("areas/hall/hall.jsonl", "");
        tree
    }

    #[test]
    fn a_claim_covers_its_areas_and_its_files() {
        let claim = Claim {
            areas: BTreeSet::from(["market".to_string()]),
            files: BTreeSet::from(["app.jsonl".to_string()]),
        };
        assert!(claim.covers("areas/market/market.jsonl"));
        assert!(claim.covers("areas/market/stalls/a.jsonl"));
        assert!(claim.covers("app.jsonl"));
        assert!(!claim.covers("areas/hall/hall.jsonl"));
        assert!(!claim.covers("areas/market"));
        assert!(!claim.covers("scenes/app.jsonl"));
    }

    #[test]
    fn a_claim_is_granted_whole_and_makes_its_new_areas() {
        let tree = project();
        let claims = Claims::default();
        let granted = claims
            .grant(
                tree.path(),
                tree.path(),
                None,
                "1",
                &ask(&["market"], &["hall"], &["app.jsonl"]),
                &Scope::default(),
            )
            .unwrap();
        assert_eq!(granted.wrote, ["areas/market/market.jsonl", "app.jsonl"]);
        assert!(granted.claim.covers("areas/hall/x.jsonl"));
        assert_eq!(claims.held("1"), granted.claim);
        // A second call adds to what is held.
        let more = claims
            .grant(
                tree.path(),
                tree.path(),
                None,
                "1",
                &ask(&["lamps"], &[], &[]),
                &Scope::default(),
            )
            .unwrap();
        assert!(
            more.claim.covers("areas/hall/x.jsonl") && more.claim.covers("areas/lamps/l.jsonl")
        );
    }

    #[test]
    fn the_first_claim_in_a_new_project_starts_its_application() {
        let claims = Claims::default();
        let scope = Scope::default();
        let tree = TempTree::new();
        tree.write("garden/notes.txt", "");
        let root = tree.join("garden");
        let grant = |run: &str, ask: &Ask| claims.grant(&root, &root, None, run, ask, &scope);
        let granted = grant("1", &ask(&["market"], &[], &[])).unwrap();
        assert_eq!(granted.wrote, ["areas/market/market.jsonl", "garden.jsonl"]);
        let app = std::fs::read_to_string(root.join("garden.jsonl")).unwrap();
        let lines: Vec<&str> = app.lines().collect();
        assert!(lines[0].starts_with("[\"AppConfig\""), "{app}");
        assert_eq!(
            lines[1..],
            [r#"["Include",{"path":"areas/market/market.jsonl"}]"#]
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
                &root,
                &root,
                None,
                "1",
                &ask(&[], &[], &["sky.jsonl"]),
                &scope,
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
            (ask(&[], &[], &["areas/hall/hall.jsonl"]), "claim its area"),
            (ask(&[], &[], &["./areas/hall/x.jsonl"]), "claim its area"),
            (
                ask(&[], &[], &["../app.jsonl"]),
                "not a file in the project",
            ),
            (ask(&[], &[], &["/app.jsonl"]), "not a file in the project"),
            (ask(&["market", "market"], &[], &[]), "named twice"),
            (ask(&[], &[], &[]), "names nothing"),
        ] {
            let refused = claims
                .grant(tree.path(), tree.path(), None, "1", &bad, &Scope::default())
                .unwrap_err();
            assert!(refused.contains(why), "{refused}");
        }
        assert_eq!(claims.held("1"), Claim::default());
        assert!(!tree.join("areas/market").exists());
    }

    #[test]
    fn a_new_area_waits_while_another_task_holds_the_applications_file() {
        let tree = project();
        let claims = Claims::default();
        let scope = Scope::default();
        claims
            .grant(
                tree.path(),
                tree.path(),
                None,
                "7.1",
                &ask(&[], &[], &["app.jsonl"]),
                &scope,
            )
            .unwrap();
        let refused = claims
            .grant(
                tree.path(),
                tree.path(),
                None,
                "7.2",
                &ask(&["market"], &[], &[]),
                &scope,
            )
            .unwrap_err();
        assert!(
            refused.starts_with("app.jsonl is held by the task of run 7.1"),
            "{refused}"
        );
        assert!(!tree.join("areas/market").exists());
        claims.release("7.1");
        claims
            .grant(
                tree.path(),
                tree.path(),
                None,
                "7.2",
                &ask(&["market"], &[], &[]),
                &scope,
            )
            .unwrap();
    }

    #[test]
    fn a_claimed_file_is_held_as_the_project_names_it() {
        let tree = project();
        let granted = Claims::default()
            .grant(
                tree.path(),
                tree.path(),
                None,
                "1",
                &ask(&[], &[], &["./scenes//hall.jsonl"]),
                &Scope::default(),
            )
            .unwrap();
        assert_eq!(
            granted.claim.files,
            BTreeSet::from(["scenes/hall.jsonl".to_string()])
        );
        assert!(granted.claim.covers("scenes/hall.jsonl"));
        assert_eq!(granted.claim.covers("Scenes/Hall.jsonl"), FOLDS_CASE);
    }

    #[test]
    fn a_clash_is_refused_naming_the_holder_until_it_lets_go() {
        let tree = project();
        let claims = Claims::default();
        let scope = Scope::default();
        claims
            .grant(
                tree.path(),
                tree.path(),
                None,
                "1",
                &ask(&[], &["hall"], &["app.jsonl"]),
                &scope,
            )
            .unwrap();
        let refused = claims
            .grant(
                tree.path(),
                tree.path(),
                None,
                "2",
                &ask(&["market"], &["hall"], &[]),
                &scope,
            )
            .unwrap_err();
        assert!(
            refused.contains("areas/hall is held by the task of run 1"),
            "{refused}"
        );
        assert!(!tree.join("areas/market").exists());
        let refused = claims
            .grant(
                tree.path(),
                tree.path(),
                None,
                "2",
                &ask(&[], &[], &["app.jsonl"]),
                &scope,
            )
            .unwrap_err();
        assert!(refused.contains("app.jsonl is held"), "{refused}");
        let folded = claims.grant(
            tree.path(),
            tree.path(),
            None,
            "2",
            &ask(&[], &[], &["App.jsonl"]),
            &scope,
        );
        assert_eq!(folded.is_err(), FOLDS_CASE, "{folded:?}");
        // Another project's claims never clash.
        let other = project();
        claims
            .grant(
                other.path(),
                other.path(),
                None,
                "3",
                &ask(&[], &["hall"], &[]),
                &scope,
            )
            .unwrap();
        claims.release("1");
        assert_eq!(claims.held("1"), Claim::default());
        claims
            .grant(
                tree.path(),
                tree.path(),
                None,
                "2",
                &ask(&[], &["hall"], &[]),
                &scope,
            )
            .unwrap();
    }

    #[test]
    fn a_write_is_allowed_only_where_the_claim_holds_it() {
        let tree = project();
        let folder = tree.path().canonicalize().unwrap();
        let scope = Scope::default();
        let write = |path: &str| Wants::Write(Some(folder.join(path).to_string_lossy().into()));
        let claim = Claim {
            areas: BTreeSet::from(["market".to_string()]),
            files: BTreeSet::from(["app.jsonl".to_string()]),
        };
        let answer = |wants: &Wants, claim: &Claim| permitted(wants, &folder, claim, &scope).err();
        assert_eq!(
            permitted(&write("areas/market/market.jsonl"), &folder, &claim, &scope),
            Ok("areas/market/market.jsonl".to_string())
        );
        assert_eq!(answer(&write("app.jsonl"), &claim), None);
        let refused = answer(&write("areas/hall/hall.jsonl"), &claim).unwrap();
        assert!(
            refused.contains("outside your claim (you hold areas/market/, app.jsonl)"),
            "{refused}"
        );
        let refused = answer(&write("app.jsonl"), &Claim::default()).unwrap();
        assert!(refused.contains("you hold nothing yet"), "{refused}");
        let refused = answer(&write("areas/market/notes.txt"), &claim).unwrap();
        assert!(
            refused.contains("not a file an agent may write"),
            "{refused}"
        );
        let elsewhere = TempTree::new();
        let outside = Wants::Write(Some(elsewhere.join("x.jsonl").to_string_lossy().into()));
        let refused = answer(&outside, &claim).unwrap();
        assert!(refused.contains("outside the project"), "{refused}");
        let refused = answer(&write("../x.jsonl"), &claim).unwrap();
        assert!(refused.contains("outside the project"), "{refused}");
        let refused = answer(&Wants::Other("Bash".into()), &claim).unwrap();
        assert!(refused.contains("not a tool"), "{refused}");
        let refused = answer(&Wants::Read, &claim).unwrap();
        assert!(refused.contains("outside the project"), "{refused}");
        let refused = answer(&Wants::Write(Some("app.jsonl".into())), &claim).unwrap();
        assert!(refused.contains("not a full path"), "{refused}");
        let refused = answer(&Wants::Write(None), &claim).unwrap();
        assert!(refused.contains("names no file"), "{refused}");
    }

    #[test]
    fn a_new_area_among_several_applications_joins_the_one_the_prompt_is_about() {
        let tree = TempTree::new();
        tree.write("a.jsonl", APP);
        let bench = "[\"AppConfig\",{\"name\":\"bench\"}]\n";
        tree.write("b.jsonl", bench);
        let claims = Claims::default();
        let scope = Scope::default();
        let grant = |app: Option<&str>| {
            let ask = ask(&["market"], &[], &[]);
            claims.grant(tree.path(), tree.path(), app, "1", &ask, &scope)
        };
        let refused = grant(None).unwrap_err();
        assert!(refused.contains("several applications"), "{refused}");
        let refused = grant(Some("c.jsonl")).unwrap_err();
        assert_eq!(refused, "no application is in c.jsonl");
        let granted = grant(Some("b.jsonl")).unwrap();
        assert_eq!(granted.wrote, ["areas/market/market.jsonl", "b.jsonl"]);
        assert!(!granted.started);
        assert_eq!(std::fs::read_to_string(tree.join("a.jsonl")).unwrap(), APP);
        assert_eq!(
            std::fs::read_to_string(tree.join("b.jsonl")).unwrap(),
            format!("{bench}[\"Include\",{{\"path\":\"areas/market/market.jsonl\"}}]\n")
        );
    }
}
