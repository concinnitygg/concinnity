//! What the tool keeps on this machine's disk, as the page's settings show it,
//! and clearing parts of it. It is measured when asked for and at no other
//! time. What is cleared is named by a row this lists, never by a path, and
//! is removed for good; nothing of a project goes while a prompt or a session
//! works in it. The settings, the installed releases and the record of the
//! server are never cleared from here.

use std::path::Path;

use concinnity_host::sys::disk;
use serde::Deserialize;
use serde_json::{Value, json};

use super::super::agent::Agents;
use super::super::agent::kept::Kept;
use crate::installed;
use crate::storage::{self, ProjectUse};

// The folder in the tool's own that keeps each project's prompts.
const PROMPTS: &str = "agent";

const NOWHERE: &str = "this machine has no per-user folder, so nothing is kept in one";

/// What `storage/usage` answers: the disk, and what of it the tool's folder
/// `tools` holds. Undo history older than the settings keep is cleared first.
pub(super) fn usage(tools: Option<&Path>, agents: &Agents) -> Result<Value, String> {
    let tools = tools.ok_or(NOWHERE)?;
    agents.clear_old_undo();
    let mut kept = agents.kept();
    let mut rows: Vec<Value> = Vec::new();
    for project in storage::projects(tools) {
        // The prompts kept for the same project folder.
        let prompts = project.folder.as_ref().and_then(|folder| {
            let at = kept
                .iter()
                .position(|kept| kept.folder.as_ref() == Some(folder))?;
            Some(kept.remove(at))
        });
        rows.push(row(tools, Some(&project), prompts.as_ref()));
    }
    rows.extend(kept.iter().map(|kept| row(tools, None, Some(kept))));
    let bytes_of = |row: &Value| row["bytes"].as_u64().unwrap_or(0);
    rows.sort_by_key(|row| std::cmp::Reverse(bytes_of(row)));
    let versions = storage::versions(tools);
    let downloads = storage::downloads(tools);
    let bytes = storage::size(tools);
    let counted: u64 = rows.iter().map(bytes_of).sum::<u64>()
        + versions.iter().map(|(_, bytes)| bytes).sum::<u64>()
        + downloads;
    let running = installed::release().is_some().then_some(installed::VERSION);
    Ok(json!({
        "folder": tools.to_string_lossy(),
        "disk": disk::space(tools).map(|space| json!({ "total": space.total, "free": space.free })),
        "bytes": bytes,
        "projects": rows,
        "versions": versions.iter().map(|(name, bytes)| json!({
            "name": name,
            "bytes": bytes,
            "running": running == Some(name.as_str()),
        })).collect::<Vec<_>>(),
        "downloads": downloads,
        "other": bytes.saturating_sub(counted),
    }))
}

// One project's row: what its builds and runs keep, and what its prompts do.
fn row(tools: &Path, project: Option<&ProjectUse>, prompts: Option<&Kept>) -> Value {
    let folder = project
        .and_then(|project| project.folder.clone())
        .or_else(|| prompts.and_then(|kept| kept.folder.clone()));
    let undo = prompts.map_or(0, |kept| {
        storage::size(&tools.join(PROMPTS).join(&kept.name))
    });
    let saves: Vec<Value> = project.map_or_else(Vec::new, |project| {
        project
            .saves
            .iter()
            .map(|(app, bytes)| json!({ "app": app, "bytes": bytes }))
            .collect()
    });
    json!({
        "state": Standing::of(folder.as_deref()).0,
        "folder": folder,
        "bytes": project.map_or(0, |project| project.bytes) + undo,
        "outputs": project.map(|project| &project.name),
        "build": project.map_or(0, |project| project.rebuilt),
        "saves": saves,
        "kept": prompts.map(|kept| &kept.name),
        "undo": undo,
        "prompts": prompts.map_or(0, |kept| kept.prompts),
        "undoable": prompts.map_or(0, |kept| kept.undoable),
    })
}

#[derive(Deserialize)]
#[serde(tag = "what", rename_all = "snake_case")]
enum Clear {
    /// What the next build or run of a project makes again.
    Build { outputs: String },
    /// One application's saves.
    Saves { outputs: String, app: String },
    /// What a project's past prompts would put back.
    Undo { kept: String },
    /// All that is kept of a project whose folder is not found.
    Project {
        outputs: Option<String>,
        kept: Option<String>,
    },
}

/// What `storage/clear` does: remove the part of a row `params` name.
///
/// # Errors
///
/// When no such row is listed, a prompt or a session works in its project, or
/// some of it could not be removed.
pub(super) fn clear(
    tools: Option<&Path>,
    agents: &Agents,
    params: &Value,
) -> Result<Value, String> {
    let tools = tools.ok_or(NOWHERE)?;
    let clear: Clear = serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
    match clear {
        Clear::Build { outputs } => idle(agents, tools, &outputs, || {
            storage::clear_rebuilt(tools, &outputs)
        })?,
        Clear::Saves { outputs, app } => idle(agents, tools, &outputs, || {
            storage::clear_saves(tools, &outputs, &app)
        })?,
        Clear::Undo { kept } => {
            owned(agents, &kept)?;
            agents.clear_undo(&kept)?;
        }
        Clear::Project { outputs, kept } => {
            // Every check comes before anything goes.
            if let Some(outputs) = &outputs {
                gone(storage::folder_of(tools, outputs)?.as_deref())?;
            }
            if let Some(kept) = &kept {
                gone(Some(&owned(agents, kept)?))?;
                agents.may_forget(kept)?;
            }
            if let Some(outputs) = &outputs {
                idle(agents, tools, outputs, || {
                    storage::remove_project(tools, outputs)
                })?;
            }
            if let Some(kept) = &kept {
                agents.forget_project(kept)?;
            }
        }
    }
    Ok(json!({}))
}

// The project the prompts kept as `kept` are for, which they must say.
fn owned(agents: &Agents, kept: &str) -> Result<String, String> {
    let listed = agents.kept().into_iter().find(|listed| listed.name == kept);
    let listed = listed.ok_or("nothing is kept under that name")?;
    listed.folder.ok_or_else(|| UNKNOWN.to_string())
}

// Check that what is kept for the project at `folder` may go whole: the
// system says nothing is at its path.
fn gone(folder: Option<&str>) -> Result<(), String> {
    match (Standing::of(folder), folder) {
        (("missing", _), _) => Ok(()),
        (_, None) => Err(UNKNOWN.to_string()),
        ((_, Some(why)), Some(folder)) => Err(format!(
            "whether {folder} is still there could not be checked ({why}), so what is kept for \
             it stays"
        )),
        (_, Some(folder)) => Err(format!(
            "{folder} is still there, so what is kept for it is cleared a part at a time"
        )),
    }
}

const UNKNOWN: &str = "which project this is kept for is not known, so it is not cleared from here";

// How a project's folder stands, as the page reads it, and why when it could
// not be checked: `there`, `missing` when the system says nothing is at its
// path, which a disk that is not attached reads as too, `unknown` when no
// record names the project this is kept for, and `unchecked` for any other
// failure, which may be a folder that is there.
struct Standing;

impl Standing {
    fn of(folder: Option<&str>) -> (&'static str, Option<String>) {
        let Some(folder) = folder else {
            return ("unknown", None);
        };
        match std::fs::metadata(folder) {
            Ok(_) => ("there", None),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => ("missing", None),
            Err(e) => ("unchecked", Some(e.to_string())),
        }
    }
}

// Make `change` to the folder listed as `outputs` while no prompt runs in its
// project, nothing in it is exported and no session is open there. A folder
// that does not say whose it is stays as it is.
fn idle(
    agents: &Agents,
    tools: &Path,
    outputs: &str,
    change: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    let folder = storage::folder_of(tools, outputs)?.ok_or(UNKNOWN)?;
    let folder = Path::new(&folder);
    agents.between_runs(folder, || {
        if super::apps::in_session(agents.sessions(), folder)? {
            return Err("a session is open in this project; stop it first".to_string());
        }
        change()
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use concinnity_testing::TempTree;

    use super::super::settings::LiveSettings;
    use super::*;
    use crate::api::agent::kept::name_for;
    use crate::api::agent::sessions::Sessions;
    use crate::api::feed::Feed;
    use crate::api::host::projects::Projects;
    use crate::project::kept_as;
    use crate::settings::ToolSettings;

    const GONE: &str = "/gone/arena";

    // The tool's folder with one project in it, whose own folder is `project`,
    // and the name it is kept under.
    fn tools(project: &Path) -> (TempTree, String) {
        let tools = TempTree::new();
        let arena = kept_as(project).unwrap();
        let record = json!({ "project": project.to_string_lossy() }).to_string();
        tools.write(&format!("projects/{arena}/project.json"), record);
        tools.write(&format!("projects/{arena}/data/0"), [0; 100]);
        tools.write(&format!("projects/{arena}/settings"), [0; 7]);
        tools.write(&format!("projects/{arena}/saves/arena.jsonl/auto"), [0; 5]);
        tools.write("versions/1.2.3/cn", [0; 40]);
        tools.write("vendor/dxc/dxc", [0; 30]);
        tools.write("settings.json", [0; 11]);
        (tools, arena)
    }

    // Keep prompts for the project at `folder` in `tools`, under the name
    // this answers.
    fn prompts(tools: &TempTree, folder: &str) -> String {
        let name = name_for(folder);
        tools.write(&format!("agent/{name}/folder"), folder);
        tools.write(&format!("agent/{name}/runs.json"), "[]");
        name
    }

    fn agents(tools: &TempTree, sessions: Sessions) -> Agents {
        Agents::new(
            Feed::default(),
            Arc::new(LiveSettings::new(ToolSettings::default(), None)),
            Projects::new([]),
            0,
            Some(tools.join(PROMPTS)),
            sessions,
        )
    }

    #[test]
    fn the_folder_is_measured_by_what_each_part_holds() {
        let project = TempTree::new();
        let folder = project.path().canonicalize().unwrap();
        let (tools, arena) = tools(&folder);
        // Prompts kept for the same project, and for one that is gone.
        let ours = prompts(&tools, &folder.to_string_lossy());
        tools.write(&format!("agent/{ours}/blobs/x"), [0; 50]);
        let theirs = prompts(&tools, "/gone/garden");
        tools.write(&format!("agent/{theirs}/blobs/x"), [0; 8]);
        let agents = agents(&tools, Sessions::idle());
        let usage = usage(Some(tools.path()), &agents).unwrap();

        let rows = usage["projects"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        let (arena_row, garden) = (&rows[0], &rows[1]);
        assert_eq!(arena_row["outputs"], *arena);
        assert_eq!(arena_row["kept"], *ours);
        assert_eq!(arena_row["state"], "there");
        assert_eq!(arena_row["build"], 100);
        assert_eq!(
            arena_row["saves"],
            json!([{ "app": "arena.jsonl", "bytes": 5 }])
        );
        // The copies no prompt needs went as it was measured.
        let folder_len = folder.to_string_lossy().len() as u64;
        assert_eq!(arena_row["undo"], folder_len + 2);
        assert!(!tools.join("agent").join(&ours).join("blobs/x").exists());
        assert_eq!(garden["outputs"], Value::Null);
        assert_eq!(garden["folder"], "/gone/garden");
        assert_eq!(garden["state"], "missing");
        assert_eq!(
            usage["versions"],
            json!([{ "name": "1.2.3", "bytes": 40, "running": false }])
        );
        assert_eq!(usage["downloads"], 30);
        // The settings file is the only thing no row counts.
        assert_eq!(usage["other"], 11);
        assert_eq!(usage["bytes"].as_u64().unwrap(), size_of_all(&usage));
        assert!(
            usage["disk"]["free"].as_u64().unwrap() <= usage["disk"]["total"].as_u64().unwrap()
        );
    }

    fn size_of_all(usage: &Value) -> u64 {
        let of = |rows: &Value| -> u64 {
            let rows = rows.as_array().unwrap();
            rows.iter().map(|row| row["bytes"].as_u64().unwrap()).sum()
        };
        of(&usage["projects"])
            + of(&usage["versions"])
            + usage["downloads"].as_u64().unwrap()
            + usage["other"].as_u64().unwrap()
    }

    #[test]
    fn a_part_is_cleared_and_the_rest_stays() {
        let project = TempTree::new();
        let folder = project.path().canonicalize().unwrap();
        let (tools, arena) = tools(&folder);
        let agents = agents(&tools, Sessions::idle());
        let clear = |params: Value| clear(Some(tools.path()), &agents, &params);
        let outputs = tools.join("projects").join(&arena);

        clear(json!({ "what": "build", "outputs": arena })).unwrap();
        assert!(!outputs.join("data").exists());
        assert!(outputs.join("saves/arena.jsonl/auto").is_file());

        clear(json!({ "what": "saves", "outputs": arena, "app": "arena.jsonl" })).unwrap();
        assert!(!outputs.join("saves/arena.jsonl").exists());
        assert!(outputs.join("settings").is_file());

        // The project is there, so what is kept for it does not go whole.
        let refused = clear(json!({ "what": "project", "outputs": arena })).unwrap_err();
        assert!(refused.contains("still there"), "{refused}");
        assert!(outputs.join("settings").is_file());
        // And what the page may clear is the rows alone.
        for params in [
            json!({ "what": "build", "outputs": "../versions" }),
            json!({ "what": "build", "outputs": tools.join("versions") }),
            json!({ "what": "saves", "outputs": arena, "app": "../settings" }),
            json!({ "what": "versions" }),
            json!({ "what": "project", "kept": ".." }),
        ] {
            assert!(clear(params.clone()).is_err(), "{params}");
        }
        assert!(tools.join("versions/1.2.3/cn").is_file());
        assert!(tools.join("settings.json").is_file());
    }

    #[test]
    fn all_that_is_kept_for_a_project_that_is_gone_can_go() {
        let (tools, arena) = tools(Path::new(GONE));
        let kept = prompts(&tools, GONE);
        // A prompt cut short there has nothing left to be put back in.
        tools.write(
            &format!("agent/{kept}/open/1.1.json"),
            r#"{"task":"1.1","before":{}}"#,
        );
        let agents = agents(&tools, Sessions::idle());
        let asked = json!({ "what": "project", "outputs": arena, "kept": kept });
        clear(Some(tools.path()), &agents, &asked).unwrap();
        assert!(!tools.join("projects").join(&arena).exists());
        assert!(!tools.join("agent").join(&kept).exists());
        let usage = usage(Some(tools.path()), &agents).unwrap();
        assert_eq!(usage["projects"], json!([]));
        assert!(tools.join("versions/1.2.3/cn").is_file());
    }

    // A session may be reading the build or writing saves, or about to.
    #[test]
    fn nothing_of_a_project_goes_while_a_session_is_open_in_it() {
        let project = TempTree::new();
        let folder = project.path().canonicalize().unwrap();
        let (tools, arena) = tools(&folder);
        for sessions in [
            Sessions::saying(json!({ "open": true, "project": folder })),
            Sessions::saying(json!({ "open": false, "opening": true })),
            Sessions::none(),
        ] {
            let agents = agents(&tools, sessions);
            for asked in [
                json!({ "what": "build", "outputs": arena }),
                json!({ "what": "saves", "outputs": arena, "app": "arena.jsonl" }),
            ] {
                assert!(clear(Some(tools.path()), &agents, &asked).is_err());
            }
        }
        let outputs = tools.join("projects").join(&arena);
        assert!(outputs.join("data/0").is_file());
        assert!(outputs.join("saves/arena.jsonl/auto").is_file());

        // One open in another project holds nothing here.
        let elsewhere = Sessions::saying(json!({ "open": true, "project": "/work/garden" }));
        let agents = agents(&tools, elsewhere);
        let asked = json!({ "what": "build", "outputs": arena });
        clear(Some(tools.path()), &agents, &asked).unwrap();
        assert!(!outputs.join("data").exists());
    }

    // Only a folder the system says is not there counts as gone. One that
    // cannot be read may be there.
    #[cfg(unix)]
    #[test]
    fn a_project_that_cannot_be_checked_is_not_offered_as_missing() {
        use std::os::unix::fs::PermissionsExt;

        let hidden = TempTree::new();
        hidden.write("locked/arena/assets/app.jsonl", "");
        let folder = hidden.path().canonicalize().unwrap().join("locked/arena");
        let (tools, arena) = tools(&folder);
        let agents = agents(&tools, Sessions::idle());
        let locked = hidden.join("locked");
        let mode = |mode| std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(mode));
        mode(0o000).unwrap();
        let row = usage(Some(tools.path()), &agents).unwrap()["projects"][0].clone();
        let asked = json!({ "what": "project", "outputs": arena });
        let refused = clear(Some(tools.path()), &agents, &asked);
        mode(0o755).unwrap();
        // Root reads through any mode, so it sees the folder as there.
        assert!(
            ["unchecked", "there"].contains(&row["state"].as_str().unwrap()),
            "{row}"
        );
        assert!(refused.is_err());
        assert!(tools.join("projects").join(&arena).join("data/0").is_file());
    }

    // A record that is gone, empty, or names a project kept under another
    // name says nothing of whose the folder is, so none of it is cleared.
    #[test]
    fn what_no_record_owns_is_listed_and_never_cleared() {
        let (tools, arena) = tools(Path::new(GONE));
        let kept = prompts(&tools, GONE);
        tools.write(&format!("agent/{kept}/undo/7.json"), "[]");
        let agents = agents(&tools, Sessions::idle());
        let record = tools.join("projects").join(&arena).join("project.json");
        let folder = tools.join("agent").join(&kept).join("folder");
        for (outputs_record, kept_record) in [
            (r#"{"project":""}"#, ""),
            (r#"{"project":"/gone/garden"}"#, "/gone/garden"),
            ("{", "/gone/arena/"),
        ] {
            std::fs::write(&record, outputs_record).unwrap();
            std::fs::write(&folder, kept_record).unwrap();
            let usage = usage(Some(tools.path()), &agents).unwrap();
            let rows = usage["projects"].as_array().unwrap();
            assert_eq!(rows.len(), 2, "{outputs_record}");
            for row in rows {
                assert_eq!(
                    (&row["state"], &row["folder"]),
                    (&json!("unknown"), &Value::Null)
                );
            }
            for asked in [
                json!({ "what": "project", "outputs": arena }),
                json!({ "what": "project", "kept": kept }),
                json!({ "what": "project", "outputs": arena, "kept": kept }),
                json!({ "what": "build", "outputs": arena }),
                json!({ "what": "saves", "outputs": arena, "app": "arena.jsonl" }),
                json!({ "what": "undo", "kept": kept }),
            ] {
                let refused = clear(Some(tools.path()), &agents, &asked).unwrap_err();
                assert_eq!(refused, UNKNOWN, "{asked}");
            }
        }
        assert!(tools.join("projects").join(&arena).join("data/0").is_file());
        assert!(folder.is_file());
        assert!(
            tools
                .join("agent")
                .join(&kept)
                .join("undo/7.json")
                .is_file()
        );
    }

    #[test]
    fn a_machine_with_no_per_user_folder_has_nothing_to_show() {
        let tools = TempTree::new();
        let agents = agents(&tools, Sessions::idle());
        assert!(usage(None, &agents).is_err());
    }
}
