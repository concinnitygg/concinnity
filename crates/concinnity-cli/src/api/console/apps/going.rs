//! Which of the files agents made go with an application that is deleted:
//! those made for it, and those it uses that were made for one deleted before,
//! but for any that a file that stays still names.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use concinnity_cook::authoring::world::parse_world_lines;
use concinnity_cook::build_only::include::{file_root, is_include};
use concinnity_host::store::source::{joined, marked_root};
use serde_json::Value;

use super::under;
use crate::api::agent::{MadeFiles, hash_file};
use crate::authoring::{named, slashed};
use crate::command::{apps_under, data_files, project_files};

/// The project an application is deleted from.
pub(super) struct Place {
    /// Where its folder really is.
    pub(super) root: PathBuf,
    /// The name of its assets folder.
    pub(super) assets: String,
    /// Its archive, or `None` without one of its own.
    pub(super) archive: Option<PathBuf>,
}

/// A file that goes with the application.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct File {
    /// Its path in the project.
    pub(super) path: String,
    pub(super) hash: String,
    /// Whether someone changed it since an agent did.
    pub(super) edited: bool,
}

/// What of the files agents made goes with an application.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Going {
    /// In path order.
    pub(super) files: Vec<File>,
    /// How many more stay, by what uses them.
    pub(super) shared: Vec<(String, usize)>,
}

impl Place {
    /// What of the files `made` lists goes with the application at `app`,
    /// whose file in the project is, or was before it was archived, `file`.
    ///
    /// # Errors
    ///
    /// When what the project's other files use is not known, as one of them
    /// cannot be read or includes a file that is not there.
    pub(super) fn going(&self, app: &Path, file: &str, made: &MadeFiles) -> Result<Going, String> {
        let app = canonical(app).ok_or("its file is not there")?;
        let others = self.others(&app);
        let candidates = self.candidates(&app, file, &others, made);
        if candidates.is_empty() {
            return Ok(Going::default());
        }
        let kept = self.kept(&app, &others, &candidates)?;
        let mut going = Going::default();
        for (at, path) in &candidates {
            if let Some(by) = kept.get(at) {
                match going.shared.iter_mut().find(|(user, _)| user == by) {
                    Some((_, count)) => *count += 1,
                    None => going.shared.push((by.clone(), 1)),
                }
                continue;
            }
            let hash =
                hash_file(at).map_err(|e| format!("{} cannot be read: {e}", self.shown(at)))?;
            going.files.push(File {
                path: path.clone(),
                edited: made.get(path).is_some_and(|made| made.edited(&hash)),
                hash,
            });
        }
        Ok(going)
    }

    // The files of the project's other applications, each with what a person is
    // told uses a file, the archived ones last.
    fn others(&self, app: &Path) -> Vec<(PathBuf, String)> {
        let live = apps_under(&self.root);
        let archived = self.archive.as_deref().map_or_default(apps_under);
        live.into_iter()
            .map(|other| (other.path, other.name))
            .chain(
                archived
                    .into_iter()
                    .map(|other| (other.path, format!("{} (archived)", other.name))),
            )
            .filter(|(path, _)| path != app)
            .collect()
    }

    // The files that may go: each where it really is, with its path in the
    // project.
    fn candidates(
        &self,
        app: &Path,
        file: &str,
        others: &[(PathBuf, String)],
        made: &MadeFiles,
    ) -> BTreeMap<PathBuf, String> {
        let there: HashSet<String> = others
            .iter()
            .filter_map(|(other, _)| other.file_name())
            .map(|name| name.to_string_lossy().into_owned())
            .collect();
        let used = self.used_by(app);
        made.iter()
            .filter_map(|(path, made)| Some((self.own_file(path)?, path, made)))
            .filter(|(at, ..)| {
                at != app
                    && !others
                        .iter()
                        .any(|(other, _)| canonical(other).as_ref() == Some(at))
            })
            .filter(|(at, _, made)| match made.app.as_deref() {
                Some(made_for) if there.contains(made_for) => false,
                Some(made_for) if made_for == file => true,
                _ => used.contains(at),
            })
            .map(|(at, path, _)| (at, path.clone()))
            .collect()
    }

    // Where the file at `path` in the project is: none when it is not a file of
    // the project's own in its assets folder, but a link, in a library or gone.
    fn own_file(&self, path: &str) -> Option<PathBuf> {
        let assets = canonical(&self.root.join(&self.assets))?;
        let inside = Path::new(path).strip_prefix(&self.assets).ok()?;
        let at = under(&assets, &inside.to_string_lossy());
        let own = at.symlink_metadata().is_ok_and(|meta| meta.is_file())
            && canonical(&at).as_ref() == Some(&at)
            && at.starts_with(&assets)
            && marked_root(&at, &assets).is_none();
        own.then_some(at)
    }

    // Every file `app` uses, through all it includes, as far as they are there.
    fn used_by(&self, app: &Path) -> HashSet<PathBuf> {
        let mut used = HashSet::new();
        let mut next = vec![app.to_path_buf()];
        while let Some(file) = next.pop() {
            for (name, data) in self.names(&file).unwrap_or_default() {
                if used.insert(name.clone()) && data {
                    next.push(name);
                }
            }
        }
        used
    }

    // Which of `candidates` a file that stays uses, by what uses it. All of the
    // project's data stays but for `app` and the candidates nothing uses, and
    // so does what it names, wherever that is and whatever it is called.
    fn kept(
        &self,
        app: &Path,
        others: &[(PathBuf, String)],
        candidates: &BTreeMap<PathBuf, String>,
    ) -> Result<HashMap<PathBuf, String>, String> {
        let mut data = project_files(&self.root, &self.root.join(&self.assets));
        if let Some(archive) = &self.archive {
            let archived = data_files(archive);
            data.files.extend(archived.files);
            data.unreadable.extend(archived.unreadable);
        }
        if let Some((dir, e)) = data.unreadable.first() {
            return Err(format!("{} cannot be read: {e}", self.shown(dir)));
        }
        let mut stays = others.to_vec();
        for file in data.files {
            let gone = || format!("{} is a link to nothing", self.shown(&file));
            let at = canonical(&file).ok_or_else(gone)?;
            let known = others.iter().any(|(other, _)| *other == file);
            if at != app && !known && !candidates.contains_key(&at) {
                let by = self.shown(&file);
                stays.push((file, by));
            }
        }
        let mut kept = HashMap::new();
        let mut read = HashSet::new();
        for (file, by) in stays {
            let mut next = vec![file];
            while let Some(file) = next.pop() {
                if !read.insert(file.clone()) {
                    continue;
                }
                for (name, data) in self.names(&file)? {
                    if candidates.contains_key(&name) {
                        kept.entry(name.clone()).or_insert_with(|| by.clone());
                    }
                    if data {
                        next.push(name);
                    }
                }
            }
        }
        Ok(kept)
    }

    // The files the data file at `file` names itself, whatever names them: each
    // where it really is, and whether it is a data file too, as one it includes
    // is under any name.
    fn names(&self, file: &Path) -> Result<BTreeMap<PathBuf, bool>, String> {
        let mut names = BTreeMap::new();
        let unread = |e: String| format!("{} cannot be read: {e}", self.shown(file));
        let text = std::fs::read_to_string(file).map_err(|e| unread(e.to_string()))?;
        let lines = parse_world_lines(&text).map_err(|e| unread(e.to_string()))?;
        let root = file_root(Some(file), Some(&self.root), Some(&self.root));
        for (line, entry) in lines {
            let args = &entry["args"];
            if is_include(&entry) {
                let path = args["path"].as_str().unwrap_or_default();
                let included = canonical(&joined(path, root.as_deref()))
                    .filter(|included| included.is_file())
                    .ok_or_else(|| {
                        let file = self.shown(file);
                        format!("{file} line {line} includes {path}, which is not there")
                    })?;
                names.insert(included, true);
            }
            each_string(args, &mut |text| {
                if kind_is(Path::new(text), &["jsonl", "hlsl", "md"]) {
                    // A library names its own files, but the project's are
                    // looked for too, as a file kept too many is no loss.
                    for from in [root.as_deref(), Some(self.root.as_path())] {
                        if let Some(at) = canonical(&joined(text, from)) {
                            let data = kind_is(&at, &["jsonl"]) && at.is_file();
                            *names.entry(at).or_default() |= data;
                        }
                    }
                }
            });
        }
        Ok(names)
    }

    // `path` as a person is shown it: as the project names it.
    fn shown(&self, path: &Path) -> String {
        match &self.archive {
            Some(archive) if path.starts_with(archive) => {
                format!("the archived {}", named(archive, path))
            }
            _ => match path.strip_prefix(&self.root) {
                Ok(inside) => slashed(inside),
                Err(_) => path.display().to_string(),
            },
        }
    }
}

fn canonical(path: &Path) -> Option<PathBuf> {
    path.canonicalize().ok()
}

fn kind_is(path: &Path, kinds: &[&str]) -> bool {
    path.extension()
        .is_some_and(|kind| kinds.iter().any(|k| kind.eq_ignore_ascii_case(k)))
}

fn each_string<'a>(value: &'a Value, each: &mut impl FnMut(&'a str)) {
    match value {
        Value::String(text) => each(text),
        Value::Array(items) => items.iter().for_each(|item| each_string(item, each)),
        Value::Object(fields) => fields.values().for_each(|field| each_string(field, each)),
        _ => {}
    }
}
