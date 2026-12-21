//! Resolving `Include` lines: each is replaced by the entries of the file it
//! names, recursively.
//!
//! Every file reads its own relative paths from its library root (see
//! [`concinnity_host::store::source`]): an `Include` line names a file from it,
//! and the build sees every other file path an entry holds rebased onto the
//! build's root, so a library included from a project names its files as it
//! does on its own.
//!
//! A build with a root holds these paths to it: an `Include` path, or a file
//! path an entry names, that leaves the root by a `..`, by naming its own root
//! or drive, or by a link, is refused here, where every entry of the world
//! passes once. What a file read that way names in turn (a shader's
//! `#include`, a glTF's URIs) is left to its reader.

use std::path::{Path, PathBuf};

use concinnity_host::store::source;
use serde_json::Value;

use super::schema::Include;
use crate::authoring::field_path::{map_leaves, string_leaves};
use crate::authoring::registry::RegisteredType;
use crate::authoring::world::{ID_KEY, parse_world_lines};

/// One entry of a world whose includes are resolved, with the file it was
/// read from.
#[derive(Debug, Clone, PartialEq)]
pub struct SourcedEntry {
    /// The entry, as a `{"type", "args"}` object.
    pub entry: Value,
    /// The included file the entry was read from; `None` for an entry of the
    /// top-level file itself.
    pub file: Option<PathBuf>,
    /// The root the entry's own paths resolve against: its file's.
    pub root: Option<PathBuf>,
    /// The entry's 1-based line in its file; `None` for an entry of the
    /// top-level file when the caller gave its entries without their lines.
    pub line: Option<usize>,
}

/// A line [`with_includes_lenient`] could not resolve: an `Include`, or an
/// entry naming a file outside the build's root.
#[derive(Debug, Clone, PartialEq)]
pub struct BrokenLine {
    /// The file the line is written in.
    pub file: Option<PathBuf>,
    /// Its 1-based line in that file.
    pub line: Option<usize>,
    /// Why it does not resolve: the error [`resolve_includes`] gives for it.
    pub message: String,
}

/// Whether `entry` is an `Include` line.
pub fn is_include(entry: &Value) -> bool {
    entry.get("type").and_then(Value::as_str) == Some(RegisteredType::Include.as_str())
}

/// The root the relative paths in `file` resolve against: its library root
/// within the build's root `within`, or `fallback` (the root of whatever
/// reached it) when it has none. With no file, or no build root to look within,
/// it is `fallback`.
pub fn file_root(
    file: Option<&Path>,
    fallback: Option<&Path>,
    within: Option<&Path>,
) -> Option<PathBuf> {
    file.zip(within)
        .and_then(|(file, within)| source::marked_root(file, within))
        .or_else(|| fallback.map(Path::to_path_buf))
}

/// Rewrite every file path `entry` holds from relative to `from` to relative to
/// `to`, so it names the same file from the build's root.
pub fn rebase_files(entry: &mut Value, from: &Path, to: &Path) {
    let Some(ty) = entry
        .get("type")
        .and_then(Value::as_str)
        .and_then(RegisteredType::parse)
    else {
        return;
    };
    let Some(args) = entry.get_mut("args") else {
        return;
    };
    for path in ty.file_fields() {
        map_leaves(args, path, &mut |p| source::rebase(p, from, to));
    }
}

// Check that `path`, relative to the build's root `root`, names a file in it,
// links followed: one that names its own root or drive, climbs out of `root`,
// or is led out or to nothing by a link, is refused. `written` is how its line
// spells it, which the error shows.
fn confined(root: &Path, path: &str, written: &str) -> Result<(), String> {
    if source::is_anchored(Path::new(path)) {
        return Err(format!(
            "'{written}' is an absolute path; a path is relative to the content root and stays \
             in it"
        ));
    }
    concinnity_host::store::links::stay_in(root, Path::new(path))
        .map_err(|e| format!("'{written}' is outside the content root: {e}"))
}

// Check every file path `entry` holds, read from the root `from` of the file
// `file` it is written in, against the build's root `within` with
// [`confined`]. The error names the path as it is written.
fn confine_files(
    entry: &Value,
    from: &Path,
    within: &Path,
    file: Option<&Path>,
) -> Result<(), String> {
    let Some(ty) = entry
        .get("type")
        .and_then(Value::as_str)
        .and_then(RegisteredType::parse)
    else {
        return Ok(());
    };
    let Some(args) = entry.get("args") else {
        return Ok(());
    };
    for field in ty.file_fields() {
        for (_, path) in string_leaves(args, field) {
            confined(within, &source::rebase(path, from, within), path)
                .map_err(|e| format!("{}{}: {e}", ty.as_str(), in_file(file)))?;
        }
    }
    Ok(())
}

/// Replace every `Include` in `entries` with the entries of the file it names,
/// recursively: the world the build sees, with every file path rebased onto
/// `root`.
///
/// `world_file` is the file `entries` were read from, named in errors and
/// seeding the cycle check. `root` is the build's root, and the fallback for a
/// file with no library root of its own; with neither, only an absolute path
/// resolves.
///
/// # Errors
///
/// Returns an error if an `Include` has malformed args, its file cannot be read
/// or parsed, or the includes form a cycle; and, with a `root`, if an `Include`
/// path or a file path an entry names is absolute or leaves it.
pub fn resolve_includes(
    entries: Vec<Value>,
    world_file: Option<&Path>,
    root: Option<&Path>,
) -> Result<Vec<Value>, String> {
    let entries = entries.into_iter().map(|entry| (None, entry)).collect();
    let sourced = Walk::new(world_file, root, Mode::Build).run(entries, world_file)?;
    Ok(sourced.into_iter().map(|s| s.entry).collect())
}

/// `entries` with every include resolved as [`resolve_includes`] does, but
/// each `Include` line kept in place ahead of the entries it inlines, every
/// entry tagged with the file it came from and that file's root, and every
/// entry as its file spells it, with no path rebased.
///
/// An `Include` line only counts toward the labels of its own type, so the
/// `<Type>#<n>` labels over this list are the ones the build gives.
///
/// # Errors
///
/// Returns an error under the same conditions as [`resolve_includes`], but
/// for an entry's file path: only an `Include` path is held to `root` here.
pub fn with_includes(
    entries: Vec<Value>,
    world_file: Option<&Path>,
    root: Option<&Path>,
) -> Result<Vec<SourcedEntry>, String> {
    let entries = entries.into_iter().map(|entry| (None, entry)).collect();
    Walk::new(world_file, root, Mode::Authored).run(entries, world_file)
}

/// [`with_includes`] over `entries` given with their 1-based lines, going on
/// past an `Include` that does not resolve: it is left out, with the entries it
/// would have inlined, and returned beside the others with where it is written
/// and why. Every `Include` that does resolve is kept, however deep. An entry
/// naming a file that is absolute or leaves `root` is returned the same way,
/// and kept among the entries.
pub fn with_includes_lenient(
    entries: Vec<(usize, Value)>,
    world_file: Option<&Path>,
    root: Option<&Path>,
) -> (Vec<SourcedEntry>, Vec<BrokenLine>) {
    let entries = entries
        .into_iter()
        .map(|(line, entry)| (Some(line), entry))
        .collect();
    let mut walk = Walk::new(world_file, root, Mode::Authored);
    walk.broken = Some(Vec::new());
    let mut out = Vec::new();
    let file_root = file_root(world_file, root, root);
    // A lenient walk records each failure in place of returning it.
    walk.walk(entries, world_file, file_root.as_deref(), None, &mut out)
        .unwrap_or(());
    (out, walk.broken.unwrap_or_default())
}

// What a walk produces: the build's view, or the authored one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    // Include lines replaced, file paths rebased onto the build's root.
    Build,
    // Include lines kept, every entry as its file spells it.
    Authored,
}

struct Walk<'a> {
    root: Option<&'a Path>,
    mode: Mode,
    // The files being read, outermost first, as canonical paths beside the
    // spelling an error shows.
    stack: Vec<(PathBuf, PathBuf)>,
    // In a lenient walk, each line that did not resolve.
    broken: Option<Vec<BrokenLine>>,
}

impl<'a> Walk<'a> {
    fn new(world_file: Option<&Path>, root: Option<&'a Path>, mode: Mode) -> Self {
        let stack = world_file
            .and_then(|f| Some((std::fs::canonicalize(f).ok()?, f.to_path_buf())))
            .into_iter()
            .collect();
        Self {
            root,
            mode,
            stack,
            broken: None,
        }
    }

    fn run(
        mut self,
        entries: Vec<(Option<usize>, Value)>,
        world_file: Option<&Path>,
    ) -> Result<Vec<SourcedEntry>, String> {
        let mut out = Vec::with_capacity(entries.len());
        let file_root = file_root(world_file, self.root, self.root);
        self.walk(entries, world_file, file_root.as_deref(), None, &mut out)?;
        Ok(out)
    }

    // `file` is where `entries` were read from and `file_root` the root its
    // paths resolve against; `included` is the same file when it was reached
    // through an `Include`, which is what the entries are tagged with.
    fn walk(
        &mut self,
        entries: Vec<(Option<usize>, Value)>,
        file: Option<&Path>,
        file_root: Option<&Path>,
        included: Option<&Path>,
        out: &mut Vec<SourcedEntry>,
    ) -> Result<(), String> {
        let sourced = |line, entry| SourcedEntry {
            entry,
            file: included.map(Path::to_path_buf),
            root: file_root.map(Path::to_path_buf),
            line,
        };
        let rebase = match (self.mode, file_root, self.root) {
            (Mode::Build, Some(from), Some(to)) => Some((from, to)),
            _ => None,
        };
        for (line, mut entry) in entries {
            let resolved = if is_include(&entry) {
                self.include(line, entry, file, file_root, included, out)
            } else {
                // The authored view of a world that will not build still shows
                // its entries, so only a build or a lenient walk refuses one.
                let refused = match (file_root, self.root) {
                    (Some(from), Some(within))
                        if self.mode == Mode::Build || self.broken.is_some() =>
                    {
                        confine_files(&entry, from, within, file)
                    }
                    _ => Ok(()),
                };
                if let Some((from, to)) = rebase {
                    rebase_files(&mut entry, from, to);
                }
                out.push(sourced(line, entry));
                refused
            };
            if let Err(message) = resolved {
                match &mut self.broken {
                    Some(broken) => broken.push(BrokenLine {
                        file: file.map(Path::to_path_buf),
                        line,
                        message,
                    }),
                    None => return Err(message),
                }
            }
        }
        Ok(())
    }

    // Walk the file the `Include` line `entry` names, after the line itself in
    // the authored view.
    fn include(
        &mut self,
        line: Option<usize>,
        entry: Value,
        file: Option<&Path>,
        file_root: Option<&Path>,
        included: Option<&Path>,
        out: &mut Vec<SourcedEntry>,
    ) -> Result<(), String> {
        let target = target_path(&entry, file, file_root, self.root)?;
        let at = |msg: String| format!("Include '{}'{}: {msg}", target.display(), in_file(file));
        let canonical = std::fs::canonicalize(&target).map_err(|e| at(e.to_string()))?;
        if let Some(start) = self.stack.iter().position(|(c, _)| *c == canonical) {
            let chain: Vec<String> = self.stack[start..]
                .iter()
                .map(|(_, shown)| shown.display().to_string())
                .chain([target.display().to_string()])
                .collect();
            return Err(format!("Include cycle: {}", chain.join(" -> ")));
        }
        let text = std::fs::read_to_string(&target).map_err(|e| at(e.to_string()))?;
        let nested = parse_world_lines(&text).map_err(|e| {
            e.0.iter()
                .map(|line| format!("{}: {line}", target.display()))
                .collect::<Vec<_>>()
                .join("\n")
        })?;
        let nested = nested
            .into_iter()
            .map(|(line, entry)| (Some(line), entry))
            .collect();
        if self.mode == Mode::Authored {
            out.push(SourcedEntry {
                entry,
                file: included.map(Path::to_path_buf),
                root: file_root.map(Path::to_path_buf),
                line,
            });
        }
        let nested_root = self::file_root(Some(&target), file_root, self.root);
        self.stack.push((canonical, target.clone()));
        self.walk(
            nested,
            Some(&target),
            nested_root.as_deref(),
            Some(&target),
            out,
        )?;
        self.stack.pop();
        Ok(())
    }
}

// The file an `Include` line in `file` names, joined onto that file's root,
// which the build's root `within` holds.
fn target_path(
    entry: &Value,
    file: Option<&Path>,
    file_root: Option<&Path>,
    within: Option<&Path>,
) -> Result<PathBuf, String> {
    let at = |msg: String| format!("Include{}: {msg}", in_file(file));
    let mut args = entry.get("args").cloned().unwrap_or(Value::Null);
    if args.is_null() {
        args = Value::Object(serde_json::Map::default());
    }
    if args.get(ID_KEY).is_some() {
        return Err(at(format!(
            "an Include takes no `{ID_KEY}`: it is replaced by the entries it names"
        )));
    }
    let include: Include = serde_path_to_error::deserialize(args)
        .map_err(|e| at(format!("invalid args: `{}`: {}", e.path(), e.inner())))?;
    if include.path.is_empty() {
        return Err(at("`path` is empty".to_string()));
    }
    if file_root.is_none() && !source::is_anchored(Path::new(&include.path)) {
        return Err(at(format!(
            "'{}' is relative, and there is no root to resolve it against",
            include.path
        )));
    }
    if let (Some(from), Some(within)) = (file_root, within) {
        // The file is read as its line spells it, so a link on the way is
        // followed before a `..` after it: check that spelling from the
        // build's root, which holds the file's root however each is written.
        let (from, held) = (source::normalized(from), source::normalized(within));
        let Ok(to_root) = from.strip_prefix(&held) else {
            return Err(at(format!(
                "'{}' is read from {}, outside the content root",
                include.path,
                from.display()
            )));
        };
        let path = to_root.join(&include.path);
        confined(within, &path.to_string_lossy(), &include.path).map_err(at)?;
    }
    Ok(source::resolve(&include.path, file_root))
}

fn in_file(file: Option<&Path>) -> String {
    file.map_or_default(|f| format!(" in {}", f.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn write(dir: &Path, name: &str, contents: &str) -> PathBuf {
        let path = dir.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&path, contents).unwrap();
        path
    }

    fn include(path: &str) -> Value {
        json!({"type": "Include", "args": {"path": path}})
    }

    fn window(id: &str) -> Value {
        json!({"type": "Window", "args": {"$id": id}})
    }

    fn ids(entries: &[Value]) -> Vec<&str> {
        entries
            .iter()
            .map(|e| e["args"]["$id"].as_str().unwrap_or("-"))
            .collect()
    }

    // Resolve `entries` as read from `world` under the content root `dir`.
    fn resolve(entries: Vec<Value>, dir: &Path, world: &Path) -> Result<Vec<Value>, String> {
        resolve_includes(entries, Some(world), Some(dir))
    }

    #[test]
    fn entries_without_includes_pass_through() {
        let out = resolve_includes(vec![window("a")], None, None).unwrap();
        assert_eq!(out, [window("a")]);
    }

    #[test]
    fn an_include_is_replaced_in_place_by_its_file() {
        let dir = tempfile::tempdir().unwrap();
        let world = write(dir.path(), "world.jsonl", "");
        write(
            dir.path(),
            "chunk.jsonl",
            "[\"Window\",{\"$id\":\"b\"}]\n[\"Window\",{\"$id\":\"c\"}]\n",
        );
        let out = resolve(
            vec![window("a"), include("chunk.jsonl"), window("d")],
            dir.path(),
            &world,
        )
        .unwrap();
        assert_eq!(ids(&out), ["a", "b", "c", "d"]);
    }

    // A path is taken from the content root at every depth, never from the
    // directory of the file the line is in.
    #[test]
    fn every_include_resolves_against_the_content_root() {
        let dir = tempfile::tempdir().unwrap();
        let world = write(dir.path(), "worlds/world.jsonl", "");
        write(
            dir.path(),
            "parts/outer.jsonl",
            "[\"Window\",{\"$id\":\"outer\"}]\n[\"Include\",{\"path\":\"leaves/leaf.jsonl\"}]\n",
        );
        write(
            dir.path(),
            "leaves/leaf.jsonl",
            "[\"Window\",{\"$id\":\"leaf\"}]\n",
        );
        write(
            dir.path(),
            "parts/leaves/leaf.jsonl",
            "[\"Window\",{\"$id\":\"beside\"}]\n",
        );
        let out = resolve(vec![include("parts/outer.jsonl")], dir.path(), &world).unwrap();
        assert_eq!(ids(&out), ["outer", "leaf"]);
    }

    #[test]
    fn a_path_beside_the_including_file_is_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let world = write(dir.path(), "worlds/world.jsonl", "");
        write(dir.path(), "worlds/chunk.jsonl", "[\"Scene\"]\n");
        let err = resolve(vec![include("chunk.jsonl")], dir.path(), &world).unwrap_err();
        assert!(err.contains("chunk.jsonl"), "{err}");
    }

    #[test]
    fn an_absolute_path_resolves_without_a_root() {
        let dir = tempfile::tempdir().unwrap();
        let chunk = write(dir.path(), "chunk.jsonl", "[\"Window\",{\"$id\":\"x\"}]\n");
        let out = resolve_includes(vec![include(chunk.to_str().unwrap())], None, None).unwrap();
        assert_eq!(ids(&out), ["x"]);
    }

    #[test]
    fn a_relative_path_needs_a_root() {
        let dir = tempfile::tempdir().unwrap();
        let world = write(dir.path(), "world.jsonl", "");
        let err = resolve_includes(vec![include("chunk.jsonl")], Some(&world), None).unwrap_err();
        assert!(err.contains("'chunk.jsonl' is relative"), "{err}");
    }

    // A world held in memory has no file, and still resolves under a root.
    #[test]
    fn a_world_without_a_file_resolves_under_its_root() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "chunk.jsonl", "[\"Window\",{\"$id\":\"x\"}]\n");
        let out = resolve_includes(vec![include("chunk.jsonl")], None, Some(dir.path())).unwrap();
        assert_eq!(ids(&out), ["x"]);
    }

    #[test]
    fn a_cycle_is_an_error_naming_the_chain() {
        let dir = tempfile::tempdir().unwrap();
        let world = write(dir.path(), "world.jsonl", "");
        write(
            dir.path(),
            "a.jsonl",
            "[\"Include\",{\"path\":\"b.jsonl\"}]\n",
        );
        write(
            dir.path(),
            "b.jsonl",
            "[\"Include\",{\"path\":\"a.jsonl\"}]\n",
        );
        let err = resolve(vec![include("a.jsonl")], dir.path(), &world).unwrap_err();
        assert!(err.starts_with("Include cycle: "), "{err}");
        assert!(
            err.contains("a.jsonl -> ") && err.contains("b.jsonl -> "),
            "{err}"
        );
    }

    #[test]
    fn a_world_including_itself_is_a_cycle() {
        let dir = tempfile::tempdir().unwrap();
        let world = write(
            dir.path(),
            "world.jsonl",
            "[\"Include\",{\"path\":\"world.jsonl\"}]\n",
        );
        let err = resolve(vec![include("world.jsonl")], dir.path(), &world).unwrap_err();
        assert!(err.starts_with("Include cycle: "), "{err}");
    }

    // Including the same file twice is not a cycle: the stack only holds the
    // files currently being read.
    #[test]
    fn a_file_included_twice_side_by_side_is_not_a_cycle() {
        let dir = tempfile::tempdir().unwrap();
        let world = write(dir.path(), "world.jsonl", "");
        write(dir.path(), "chunk.jsonl", "[\"Scene\"]\n");
        let out = resolve(
            vec![include("chunk.jsonl"), include("chunk.jsonl")],
            dir.path(),
            &world,
        )
        .unwrap();
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn a_missing_file_names_the_path_and_the_including_file() {
        let dir = tempfile::tempdir().unwrap();
        let world = write(dir.path(), "world.jsonl", "");
        let err = resolve(vec![include("gone.jsonl")], dir.path(), &world).unwrap_err();
        assert!(err.contains("gone.jsonl"), "{err}");
        assert!(err.contains("world.jsonl"), "{err}");
    }

    #[test]
    fn an_included_file_is_tuple_format_and_its_errors_name_it() {
        let dir = tempfile::tempdir().unwrap();
        let world = write(dir.path(), "world.jsonl", "");
        write(
            dir.path(),
            "old.jsonl",
            "[\"Scene\"]\n{\"type\":\"Window\"}\n",
        );
        let err = resolve(vec![include("old.jsonl")], dir.path(), &world).unwrap_err();
        assert!(err.contains("old.jsonl: line 2: "), "{err}");
        assert!(err.contains("not an object"), "{err}");
    }

    #[test]
    fn malformed_include_args_are_errors() {
        let bad = [
            (
                json!({"type": "Include", "args": {}}),
                "missing field `path`",
            ),
            (json!({"type": "Include", "args": {"path": 3}}), "`path`"),
            (
                json!({"type": "Include", "args": {"path": ""}}),
                "`path` is empty",
            ),
            (
                json!({"type": "Include", "args": {"$id": "i", "path": "a.jsonl"}}),
                "takes no `$id`",
            ),
        ];
        for (entry, needle) in bad {
            let err = resolve_includes(vec![entry], None, None).unwrap_err();
            assert!(err.starts_with("Include") && err.contains(needle), "{err}");
        }
    }

    // The editor's view keeps each line ahead of what it inlined, and tags
    // every entry with the file holding it and, in an included file, its line.
    #[test]
    fn with_includes_keeps_the_lines_and_tags_each_entry() {
        let dir = tempfile::tempdir().unwrap();
        let world = write(dir.path(), "world.jsonl", "");
        let outer = write(
            dir.path(),
            "outer.jsonl",
            "[\"Window\",{\"$id\":\"o\"}]\n\n// the inner one\n[\"Include\",{\"path\":\"inner.jsonl\"}]\n",
        );
        let inner = write(dir.path(), "inner.jsonl", "[\"Window\",{\"$id\":\"i\"}]\n");
        let out = with_includes(
            vec![window("a"), include("outer.jsonl"), window("z")],
            Some(&world),
            Some(dir.path()),
        )
        .unwrap();
        let shape: Vec<(bool, Option<PathBuf>, Option<usize>)> = out
            .iter()
            .map(|s| (is_include(&s.entry), s.file.clone(), s.line))
            .collect();
        assert_eq!(
            shape,
            [
                (false, None, None),
                (true, None, None),
                (false, Some(outer.clone()), Some(1)),
                (true, Some(outer), Some(4)),
                (false, Some(inner), Some(1)),
                (false, None, None),
            ]
        );
    }

    // A lenient walk keeps every include that resolves and names each one that
    // does not where it is written, with the error the build gives for it.
    #[test]
    fn a_lenient_walk_goes_on_past_an_include_that_does_not_resolve() {
        let dir = tempfile::tempdir().unwrap();
        let world = write(dir.path(), "world.jsonl", "");
        let good = write(
            dir.path(),
            "good.jsonl",
            "[\"Window\",{\"$id\":\"g\"}]\n[\"Include\",{\"path\":\"gone.jsonl\"}]\n",
        );
        let entries = vec![(1, include("nowhere.jsonl")), (2, include("good.jsonl"))];
        let (out, broken) = with_includes_lenient(entries, Some(&world), Some(dir.path()));
        let ids: Vec<_> = out
            .iter()
            .filter_map(|s| s.entry["args"]["$id"].as_str())
            .collect();
        assert_eq!(ids, ["g"]);
        let places: Vec<_> = broken.iter().map(|b| (b.file.clone(), b.line)).collect();
        assert_eq!(
            places,
            [(Some(world.clone()), Some(1)), (Some(good), Some(2))]
        );
        let strict = resolve_includes(
            vec![include("nowhere.jsonl")],
            Some(&world),
            Some(dir.path()),
        )
        .unwrap_err();
        assert_eq!(broken[0].message, strict);
    }

    // A project holding a library at `assets/`, marked as its own root.
    fn project_with_library() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let library = dir.path().join("assets");
        std::fs::create_dir_all(library.join(source::LIBRARY_MARKER)).unwrap();
        write(
            &library,
            "kits/look.jsonl",
            "[\"Include\",{\"path\":\"kits/shader.jsonl\"}]\n[\"Window\",{\"$id\":\"look\"}]\n",
        );
        write(
            &library,
            "kits/shader.jsonl",
            "[\"Shader\",{\"$id\":\"toon\",\"fragment\":\"shaders/toon.hlsl\"}]\n",
        );
        (dir, library)
    }

    fn fragment(entries: &[Value]) -> &str {
        entries
            .iter()
            .find_map(|e| e["args"]["fragment"].as_str())
            .unwrap()
    }

    // A library included from a project reads its own include lines from its
    // root, and the build sees its file paths from the project's.
    #[test]
    fn a_library_names_its_files_from_its_own_root() {
        let (dir, _) = project_with_library();
        let world = write(dir.path(), "world.jsonl", "");
        let out = resolve(vec![include("assets/kits/look.jsonl")], dir.path(), &world).unwrap();
        assert_eq!(ids(&out), ["toon", "look"]);
        assert_eq!(fragment(&out), "assets/shaders/toon.hlsl");
    }

    // A world inside the library is read from the library's root, whatever root
    // the build is given.
    #[test]
    fn a_world_inside_a_library_reads_from_the_library_root() {
        let (dir, library) = project_with_library();
        let world = write(&library, "worlds/gallery.jsonl", "");
        let entries = vec![
            include("kits/shader.jsonl"),
            json!({"type": "Shader", "args": {"$id": "own", "fragment": "shaders/own.hlsl"}}),
        ];
        let from_project = resolve(entries.clone(), dir.path(), &world).unwrap();
        assert_eq!(fragment(&from_project), "assets/shaders/toon.hlsl");
        assert_eq!(
            from_project[1]["args"]["fragment"],
            "assets/shaders/own.hlsl"
        );
        let from_library = resolve(entries, &library, &world).unwrap();
        assert_eq!(fragment(&from_library), "shaders/toon.hlsl");
    }

    // The authored view keeps every path as its file spells it.
    #[test]
    fn with_includes_does_not_rebase() {
        let (dir, _) = project_with_library();
        let world = write(dir.path(), "world.jsonl", "");
        let out = with_includes(
            vec![include("assets/kits/look.jsonl")],
            Some(&world),
            Some(dir.path()),
        )
        .unwrap();
        let entries: Vec<Value> = out.into_iter().map(|s| s.entry).collect();
        assert_eq!(fragment(&entries), "shaders/toon.hlsl");
    }

    // Each entry carries the root its paths resolve against: an unmarked file
    // takes the root of the file that included it.
    #[test]
    fn with_includes_records_each_entrys_root() {
        let (dir, library) = project_with_library();
        write(
            &library,
            "kits/plain.jsonl",
            "[\"Window\",{\"$id\":\"plain\"}]\n",
        );
        write(
            dir.path(),
            "shared/loose.jsonl",
            "[\"Window\",{\"$id\":\"loose\"}]\n",
        );
        write(
            &library,
            "kits/reach.jsonl",
            "[\"Include\",{\"path\":\"../shared/loose.jsonl\"}]\n",
        );
        let world = write(dir.path(), "world.jsonl", "");
        let out = with_includes(
            vec![
                window("own"),
                include("assets/kits/plain.jsonl"),
                include("assets/kits/reach.jsonl"),
            ],
            Some(&world),
            Some(dir.path()),
        )
        .unwrap();
        let root_of = |id: &str| {
            out.iter()
                .find(|s| s.entry["args"]["$id"] == id)
                .and_then(|s| s.root.as_deref())
                .map(source::normalized)
        };
        let library = source::normalized(&library);
        assert_eq!(root_of("own"), Some(source::normalized(dir.path())));
        assert_eq!(root_of("plain"), Some(library.clone()));
        assert_eq!(
            root_of("loose"),
            Some(library),
            "an unmarked file takes its includer's root"
        );
    }

    #[test]
    fn rebase_files_rewrites_only_the_file_fields() {
        let mut entry = json!({"type": "Shader", "args": {"$id": "s", "fragment": "a.hlsl", "vertex": "/abs/v.hlsl"}});
        rebase_files(&mut entry, Path::new("/p/lib"), Path::new("/p"));
        assert_eq!(entry["args"]["fragment"], "lib/a.hlsl");
        assert_eq!(entry["args"]["vertex"], "/abs/v.hlsl");
        assert_eq!(entry["args"]["$id"], "s");
    }

    fn texture(source: &str) -> Value {
        json!({"type": "Texture", "args": {"$id": "t", "source": source}})
    }

    // A build reads nothing outside its root: an `Include` or a file path that
    // names its own root, or climbs out, is refused, and one that climbs and
    // comes back is not.
    #[test]
    fn a_path_that_leaves_the_root_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("project");
        let world = write(&root, "world.jsonl", "");
        write(&root, "kits/kit.jsonl", "[\"Window\",{\"$id\":\"kit\"}]\n");
        let outside = write(dir.path(), "outside.jsonl", "");
        let absolute = outside.to_str().unwrap();
        let inside = root.join("kits/kit.jsonl");

        for path in ["../outside.jsonl", "kits/../../outside.jsonl", absolute] {
            let e = resolve(vec![include(path)], &root, &world).unwrap_err();
            assert!(e.contains(&format!("in {}", world.display())), "{e}");
            let e = resolve(vec![texture(path)], &root, &world).unwrap_err();
            assert!(e.starts_with("Texture in "), "{e}");
        }
        // A path that names its own root is refused wherever it leads.
        let e = resolve(vec![include(inside.to_str().unwrap())], &root, &world).unwrap_err();
        assert!(e.contains("is an absolute path"), "{e}");

        let out = resolve(vec![include("kits/../kits/kit.jsonl")], &root, &world).unwrap();
        assert_eq!(ids(&out), ["kit"]);
        resolve(vec![texture("kits/../moss.png")], &root, &world).unwrap();
    }

    // A refused path is named as written, with its file; a lenient walk
    // records the same error at its line and keeps the entry.
    #[test]
    fn a_refused_path_names_where_it_is_written() {
        let dir = tempfile::tempdir().unwrap();
        let world = write(dir.path(), "world.jsonl", "");
        let kit = write(
            dir.path(),
            "kit.jsonl",
            "[\"Window\",{}]\n[\"Texture\",{\"$id\":\"t\",\"source\":\"../moss.png\"}]\n",
        );
        let e = resolve(vec![include("kit.jsonl")], dir.path(), &world).unwrap_err();
        assert!(
            e.starts_with(&format!("Texture in {}: '../moss.png'", kit.display())),
            "{e}"
        );

        let (entries, broken) = with_includes_lenient(
            vec![(1, include("kit.jsonl"))],
            Some(&world),
            Some(dir.path()),
        );
        assert_eq!(entries.len(), 3);
        assert_eq!(broken.len(), 1);
        assert_eq!(broken[0].message, e);
        assert_eq!(
            (broken[0].file.as_deref(), broken[0].line),
            (Some(&*kit), Some(2))
        );
        // The authored view is of the world as written, buildable or not.
        let authored = with_includes(vec![include("kit.jsonl")], Some(&world), Some(dir.path()));
        assert_eq!(authored.unwrap().len(), 3);
    }

    // A link in the root may lead anywhere, so a path through one that leads
    // out is refused, and one that stays in is read.
    #[cfg(unix)]
    #[test]
    fn a_link_that_leads_out_of_the_root_is_refused() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("project");
        let world = write(&root, "world.jsonl", "");
        write(&root, "kits/kit.jsonl", "[\"Window\",{\"$id\":\"kit\"}]\n");
        write(dir.path(), "shared/kit.jsonl", "");
        symlink(dir.path().join("shared"), root.join("out")).unwrap();
        symlink("kits", root.join("alias")).unwrap();

        for entry in [
            include("out/kit.jsonl"),
            texture("out/moss.png"),
            include("out/../kit.jsonl"),
        ] {
            let e = resolve(vec![entry], &root, &world).unwrap_err();
            assert!(e.contains("leads out of"), "{e}");
        }
        let out = resolve(vec![include("alias/kit.jsonl")], &root, &world).unwrap();
        assert_eq!(ids(&out), ["kit"]);
    }

    // A root written relative to the working directory holds a library's
    // includes as an absolute one does: a link in the library is followed
    // before the `..` after it.
    #[cfg(unix)]
    #[test]
    fn a_relative_root_holds_a_library_link() {
        use std::os::unix::fs::symlink;

        let (dir, lib) = project_with_library();
        let outside = tempfile::tempdir().unwrap();
        write(outside.path(), "deep/x", "");
        write(
            outside.path(),
            "secret.jsonl",
            "[\"Window\",{\"$id\":\"secret\"}]\n",
        );
        symlink(outside.path().join("deep"), lib.join("out")).unwrap();
        write(
            &lib,
            "leak.jsonl",
            "[\"Include\",{\"path\":\"out/../secret.jsonl\"}]\n",
        );
        write(&lib, "secret.jsonl", "[\"Window\",{\"$id\":\"decoy\"}]\n");
        let world = write(dir.path(), "world.jsonl", "");

        let cwd = std::env::current_dir().unwrap();
        let root = PathBuf::from(source::relative_from(&cwd, dir.path()));
        assert!(root.is_relative());
        let e = resolve(vec![include("assets/leak.jsonl")], &root, &world).unwrap_err();
        assert!(e.contains("leads out of"), "{e}");
        let out = resolve(vec![include("assets/kits/look.jsonl")], &root, &world).unwrap();
        assert_eq!(ids(&out), ["toon", "look"]);
    }

    // A library's files may name what is beside the library, as long as it is
    // in the build's root; the world file itself may be anywhere.
    #[test]
    fn a_library_reaches_the_rest_of_the_root_and_no_further() {
        let (dir, lib) = project_with_library();
        let root = dir.path();
        write(root, "shared.jsonl", "[\"Window\",{\"$id\":\"shared\"}]\n");
        write(
            &lib,
            "up.jsonl",
            "[\"Include\",{\"path\":\"../shared.jsonl\"}]\n",
        );
        write(
            &lib,
            "out.jsonl",
            "[\"Include\",{\"path\":\"../../x.jsonl\"}]\n",
        );
        let scratch = tempfile::tempdir().unwrap();
        let elsewhere = write(scratch.path(), "world.jsonl", "");

        let out = resolve(vec![include("assets/up.jsonl")], root, &elsewhere).unwrap();
        assert_eq!(ids(&out), ["shared"]);
        let e = resolve(vec![include("assets/out.jsonl")], root, &elsewhere).unwrap_err();
        assert!(
            e.contains("'../../x.jsonl' is outside the content root"),
            "{e}"
        );
    }
}
