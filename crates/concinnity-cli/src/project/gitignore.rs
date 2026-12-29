//! The `.gitignore` a new application gets, for the folders in the project that
//! the tools write to.

use std::path::{Component, Path};

/// Leave out of git the folders in `dir` that `folders` names, which the tools
/// write screenshots and exports to, when `dir` has no `.gitignore` yet. What
/// a build or a run writes is kept out of the project, so it needs no line, and
/// with no folder to name no file is written.
///
/// # Errors
///
/// When the file cannot be written.
pub(crate) fn write_gitignore(dir: &Path, folders: &[String]) -> std::io::Result<()> {
    let path = dir.join(".gitignore");
    // A link counts as one even when it leads nowhere.
    let text = gitignore(folders);
    if text.is_empty() || path.symlink_metadata().is_ok() {
        return Ok(());
    }
    std::fs::write(path, text)
}

fn gitignore(folders: &[String]) -> String {
    let mut text = String::new();
    for folder in folders {
        let line = pattern(folder);
        // The project itself is no folder to leave out.
        if !line.is_empty() {
            text.push_str(&line);
            text.push('\n');
        }
    }
    text
}

// The line that leaves out `folder` alone, each character git reads as more
// than itself escaped.
fn pattern(folder: &str) -> String {
    let mut line = String::new();
    for part in Path::new(folder).components() {
        if let Component::Normal(name) = part {
            line.push('/');
            for c in name.to_string_lossy().chars() {
                if matches!(c, '*' | '?' | '[' | '\\') {
                    line.push('\\');
                }
                line.push(c);
            }
        }
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gitignore_leaves_out_the_folders_the_tools_write_to() {
        let text = gitignore(&["./shots/today".into(), "out[1]".into(), ".".into()]);
        assert_eq!(text, "/shots/today\n/out\\[1]\n");

        // With no folder in the project to leave out there is no file to write.
        let dir = tempfile::tempdir().unwrap();
        write_gitignore(dir.path(), &[".".into()]).unwrap();
        assert!(!dir.path().join(".gitignore").exists());
    }

    #[test]
    fn an_existing_gitignore_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(".gitignore");
        std::fs::write(&path, "mine\n").unwrap();
        write_gitignore(dir.path(), &["shots".into()]).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine\n");
    }
}
