//! Which file a subcommand operates on.

use std::path::{Path, PathBuf};

use super::app::{apps_under, no_application, select, stays_under};
use super::app_name::no_broken_link;

/// What a command was pointed at: a file named with `-f`, or the project's
/// application, picked by `--app` when there are several.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Target<'a> {
    /// The file `-f` names.
    pub file: Option<&'a str>,
    /// The application `--app` picks.
    pub app: Option<&'a str>,
}

impl<'a> Target<'a> {
    /// The file at `file`.
    pub fn file(file: &'a str) -> Self {
        Self {
            file: Some(file),
            app: None,
        }
    }

    /// The file this target names: the `-f` path, else the application's file.
    ///
    /// # Errors
    ///
    /// Returns an error when the `-f` file does not exist, or when there is no
    /// application or no single one to pick.
    pub fn resolve(self) -> std::io::Result<PathBuf> {
        self.find()?.ok_or_else(no_application)
    }

    /// The `-f` path, else the application's file, else `None` when the
    /// project has no application and none was asked for.
    ///
    /// A `-f` that does not exist is an error rather than a fall back to
    /// discovery, which would run a different file under the name the caller
    /// asked for, and say nothing.
    ///
    /// # Errors
    ///
    /// Returns an error when the `-f` file does not exist, or there is no single
    /// application to pick.
    pub fn find(self) -> std::io::Result<Option<PathBuf>> {
        if let Some(file) = self.file {
            let path = Path::new(file);
            if path.exists() {
                return Ok(Some(path.to_path_buf()));
            }
            let why = if path.is_symlink() {
                format!("{file} is a link to nothing")
            } else {
                format!("file not found: {file}")
            };
            return Err(std::io::Error::new(std::io::ErrorKind::NotFound, why));
        }
        let folder = crate::project::folder_or_cwd();
        let apps = apps_under(&folder);
        Ok(select(apps, self.app, &folder)?.map(|app| app.path))
    }

    /// [`resolve`](Self::resolve) for a command that changes the file.
    ///
    /// # Errors
    ///
    /// As for [`resolve`](Self::resolve) and
    /// [`find_to_change`](Self::find_to_change), and when there is no
    /// application but a link to nothing that may have been one.
    pub fn resolve_to_change(self) -> std::io::Result<PathBuf> {
        if let Some(path) = self.find_to_change()? {
            return Ok(path);
        }
        no_broken_link(&crate::project::folder_or_cwd())?;
        Err(no_application())
    }

    /// [`find`](Self::find) for a command that changes the file. A `-f` path is
    /// the caller's choice, links and all; a file found is not.
    ///
    /// # Errors
    ///
    /// As for [`find`](Self::find), and when a link leads the application's
    /// file out of the project.
    pub fn find_to_change(self) -> std::io::Result<Option<PathBuf>> {
        let found = self.find()?;
        if self.file.is_none()
            && let Some(path) = &found
        {
            stays_under(&crate::project::folder_or_cwd(), path).map_err(|e| {
                std::io::Error::new(
                    e.kind(),
                    format!("{e}; name the file with `-f` to change it there"),
                )
            })?;
        }
        Ok(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_existing_file_is_taken_as_given() {
        let dir = tempfile::tempdir().expect("temp dir");
        let file = dir.path().join("scene.jsonl");
        std::fs::write(&file, "").expect("write");
        let given = file.to_string_lossy().into_owned();
        assert_eq!(Target::file(&given).resolve().expect("resolves"), file);
    }

    // A named file that is not there fails loudly instead of silently becoming
    // whatever discovery turns up.
    #[test]
    fn a_missing_file_errors_rather_than_falling_back() {
        let dir = tempfile::tempdir().expect("temp dir");
        let missing = dir.path().join("absent.jsonl");
        let given = missing.to_string_lossy().into_owned();
        let err = Target::file(&given)
            .resolve()
            .expect_err("missing file is an error");
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(err.to_string().contains("absent.jsonl"), "{err}");
    }

    // Without `-f`, the project's application is found at the top of its folder.
    #[test]
    fn without_a_file_the_projects_application_is_found() {
        crate::test_support::own_process();
        let dir = concinnity_testing::TempTree::new();
        crate::project::open_at(dir.path());
        let none = Target::default().find();
        let err = Target::default().resolve().unwrap_err();

        // One in a subfolder is not looked for, the assets folder among them.
        let config = "[\"AppConfig\",{\"name\":\"Arena\"}]\n";
        dir.write("assets/arena.jsonl", config);
        dir.write("src/arena.jsonl", config);
        let outside = Target::default().find();
        let app = dir.write("arena.jsonl", config);
        let found = Target::default().resolve();
        let named = Target {
            app: Some("Arena"),
            ..Target::default()
        }
        .resolve();
        crate::test_support::isolate_state_dir();

        assert_eq!(none.unwrap(), None);
        assert_eq!(outside.unwrap(), None);
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(
            err.to_string().contains("no application found here"),
            "{err}"
        );
        assert_eq!(found.unwrap(), app);
        assert_eq!(named.unwrap(), app);
    }
}
