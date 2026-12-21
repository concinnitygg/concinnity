//! Which file a subcommand operates on.

use std::path::{Path, PathBuf};

use concinnity_cook::authoring::world::APP_JSONL;

use crate::command::app::{apps_under, no_application, select, stays_under};

/// What a command was pointed at: a file named with `-f`, or the project's
/// application, picked by `--app` when there are several.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Target<'a> {
    pub(crate) file: Option<&'a str>,
    pub(crate) app: Option<&'a str>,
}

impl<'a> Target<'a> {
    /// The file at `file`.
    pub(crate) fn file(file: &'a str) -> Self {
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
    pub(crate) fn resolve(self) -> std::io::Result<PathBuf> {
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
    pub(crate) fn find(self) -> std::io::Result<Option<PathBuf>> {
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
        let apps = apps_under(&crate::project::root_or_cwd());
        Ok(select(apps, self.app, &folder)?.map(|app| app.path))
    }

    /// [`resolve`](Self::resolve) for a command that changes the file.
    ///
    /// # Errors
    ///
    /// As for [`resolve`](Self::resolve) and
    /// [`find_to_change`](Self::find_to_change), and when the project's
    /// `app.jsonl` is a link to nothing.
    pub(crate) fn resolve_to_change(self) -> std::io::Result<PathBuf> {
        if let Some(path) = self.find_to_change()? {
            return Ok(path);
        }
        // A link there says more than that no application was found.
        let app = crate::project::root_or_cwd().join(APP_JSONL);
        stays_under(&crate::project::folder_or_cwd(), &app)?;
        Err(no_application())
    }

    /// [`find`](Self::find) for a command that changes the file. A `-f` path is
    /// the caller's choice, links and all; a file found is not.
    ///
    /// # Errors
    ///
    /// As for [`find`](Self::find), and when a link leads the application's
    /// file out of the project.
    pub(crate) fn find_to_change(self) -> std::io::Result<Option<PathBuf>> {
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

    // Without `-f`, the project's application is found in its assets folder.
    #[test]
    fn without_a_file_the_projects_application_is_found() {
        crate::test_support::own_process();
        let dir = concinnity_testing::TempTree::new();
        crate::project::open_at(dir.path());
        let none = Target::default().find();
        let err = Target::default().resolve().unwrap_err();

        // One at the top of the project, or in a subfolder, is not looked for.
        let config = "[\"AppConfig\",{\"name\":\"Arena\"}]\n";
        dir.write("app.jsonl", config);
        dir.write("assets/parts/arena.jsonl", config);
        let outside = Target::default().find();
        let app = dir.write("assets/arena.jsonl", config);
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
        assert!(err.to_string().contains("no assets/ folder"), "{err}");
        assert_eq!(found.unwrap(), app);
        assert_eq!(named.unwrap(), app);
    }

    #[cfg(unix)]
    #[test]
    fn an_application_a_link_leads_out_is_read_but_not_changed() {
        use std::os::unix::fs::symlink;

        crate::test_support::own_process();
        let dir = concinnity_testing::TempTree::new();
        let text = "[\"AppConfig\",{\"name\":\"Arena\"}]\n[\"Window\",{\"$id\":\"hud\"}]\n";
        dir.write("outside/arena.jsonl", text);
        for (project, link, to) in [
            ("folder", "assets", "../outside"),
            ("file", "assets/arena.jsonl", "../../outside/arena.jsonl"),
        ] {
            let root = dir.join(project);
            std::fs::create_dir_all(root.join(link).parent().unwrap()).unwrap();
            symlink(to, root.join(link)).unwrap();
            crate::project::open_at(&root);
            let read = Target::default().resolve();
            let changed = Target::default().resolve_to_change();
            let added =
                crate::command::add(Target::default(), None, &["Logger".to_string()], None, None);
            let removed = crate::command::rm(Target::default(), "hud");
            let path = read.as_ref().unwrap().to_string_lossy().into_owned();
            let named = Target::file(&path).resolve_to_change();
            let window = ["Window".to_string()];
            crate::command::add(Target::file(&path), Some(project), &window, None, None).unwrap();
            let there = std::fs::read_to_string(dir.join("outside/arena.jsonl")).unwrap();
            crate::command::rm(Target::file(&path), project).unwrap();
            crate::test_support::isolate_state_dir();
            assert!(there.contains(&format!("\"{project}\"")), "{there}");

            let err = changed.unwrap_err().to_string();
            assert!(
                err.contains("leads out of") && err.contains("`-f`"),
                "{err}"
            );
            assert!(added.is_err() && removed.is_err(), "{project}");
            assert_eq!(named.unwrap(), read.unwrap());
            assert!(root.join(link).is_symlink(), "{project}");
        }
        let outside = dir.join("outside");
        assert_eq!(
            std::fs::read_to_string(outside.join("arena.jsonl")).unwrap(),
            text
        );
        assert_eq!(std::fs::read_dir(outside).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn an_application_linked_inside_the_project_is_changed_where_it_is() {
        use std::os::unix::fs::symlink;

        crate::test_support::own_process();
        let dir = concinnity_testing::TempTree::new();
        dir.write(
            "assets/shared/real.jsonl",
            "[\"AppConfig\",{\"name\":\"Arena\"}]\n",
        );
        let app = dir.join("assets").join(APP_JSONL);
        symlink("shared/real.jsonl", &app).unwrap();
        crate::project::open_at(dir.path());
        let window = ["Window".to_string()];
        let added = crate::command::add(Target::default(), Some("hud"), &window, None, None);
        let there = std::fs::read_to_string(dir.join("assets/shared/real.jsonl")).unwrap();
        let removed = crate::command::rm(Target::default(), "hud");
        crate::test_support::isolate_state_dir();

        added.unwrap();
        removed.unwrap();
        assert!(there.contains("\"hud\""), "{there}");
        assert!(app.is_symlink());
        let now = std::fs::read_to_string(dir.join("assets/shared/real.jsonl")).unwrap();
        assert!(!now.contains("\"hud\""), "{now}");
    }

    #[cfg(unix)]
    #[test]
    fn an_app_file_linked_to_nothing_is_named() {
        crate::test_support::own_process();
        let dir = concinnity_testing::TempTree::new();
        let app = dir.write("assets/x", "").with_file_name(APP_JSONL);
        std::os::unix::fs::symlink("gone.jsonl", &app).unwrap();
        crate::project::open_at(dir.path());
        let link = app.to_string_lossy().into_owned();
        let found = crate::command::rm(Target::default(), "hud");
        let named = crate::command::rm(Target::file(&link), "hud");
        crate::test_support::isolate_state_dir();
        for refused in [found, named] {
            let err = refused.unwrap_err().to_string();
            assert!(err.contains("app.jsonl is a link to nothing"), "{err}");
        }
    }
}
