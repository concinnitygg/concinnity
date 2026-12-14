use concinnity_cook::authoring::world::APP_JSONL;
use std::path::Path;

use crate::cli::DEFAULT_EXPORT_DIR;
use crate::command::app::apps_under;
use crate::command::skill::SkillTarget;
use concinnity_engine::launch::DEFAULT_SCREENSHOTS_DIR;
use concinnity_host::store::paths::GENERATED;

// The starter application's assets after its AppConfig. Everything else is
// injected at build time.
const STARTER_ASSETS: &str = r#"["TextLabel",{"$id":"hello_world","content":"Hello, world!","centered":true}]
"#;

/// Create a new project in a new directory at `path`, with the skill for each
/// of `skills`.
pub(crate) fn new(path: &Path, skills: &[SkillTarget]) -> std::io::Result<()> {
    // A pre-existing empty directory is a valid target; one that already holds
    // an application is not.
    if let Some(app) = apps_under(path).first() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!(
                "'{}' already contains the application '{}' in {}",
                path.display(),
                app.name,
                app.path.display()
            ),
        ));
    }
    std::fs::create_dir_all(path)?;
    println!("Created directory '{}'", path.display());
    init_in_dir(path, skills)
}

/// Create a new project in the working directory, with the skill for each of
/// `skills`.
pub(crate) fn init(skills: &[SkillTarget]) -> std::io::Result<()> {
    init_in_dir(Path::new("."), skills)
}

/// The `AppConfig` line that starts an application in `dir`, named after it.
pub(super) fn app_config_line(dir: &Path) -> String {
    let name = std::fs::canonicalize(dir)
        .ok()
        .and_then(|dir| dir.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default();
    serde_json::json!(["AppConfig", {"name": name}]).to_string()
}

// Write the starter application into `dir` and run an initial build. The
// skills go first, so they land beside an existing application too and
// survive a failed build.
fn init_in_dir(dir: &Path, skills: &[SkillTarget]) -> std::io::Result<()> {
    for &target in skills {
        super::skill::write(dir, target)?;
    }
    if let Some(app) = apps_under(dir).first() {
        println!(
            "{} already declares the application '{}', skipping init",
            app.path.display(),
            app.name
        );
        return Ok(());
    }
    let app_path = dir.join(APP_JSONL);
    if app_path.exists() {
        println!("{} already exists, skipping init", app_path.display());
        return Ok(());
    }

    write_starter(&app_path, dir)?;
    println!("Created {}", app_path.display());
    write_gitignore(dir)?;

    crate::authoring::build_world_file(&app_path)
}

/// Write the starter application to `app_path`, named after `dir`, for a
/// caller that has checked `dir` declares no application yet. Nothing is
/// built.
fn write_starter(app_path: &Path, dir: &Path) -> std::io::Result<()> {
    let text = format!("{}\n{STARTER_ASSETS}", app_config_line(dir));
    std::fs::write(app_path, text)
}

/// Leave out what the tools write when `dir` has no `.gitignore` yet.
fn write_gitignore(dir: &Path) -> std::io::Result<()> {
    let path = dir.join(".gitignore");
    if path.exists() {
        return Ok(());
    }
    std::fs::write(path, gitignore())
}

fn gitignore() -> String {
    let dirs = [DEFAULT_SCREENSHOTS_DIR, DEFAULT_EXPORT_DIR];
    let mut text = String::new();
    for name in GENERATED.iter().chain(&dirs) {
        text.push('/');
        text.push_str(name);
        text.push('\n');
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    // Only the paths that stop before the initial build are exercised here;
    // a successful `cn new` runs the full compile pipeline.

    #[test]
    fn new_refuses_a_directory_that_already_has_an_application() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("arena.jsonl"),
            "[\"AppConfig\",{\"name\":\"Arena\"}]\n",
        )
        .unwrap();

        let err = new(dir.path(), &SkillTarget::ALL).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert!(err.to_string().contains("Arena"), "got: {err}");
    }

    #[test]
    fn the_gitignore_leaves_out_what_the_tools_write() {
        let text = gitignore();
        for name in [
            "/data",
            "/cook-lock.json",
            "/cache",
            "/settings",
            "/screenshots",
            "/dist",
        ] {
            assert!(text.lines().any(|line| line == name), "{name}: {text}");
        }
        assert!(!text.contains("jsonl"));
    }

    #[test]
    fn an_existing_gitignore_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(".gitignore");
        std::fs::write(&path, "mine\n").unwrap();
        write_gitignore(dir.path()).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine\n");
    }

    #[test]
    fn init_in_dir_skips_when_an_application_exists() {
        let dir = tempfile::tempdir().unwrap();
        let app = dir.path().join("arena.jsonl");
        let text = "[\"AppConfig\",{\"name\":\"Arena\"}]\n";
        std::fs::write(&app, text).unwrap();

        init_in_dir(dir.path(), &[]).unwrap();
        assert_eq!(std::fs::read_to_string(&app).unwrap(), text);
        assert!(!dir.path().join(APP_JSONL).exists());
    }

    #[test]
    fn new_writes_no_skill_into_a_directory_it_refuses() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join(APP_JSONL),
            "[\"AppConfig\",{\"name\":\"Taken\"}]\n",
        )
        .unwrap();

        assert!(new(dir.path(), &SkillTarget::ALL).is_err());
        assert!(!dir.path().join(".claude").exists());
        assert!(!dir.path().join(".agents").exists());
    }

    #[test]
    fn init_in_dir_writes_the_skill_beside_an_existing_application() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("arena.jsonl"),
            "[\"AppConfig\",{\"name\":\"Arena\"}]\n",
        )
        .unwrap();

        init_in_dir(dir.path(), &SkillTarget::ALL).unwrap();
        for target in SkillTarget::ALL {
            assert!(crate::command::skill::path_in(dir.path(), target).is_file());
        }
        assert!(!dir.path().join(APP_JSONL).exists());
    }

    #[test]
    fn init_in_dir_leaves_an_existing_app_file_alone() {
        let dir = tempfile::tempdir().unwrap();
        let app = dir.path().join(APP_JSONL);
        std::fs::write(&app, "[\"Logger\",{\"$id\":\"keep\"}]\n").unwrap();

        init_in_dir(dir.path(), &[]).unwrap();
        let content = std::fs::read_to_string(&app).unwrap();
        assert!(content.contains("\"keep\""), "got: {content}");
    }

    #[test]
    fn the_starter_app_config_is_named_after_its_directory() {
        let parent = tempfile::tempdir().unwrap();
        let dir = parent.path().join("my-app");
        std::fs::create_dir(&dir).unwrap();
        assert_eq!(app_config_line(&dir), r#"["AppConfig",{"name":"my-app"}]"#);
    }
}
