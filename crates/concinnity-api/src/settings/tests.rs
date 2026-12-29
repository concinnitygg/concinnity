use std::num::NonZeroU32;

use concinnity_core::platform::Platform;
use concinnity_engine::launch::{GRAPHICS_API_VALUES, WINDOW_MODE_VALUES};
use concinnity_testing::TempTree;
use serde_json::{Value, json};

use super::*;

fn load(text: &str) -> std::io::Result<ToolSettings> {
    let dir = TempTree::new();
    dir.write(FILE, text.as_bytes());
    ToolSettings::load_in(dir.path())
}

#[test]
fn no_file_is_the_defaults() {
    let dir = TempTree::new();
    let settings = ToolSettings::load_in(dir.path()).unwrap();
    assert_eq!(settings, ToolSettings::default());
    assert!(ToolSettings::load_named(&dir.join(FILE)).is_err());
    assert!(settings.mcp && settings.open_browser && settings.install_tools);
    assert_eq!(settings.port, DEFAULT_PORT);
    assert_eq!(settings.preferences(), Preferences::default());
}

#[test]
fn a_file_sets_what_it_names_and_leaves_the_rest() {
    let settings = load(r#"{"mcp":false,"projects":["/work/arena"]}"#).unwrap();
    assert!(!settings.mcp);
    assert_eq!(settings.projects, [PathBuf::from("/work/arena")]);
    assert_eq!(settings.port, DEFAULT_PORT);
}

#[test]
fn a_file_that_does_not_hold_settings_is_named() {
    for text in [
        "{",
        r#"{"mcp":"yes"}"#,
        r#"{"prot":9000}"#,
        r#"{"theme":"mauve"}"#,
        r#"{"limit_fps":0}"#,
    ] {
        let refused = load(text).expect_err(text).to_string();
        assert!(refused.contains(FILE), "{refused}");
    }
}

// An earlier version's file is read until there is a newer one, which the next
// save writes.
#[test]
fn an_earlier_versions_file_is_read_until_one_is_saved() {
    let dir = TempTree::new();
    dir.write("config.json", r#"{"port":9100}"#);
    let mut settings = ToolSettings::load_in(dir.path()).unwrap();
    assert_eq!(settings.port, 9100);
    settings.port = 9200;
    settings.save(&dir.join(FILE)).unwrap();
    assert_eq!(ToolSettings::load_in(dir.path()).unwrap().port, 9200);
}

#[test]
fn the_schema_a_file_names_is_kept() {
    let dir = TempTree::new();
    let settings = load(&json!({ "$schema": SCHEMA_URL }).to_string()).unwrap();
    settings.save(&dir.join(FILE)).unwrap();
    let saved: Value = serde_json::from_slice(&std::fs::read(dir.join(FILE)).unwrap()).unwrap();
    assert_eq!(saved["$schema"], SCHEMA_URL);
    let plain = serde_json::to_value(ToolSettings::default()).unwrap();
    assert!(plain.get("$schema").is_none());
}

#[test]
fn a_flag_wins_over_a_setting_and_a_setting_over_the_default() {
    let dir = TempTree::new();
    let settings =
        load(r#"{"graphics_api":"vulkan","graphics_validation":false,"screenshots_dir":"shots"}"#)
            .unwrap();
    let unset = settings
        .launch_under(&LaunchArgs::NONE, dir.path())
        .unwrap();
    // The app's own menu may choose over it, so it is no flag.
    assert_eq!(unset.graphics_api, None);
    assert_eq!(settings.preferences().graphics_api, Some(Platform::Vulkan));
    assert_eq!(unset.graphics_validation, Some(false));
    assert_eq!(unset.screenshots_dir.as_deref(), Some("shots"));

    let mut flags = LaunchArgs::NONE;
    flags.set("graphics-validation", None).unwrap();
    flags.set("screenshots-dir", Some("mine")).unwrap();
    let flagged = settings.launch_under(&flags, dir.path()).unwrap();
    assert_eq!(flagged.graphics_validation, Some(true));
    assert_eq!(flagged.screenshots_dir.as_deref(), Some("mine"));

    let none = ToolSettings::default()
        .launch_under(&LaunchArgs::NONE, dir.path())
        .unwrap();
    assert_eq!(none, LaunchArgs::NONE);
}

#[test]
fn saved_settings_load_as_they_were() {
    let dir = TempTree::new();
    let settings = load(r#"{"port":9100,"graphics_validation":true,"max_memory_mb":512}"#).unwrap();
    settings.save(&dir.join("nested").join(FILE)).unwrap();
    assert_eq!(
        ToolSettings::load_named(&dir.join("nested").join(FILE)).unwrap(),
        settings
    );
}

#[cfg(unix)]
#[test]
fn a_linked_file_is_saved_where_the_link_leads() {
    let dir = TempTree::new();
    let target = dir.write("dotfiles/settings.json", "{}");
    let link = dir.join(FILE);
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let settings = load(r#"{"port":9100}"#).unwrap();
    settings.save(&link).unwrap();
    assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
    assert_eq!(ToolSettings::load_named(&target).unwrap(), settings);
}

// A choice the form offers is one the setting takes, and the launch flags that
// name the same things offer the same names.
#[test]
fn each_choice_is_a_value_its_setting_takes() {
    for field in FIELDS {
        let FieldKind::Choice { options } = field.kind else {
            continue;
        };
        for option in options {
            let text = json!({ field.name: option.value }).to_string();
            load(&text).expect(&text).check().expect(&text);
        }
        let names: Vec<&str> = options.iter().map(|o| o.value).collect();
        match field.name {
            "graphics_api" => assert_eq!(names, GRAPHICS_API_VALUES),
            "window_mode" => assert_eq!(names, WINDOW_MODE_VALUES),
            _ => {}
        }
    }
}

// The form says what an unset value means for each setting that can be unset.
#[test]
fn a_setting_that_can_be_unset_says_what_that_means() {
    let values = serde_json::to_value(ToolSettings::default()).unwrap();
    for field in FIELDS {
        assert_eq!(
            values[field.name].is_null(),
            !field.unset.is_empty(),
            "{}",
            field.name
        );
    }
}

#[test]
fn a_check_takes_blanks_as_unset() {
    let mut settings = load(
        r#"{"agent":" ","export_dir":"","agents":{"codex":{"path":"","model":" ","effort":""}}}"#,
    )
    .unwrap();
    settings.check().unwrap();
    assert_eq!((&settings.agent, &settings.export_dir), (&None, &None));
    assert_eq!(settings.agent_settings("codex"), AgentSettings::default());
}

#[test]
fn a_token_limit_is_none_until_set_and_never_nothing() {
    let limit = |text| load(text).map(|settings| settings.agent_token_limit);
    assert_eq!(limit("{}").unwrap(), None);
    assert_eq!(limit(r#"{"agent_token_limit":null}"#).unwrap(), None);
    let set = limit(r#"{"agent_token_limit":5000}"#).unwrap();
    assert_eq!(set, NonZeroU32::new(5000));
    assert!(limit(r#"{"agent_token_limit":0}"#).is_err());
}

#[test]
fn tasks_at_once_are_from_one_to_the_most() {
    for (workers, ok) in [
        (0, false),
        (1, true),
        (MOST_AGENT_WORKERS, true),
        (MOST_AGENT_WORKERS + 1, false),
    ] {
        let mut settings = ToolSettings {
            agent_workers: workers,
            ..ToolSettings::default()
        };
        assert_eq!(settings.check().is_ok(), ok, "{workers}");
    }
}

#[test]
fn an_earlier_versions_claude_settings_are_claude_codes_own() {
    let settings = load(r#"{"claude_path":"/opt/claude","agent_model":"sonnet"}"#).unwrap();
    let claude = settings.agent_settings("claude");
    assert_eq!(claude.path, Some(PathBuf::from("/opt/claude")));
    assert_eq!(claude.model.as_deref(), Some("sonnet"));
    let saved = serde_json::to_value(&settings).unwrap();
    assert!(saved.get("claude_path").is_none(), "{saved}");

    let set = load(r#"{"claude_path":"/old","agents":{"claude":{"path":"/new"}}}"#).unwrap();
    assert_eq!(
        set.agent_settings("claude").path,
        Some(PathBuf::from("/new"))
    );
}

#[test]
fn an_unknown_graphics_api_is_refused() {
    let refused = load(r#"{"graphics_api":"glide"}"#).unwrap_err().to_string();
    assert!(refused.contains(FILE), "{refused}");
    // One this tool knows but never renders with.
    let webgpu = r#"{"graphics_api":"webgpu"}"#;
    assert!(load(webgpu).unwrap().check().is_err());
    let project = TempTree::new();
    project.write(".concinnity/settings.json", webgpu);
    let refused = ToolSettings::default()
        .in_project(project.path())
        .unwrap_err();
    assert!(refused.contains("graphics_api"), "{refused}");
}

// A flag names a folder of the person's choosing, so it is taken as it is.
#[cfg(unix)]
#[test]
fn a_linked_folder_that_leads_out_is_refused_unless_a_flag_names_it() {
    let dir = TempTree::new();
    dir.write("arena/app.jsonl", "");
    dir.write("outside/kept", "");
    let project = dir.join("arena");
    for link in ["dist", "screenshots", "shots"] {
        std::os::unix::fs::symlink("../outside", project.join(link)).unwrap();
    }
    let default = ToolSettings::default();
    let refused = default.export_folder(&project).unwrap_err();
    assert!(refused.contains("--out"), "{refused}");
    let refused = default
        .launch_under(&LaunchArgs::NONE, &project)
        .unwrap_err();
    assert!(refused.contains("--screenshots-dir"), "{refused}");
    let linked = load(r#"{"screenshots_dir":"shots","export_dir":"packed"}"#).unwrap();
    assert_eq!(linked.export_folder(&project).as_deref(), Ok("packed"));
    assert!(linked.launch_under(&LaunchArgs::NONE, &project).is_err());
    let mut flags = LaunchArgs::NONE;
    flags.set("screenshots-dir", Some("shots")).unwrap();
    assert_eq!(linked.launch_under(&flags, &project), Ok(flags));
}

#[test]
fn only_folders_in_the_project_are_kept_out_of_git() {
    for (text, expected) in [
        ("{}", Some(vec!["screenshots", "dist"])),
        (
            r#"{"screenshots_dir":"shots","export_dir":"build/out"}"#,
            Some(vec!["shots", "build/out"]),
        ),
        (r#"{"export_dir":"../out"}"#, Some(vec!["screenshots"])),
        (r#"{"write_gitignore":false}"#, None),
    ] {
        let expected = expected.map(|names| names.into_iter().map(String::from).collect());
        assert_eq!(load(text).unwrap().ignored_folders(), expected, "{text}");
    }
}
