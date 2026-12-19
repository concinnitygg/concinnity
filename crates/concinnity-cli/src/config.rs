//! The tool's config: the person's settings for the server `cn serve`
//! and `cn mcp` run, in `config.json` in the per-user directory. A flag on
//! the command line wins over it, and it wins over the defaults.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use concinnity_engine::launch::LaunchArgs;

/// The file the config is kept in, in the tool's per-user folder.
pub(crate) const FILE: &str = "config.json";

/// The port the server listens on unless something names another.
pub(crate) const DEFAULT_PORT: u16 = 8777;

/// What one prompt's agents may spend together unless the config says
/// otherwise.
pub(crate) const DEFAULT_AGENT_BUDGET_USD: f64 = 3.0;

/// How many of a prompt's tasks run at once unless the config says otherwise.
pub(crate) const DEFAULT_AGENT_WORKERS: u8 = 2;

/// The most of a prompt's tasks that may run at once.
pub(crate) const MOST_AGENT_WORKERS: u8 = 4;

/// The tool's settings, each at its default when the file leaves it out.
#[derive(Debug, Clone, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct ToolConfig {
    /// Whether the server admits MCP clients.
    pub(crate) mcp: bool,
    /// The port the server listens on, or the next free one after it.
    pub(crate) port: u16,
    /// Whether a bare `cn` opens the page in a browser.
    pub(crate) open_browser: bool,
    /// Whether a session opened from the page installs the pinned shader tools
    /// it needs when this machine has none.
    pub(crate) install_tools: bool,
    /// Each agent program's own settings, by the program's id.
    pub(crate) agents: BTreeMap<String, AgentSettings>,
    /// The most one prompt's agents may spend together, in US dollars.
    pub(crate) agent_budget_usd: f64,
    /// How many of a prompt's tasks may run at once.
    pub(crate) agent_workers: u8,
    /// The id of the agent program the page's prompt runs, or the first one
    /// installed and signed in when unset.
    pub(crate) agent: Option<String>,
    /// The graphics API sessions render with, as `--graphics-api` names it.
    pub(crate) graphics_api: Option<String>,
    /// Whether sessions turn the graphics API's validation on or off.
    pub(crate) graphics_validation: Option<bool>,
    /// The project folders a session may open, beside the one the server
    /// started in.
    pub(crate) projects: Vec<PathBuf>,
    /// Claude Code's path and model, as an earlier version kept them: read
    /// from its file, moved into `agents` once loaded, and never written.
    #[serde(skip_serializing)]
    pub(crate) claude_path: Option<PathBuf>,
    #[serde(skip_serializing)]
    pub(crate) agent_model: Option<String>,
}

/// One agent program's settings, each unset by default.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct AgentSettings {
    /// Where the program is, when it is not where it is looked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) path: Option<PathBuf>,
    /// The model it runs, or its own default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) model: Option<String>,
    /// How hard it thinks, as the program names it, or its own default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) effort: Option<String>,
}

impl Default for ToolConfig {
    fn default() -> Self {
        Self {
            mcp: true,
            port: DEFAULT_PORT,
            open_browser: true,
            install_tools: true,
            agents: BTreeMap::new(),
            agent_budget_usd: DEFAULT_AGENT_BUDGET_USD,
            agent_workers: DEFAULT_AGENT_WORKERS,
            agent: None,
            graphics_api: None,
            graphics_validation: None,
            projects: Vec::new(),
            claude_path: None,
            agent_model: None,
        }
    }
}

/// How a setting is edited.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum FieldKind {
    /// On or off.
    Flag,
    /// A port number.
    Port,
    /// An amount in US dollars.
    Usd,
    /// A whole number from 1 to `most`.
    Count { most: u8 },
    /// Where each agent program is, which the form lists from the programs
    /// the server knows.
    Programs,
}

/// Where a form shows a setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Section {
    /// The server's own settings.
    General,
    /// The third-party tools the server installs.
    Vendor,
    /// The agent the page's prompt runs.
    Agent,
}

/// One setting of the config, as a form shows it.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct Field {
    /// Its key in the file.
    pub(crate) name: &'static str,
    pub(crate) label: &'static str,
    pub(crate) description: &'static str,
    pub(crate) kind: FieldKind,
    /// Whether a running server takes a change at once, rather than at its
    /// next start.
    pub(crate) live: bool,
    pub(crate) section: Section,
}

/// The settings a form shows, in its order.
pub(crate) const FIELDS: &[Field] = &[
    Field {
        name: "mcp",
        label: "MCP clients",
        description: "Admit MCP clients, such as an agent that runs cn mcp.",
        kind: FieldKind::Flag,
        live: true,
        section: Section::General,
    },
    Field {
        name: "port",
        label: "Port",
        description: "The port the server listens on, or the next free one after it.",
        kind: FieldKind::Port,
        live: false,
        section: Section::General,
    },
    Field {
        name: "open_browser",
        label: "Open a browser",
        description: "Open this page when a bare cn starts the server.",
        kind: FieldKind::Flag,
        live: false,
        section: Section::General,
    },
    Field {
        name: "install_tools",
        label: "Install shader tools",
        description: "Download the pinned shader compiler when a session opened from the page needs it and this machine has none.",
        kind: FieldKind::Flag,
        live: true,
        section: Section::Vendor,
    },
    Field {
        name: "agents",
        label: "Agent programs",
        description: "Where each agent program is. Leave one empty to look on PATH and where its installer puts it.",
        kind: FieldKind::Programs,
        live: true,
        section: Section::Agent,
    },
    Field {
        name: "agent_budget_usd",
        label: "Budget per prompt",
        description: "The most one prompt's agents may spend together, in US dollars.",
        kind: FieldKind::Usd,
        live: true,
        section: Section::Agent,
    },
    Field {
        name: "agent_workers",
        label: "Tasks at once",
        description: "How many of a prompt's tasks may run at the same time, each with an agent of its own.",
        kind: FieldKind::Count {
            most: MOST_AGENT_WORKERS,
        },
        live: true,
        section: Section::Agent,
    },
];

/// Where the person's config is kept, `None` when this machine has no
/// per-user directory.
pub(crate) fn path() -> Option<PathBuf> {
    crate::per_user::dir().map(|dir| dir.join(FILE))
}

/// Where the config is kept: the file `named` on the command line, else the
/// person's.
pub(crate) fn kept_at(named: Option<&Path>) -> Option<PathBuf> {
    named.map(Path::to_path_buf).or_else(path)
}

impl ToolConfig {
    /// The person's config, or the defaults when there is none.
    ///
    /// # Errors
    ///
    /// When the file is there but cannot be read or is not a config.
    pub(crate) fn load() -> io::Result<Self> {
        match path() {
            Some(path) => Self::load_from(&path),
            None => Ok(Self::default()),
        }
    }

    /// Keep this config in the file at `path`, or the one it links to.
    ///
    /// # Errors
    ///
    /// When the file cannot be written.
    pub(crate) fn save(&self, path: &Path) -> io::Result<()> {
        let mut text = serde_json::to_string_pretty(self).map_err(io::Error::other)?;
        text.push('\n');
        // Written where a link leads, so the link stays.
        let target = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        crate::per_user::write_private(&target, text.as_bytes()).map_err(|e| at(path, &e))
    }

    /// The config in the file at `path`, which has to be there.
    ///
    /// # Errors
    ///
    /// When the file cannot be read or is not a config.
    pub(crate) fn load_named(path: &Path) -> io::Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| at(path, &e))?;
        let mut config: Self = serde_json::from_str(&text).map_err(|e| at(path, &e))?;
        config.adopt_earlier();
        Ok(config)
    }

    // Take an earlier version's Claude Code settings as Claude Code's own,
    // unless the config sets them there already.
    fn adopt_earlier(&mut self) {
        let (path, model) = (self.claude_path.take(), self.agent_model.take());
        if path.is_none() && model.is_none() {
            return;
        }
        let claude = self.agents.entry("claude".to_string()).or_default();
        claude.path = claude.path.take().or(path);
        claude.model = claude.model.take().or(model);
    }

    // The config at `path`, or the defaults when there is no file.
    fn load_from(path: &Path) -> io::Result<Self> {
        if path.try_exists().map_err(|e| at(path, &e))? {
            Self::load_named(path)
        } else {
            Ok(Self::default())
        }
    }

    /// Check the agent's settings, taking a blank program, path, model or
    /// effort as none.
    ///
    /// # Errors
    ///
    /// When the budget is not a positive amount, or the tasks at once are
    /// not from 1 to the most; what is blank is unset first all the same.
    pub(crate) fn check_agent(&mut self) -> Result<(), String> {
        self.agent = self.agent.as_deref().and_then(unblank);
        for settings in self.agents.values_mut() {
            settings.path = settings
                .path
                .take()
                .filter(|path| !path.as_os_str().is_empty());
            settings.model = settings.model.as_deref().and_then(unblank);
            settings.effort = settings.effort.as_deref().and_then(unblank);
        }
        if !(self.agent_budget_usd.is_finite() && self.agent_budget_usd > 0.0) {
            return Err(format!(
                "{FILE}: agent_budget_usd must be more than 0, not {}",
                self.agent_budget_usd
            ));
        }
        if !(1..=MOST_AGENT_WORKERS).contains(&self.agent_workers) {
            return Err(format!(
                "{FILE}: agent_workers must be from 1 to {MOST_AGENT_WORKERS}, not {}",
                self.agent_workers
            ));
        }
        Ok(())
    }

    /// The settings of the agent program `id`, each unset when the config
    /// names none.
    pub(crate) fn agent_settings(&self, id: &str) -> AgentSettings {
        self.agents.get(id).cloned().unwrap_or_default()
    }

    /// The launch `flags` asks for, with what they leave out taken from here.
    ///
    /// # Errors
    ///
    /// When the config names a graphics API this tool does not know.
    pub(crate) fn launch_under(&self, flags: &LaunchArgs) -> Result<LaunchArgs, String> {
        let mut launch = flags.clone();
        if launch.graphics_api.is_none()
            && let Some(api) = &self.graphics_api
        {
            launch
                .set("graphics-api", Some(api))
                .map_err(|e| format!("{FILE}: {e}"))?;
        }
        launch.graphics_validation = launch.graphics_validation.or(self.graphics_validation);
        Ok(launch)
    }
}

/// `text` trimmed, or none when that leaves nothing.
pub(crate) fn unblank(text: &str) -> Option<String> {
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn at(path: &Path, e: &dyn std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{}: {e}", path.display()),
    )
}

#[cfg(test)]
mod tests {
    use concinnity_core::platform::Platform;
    use concinnity_testing::TempTree;

    use super::*;

    fn load(text: &str) -> io::Result<ToolConfig> {
        let dir = TempTree::new();
        dir.write(FILE, text.as_bytes());
        ToolConfig::load_from(&dir.join(FILE))
    }

    #[test]
    fn no_file_is_the_defaults() {
        let dir = TempTree::new();
        let config = ToolConfig::load_from(&dir.join(FILE)).unwrap();
        assert_eq!(config, ToolConfig::default());
        assert!(ToolConfig::load_named(&dir.join(FILE)).is_err());
        assert!(config.mcp && config.open_browser && config.install_tools);
        assert_eq!(config.port, DEFAULT_PORT);
    }

    #[test]
    fn a_file_sets_what_it_names_and_leaves_the_rest() {
        let config = load(r#"{"mcp":false,"projects":["/work/arena"]}"#).unwrap();
        assert!(!config.mcp);
        assert_eq!(config.projects, [PathBuf::from("/work/arena")]);
        assert_eq!(config.port, DEFAULT_PORT);
    }

    #[test]
    fn a_file_that_is_not_a_config_is_named() {
        for text in ["{", r#"{"mcp":"yes"}"#, r#"{"prot":9000}"#] {
            let refused = load(text).expect_err(text).to_string();
            assert!(refused.contains(FILE), "{refused}");
        }
    }

    #[test]
    fn a_flag_wins_over_the_config_and_the_config_over_the_default() {
        let config = load(r#"{"graphics_api":"vulkan","graphics_validation":false}"#).unwrap();
        let unset = config.launch_under(&LaunchArgs::NONE).unwrap();
        assert_eq!(unset.graphics_api, Some(Platform::Vulkan));
        assert_eq!(unset.graphics_validation, Some(false));

        let mut flags = LaunchArgs::NONE;
        flags.set("graphics-validation", None).unwrap();
        let flagged = config.launch_under(&flags).unwrap();
        assert_eq!(flagged.graphics_validation, Some(true));

        let none = ToolConfig::default()
            .launch_under(&LaunchArgs::NONE)
            .unwrap();
        assert_eq!(none, LaunchArgs::NONE);
    }

    #[test]
    fn a_saved_config_loads_as_it_was() {
        let dir = TempTree::new();
        let config = load(r#"{"port":9100,"graphics_validation":true}"#).unwrap();
        config.save(&dir.join("nested").join(FILE)).unwrap();
        assert_eq!(
            ToolConfig::load_named(&dir.join("nested").join(FILE)).unwrap(),
            config
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_config_is_saved_where_the_link_leads() {
        let dir = TempTree::new();
        let target = dir.write("dotfiles/config.json", "{}");
        let link = dir.join(FILE);
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let config = load(r#"{"port":9100}"#).unwrap();
        config.save(&link).unwrap();
        assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(ToolConfig::load_named(&target).unwrap(), config);
    }

    #[test]
    fn each_field_names_a_setting_in_the_files_order() {
        let values = serde_json::to_value(ToolConfig::default()).unwrap();
        let keys: Vec<&str> = values
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let named: Vec<&str> = FIELDS.iter().map(|field| field.name).collect();
        assert_eq!(keys[..named.len()], named);
    }

    #[test]
    fn the_agent_settings_take_blanks_as_unset_and_refuse_a_budget_of_nothing() {
        let mut config = load(
            r#"{"agent":" ","agents":{"codex":{"path":"","model":" ","effort":""}},"agent_budget_usd":0.5}"#,
        )
        .unwrap();
        config.check_agent().unwrap();
        assert_eq!(config.agent, None);
        assert_eq!(config.agent_settings("codex"), AgentSettings::default());
        assert!((config.agent_budget_usd - 0.5).abs() < f64::EPSILON);
        for budget in [0.0, -1.0] {
            config.agent_budget_usd = budget;
            assert!(config.check_agent().is_err(), "{budget}");
        }
    }

    #[test]
    fn tasks_at_once_are_from_one_to_the_most() {
        for (workers, ok) in [
            (0, false),
            (1, true),
            (MOST_AGENT_WORKERS, true),
            (9, false),
        ] {
            let mut config = ToolConfig {
                agent_workers: workers,
                ..ToolConfig::default()
            };
            assert_eq!(config.check_agent().is_ok(), ok, "{workers}");
        }
    }

    #[test]
    fn an_earlier_versions_claude_settings_are_claude_codes_own() {
        let config = load(r#"{"claude_path":"/opt/claude","agent_model":"sonnet"}"#).unwrap();
        let claude = config.agent_settings("claude");
        assert_eq!(claude.path, Some(PathBuf::from("/opt/claude")));
        assert_eq!(claude.model.as_deref(), Some("sonnet"));
        let saved = serde_json::to_value(&config).unwrap();
        assert!(saved.get("claude_path").is_none(), "{saved}");

        let set = load(r#"{"claude_path":"/old","agents":{"claude":{"path":"/new"}}}"#).unwrap();
        assert_eq!(
            set.agent_settings("claude").path,
            Some(PathBuf::from("/new"))
        );
    }

    #[test]
    fn an_unknown_graphics_api_is_refused() {
        let config = load(r#"{"graphics_api":"glide"}"#).unwrap();
        let refused = config.launch_under(&LaunchArgs::NONE).unwrap_err();
        assert!(refused.starts_with(FILE), "{refused}");
    }
}
