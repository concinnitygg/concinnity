//! The tool's config: the person's settings for the server `cn serve`
//! and `cn mcp` run, in `config.json` in the per-user directory. A flag on
//! the command line wins over it, and it wins over the defaults.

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
    /// The `claude` program the page's agent runs, when it is not where it is
    /// looked for.
    pub(crate) claude_path: Option<PathBuf>,
    /// The most one prompt's agents may spend together, in US dollars.
    pub(crate) agent_budget_usd: f64,
    /// The model the page's agents run, or their own default when unset.
    pub(crate) agent_model: Option<String>,
    /// The graphics API sessions render with, as `--graphics-api` names it.
    pub(crate) graphics_api: Option<String>,
    /// Whether sessions turn the graphics API's validation on or off.
    pub(crate) graphics_validation: Option<bool>,
    /// The project folders a session may open, beside the one the server
    /// started in.
    pub(crate) projects: Vec<PathBuf>,
}

impl Default for ToolConfig {
    fn default() -> Self {
        Self {
            mcp: true,
            port: DEFAULT_PORT,
            open_browser: true,
            install_tools: true,
            claude_path: None,
            agent_budget_usd: DEFAULT_AGENT_BUDGET_USD,
            agent_model: None,
            graphics_api: None,
            graphics_validation: None,
            projects: Vec::new(),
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
    /// A file on this machine, or none.
    Path,
    /// A line of text, or none.
    Text,
    /// An amount in US dollars.
    Usd,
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
        name: "claude_path",
        label: "Claude Code",
        description: "The claude program the prompt runs. Leave it empty to look on PATH and where its installer puts it.",
        kind: FieldKind::Path,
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
        name: "agent_model",
        label: "Model",
        description: "The model the prompt's agents run, such as sonnet or haiku. Leave it empty for the agent's default.",
        kind: FieldKind::Text,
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
        serde_json::from_str(&text).map_err(|e| at(path, &e))
    }

    // The config at `path`, or the defaults when there is no file.
    fn load_from(path: &Path) -> io::Result<Self> {
        if path.try_exists().map_err(|e| at(path, &e))? {
            Self::load_named(path)
        } else {
            Ok(Self::default())
        }
    }

    /// Check the agent's settings, taking a blank path or model as none.
    ///
    /// # Errors
    ///
    /// When the budget is not a positive amount.
    pub(crate) fn check_agent(&mut self) -> Result<(), String> {
        if !(self.agent_budget_usd.is_finite() && self.agent_budget_usd > 0.0) {
            return Err(format!(
                "{FILE}: agent_budget_usd must be more than 0, not {}",
                self.agent_budget_usd
            ));
        }
        if self
            .claude_path
            .as_ref()
            .is_some_and(|path| path.as_os_str().is_empty())
        {
            self.claude_path = None;
        }
        if self
            .agent_model
            .as_ref()
            .is_some_and(|model| model.trim().is_empty())
        {
            self.agent_model = None;
        }
        Ok(())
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
        let mut config =
            load(r#"{"claude_path":"","agent_model":" ","agent_budget_usd":0.5}"#).unwrap();
        config.check_agent().unwrap();
        assert_eq!(config.claude_path, None);
        assert_eq!(config.agent_model, None);
        assert!((config.agent_budget_usd - 0.5).abs() < f64::EPSILON);
        for budget in [0.0, -1.0] {
            config.agent_budget_usd = budget;
            assert!(config.check_agent().is_err(), "{budget}");
        }
    }

    #[test]
    fn an_unknown_graphics_api_is_refused() {
        let config = load(r#"{"graphics_api":"glide"}"#).unwrap();
        let refused = config.launch_under(&LaunchArgs::NONE).unwrap_err();
        assert!(refused.starts_with(FILE), "{refused}");
    }
}
