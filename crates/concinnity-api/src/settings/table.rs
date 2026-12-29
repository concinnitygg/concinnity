//! The table of every setting: the one place each is described. The struct the
//! tool reads, the page's form, the JSON schema and the docs page all come
//! from it.

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::path::PathBuf;

use concinnity_core::platform::Platform;
use concinnity_engine::launch::DEFAULT_SCREENSHOTS_DIR;
use concinnity_engine::window::WindowMode;

use super::field::{Choice, Field, FieldKind, Role, Scope, Tab};
use super::{AgentSettings, DEFAULT_EXPORT_DIR, MOST_AGENT_WORKERS, Theme};
use crate::bundle::BundleFormat;

// Each entry is `name: type = default, "description" { the rest of its Field }`.
macro_rules! settings {
    ($($name:ident: $ty:ty = $default:expr, $description:literal { $($key:ident: $value:expr),* $(,)? })*) => {
        /// The tool's settings, each at its default when the file leaves it out.
        #[derive(Debug, Clone, PartialEq, serde::Deserialize, serde::Serialize)]
        #[serde(default, deny_unknown_fields)]
        pub struct ToolSettings {
            /// The schema an editor checks the file against, kept as it is.
            #[serde(rename = "$schema", skip_serializing_if = "Option::is_none")]
            pub schema: Option<String>,
            $(#[doc = $description] pub $name: $ty,)*
            /// Claude Code's path and model, as an earlier version kept them:
            /// read from its file, moved into `agents` once loaded, and never
            /// written.
            #[serde(skip_serializing)]
            pub claude_path: Option<PathBuf>,
            /// The model, kept and moved as `claude_path` is.
            #[serde(skip_serializing)]
            pub agent_model: Option<String>,
        }

        impl Default for ToolSettings {
            fn default() -> Self {
                Self {
                    schema: None,
                    $($name: $default,)*
                    claude_path: None,
                    agent_model: None,
                }
            }
        }

        /// Every setting, in the order the form shows them.
        pub(crate) const FIELDS: &[Field] = &[
            $(Field {
                name: stringify!($name),
                description: $description,
                $($key: $value,)*
                ..Field::COMMON
            },)*
        ];
    };
}

const fn choice(value: &'static str, label: &'static str) -> Choice {
    Choice { value, label }
}

settings! {
    port: u16 = super::DEFAULT_PORT,
    "The port the server listens on, or the next free one after it." {
        label: "Port",
        kind: FieldKind::Port,
        live: false,
    }
    mcp: bool = true,
    "Admit MCP clients, such as an agent that runs `cn mcp`." {
        label: "MCP clients",
    }
    open_browser: bool = true,
    "Open the server's page when a bare `cn` starts the server." {
        label: "Open a browser",
        live: false,
    }
    theme: Theme = Theme::System,
    "How the server's page looks." {
        label: "Theme",
        kind: FieldKind::Choice {
            options: &[
                choice("system", "Match the system"),
                choice("light", "Light"),
                choice("dark", "Dark"),
            ],
        },
    }
    write_gitignore: bool = true,
    "Write a `.gitignore` for the screenshots and export folders when `cn add`, an upload or an agent starts an application in a folder that has none." {
        label: "Write .gitignore",
    }
    assets_dir: Option<String> = None,
    "The folder at the top of the project that holds what its apps are made of: the files they include and name. Changing it moves no files." {
        label: "Assets folder",
        kind: FieldKind::FolderName,
        unset: super::DEFAULT_ASSETS_DIR,
        scope: Scope::ProjectOnly,
    }
    agents: BTreeMap<String, AgentSettings> = BTreeMap::new(),
    "Where each agent program is. Leave one empty to look on `PATH` and where its installer puts it." {
        label: "Agent programs",
        kind: FieldKind::Programs,
        tab: Tab::Agent,
    }
    agent: Option<String> = None,
    "The id of the agent program the prompt runs, picked in the prompt bar." {
        label: "Agent",
        kind: FieldKind::Program,
        unset: "The first one installed and signed in",
        tab: Tab::Agent,
        shown: false,
    }
    agent_token_limit: Option<NonZeroU32> = None,
    "The most tokens one prompt's agents may use together: what they read afresh and what they write. A prompt that reaches it is stopped. Leave it empty for no limit." {
        label: "Token limit per prompt",
        kind: FieldKind::Limit { unit: "tokens" },
        unset: "No limit",
        tab: Tab::Agent,
    }
    agent_workers: u8 = super::DEFAULT_AGENT_WORKERS,
    "How many of a prompt's tasks may run at the same time, each with an agent of its own." {
        label: "Tasks at once",
        kind: FieldKind::Count { most: MOST_AGENT_WORKERS },
        tab: Tab::Agent,
    }
    agent_sandbox: bool = true,
    "Run the commands agents start, such as a project's tests and builds, in their agent program's own sandbox: they write in the project alone, never in its `.git` folder, and reach no network. Where the sandbox cannot run, as on Windows, agents run no commands. Off, commands run on every machine, reach the network and can write anywhere your account can, and agents can search and read the web. The Undo never takes back what a command changed." {
        label: "Sandbox agent commands",
        tab: Tab::Agent,
    }
    undo_keep_days: u16 = super::DEFAULT_UNDO_KEEP_DAYS,
    "How many days after a prompt ends its changes can still be undone. Older ones are cleared when a prompt ends and when the storage is shown; the prompts themselves are kept. 0 keeps them for as long as the last 20 prompts are." {
        label: "Keep Undo for",
        kind: FieldKind::Days,
        tab: Tab::Storage,
    }
    window_mode: Option<WindowMode> = None,
    "How an app's window opens when its `Window` names no `mode`. A choice saved in the app's own settings menu still wins." {
        label: "Window",
        kind: FieldKind::Choice {
            options: &[
                choice("windowed", "Windowed"),
                choice("fullscreen", "Fullscreen"),
                choice("borderless", "Borderless"),
            ],
        },
        unset: "Default (windowed)",
        tab: Tab::Apps,
        role: Role::Default,
        scope: Scope::Project,
    }
    hud: bool = true,
    "Start with the stats HUD shown, in an app that has one and does not say itself." {
        label: "Stats HUD",
        tab: Tab::Apps,
        role: Role::Default,
        scope: Scope::Project,
    }
    graphics_api: Option<Platform> = None,
    "The graphics API apps render with, where this machine has it. A choice saved in the app's own settings menu still wins." {
        label: "Graphics API",
        kind: FieldKind::Choice {
            options: &[
                choice("metal", "Metal"),
                choice("directx", "DirectX 12"),
                choice("vulkan", "Vulkan"),
            ],
        },
        unset: "This machine's own",
        tab: Tab::Apps,
        role: Role::Default,
        scope: Scope::Project,
    }
    graphics_validation: Option<bool> = None,
    "Run the graphics API's validation layer, which finds mistakes and slows frames down." {
        label: "Graphics validation",
        kind: FieldKind::Switch,
        unset: "On in debug builds",
        tab: Tab::Apps,
        role: Role::Default,
        scope: Scope::Project,
    }
    screenshots_dir: Option<String> = None,
    "The folder screenshots are written to, relative to the project." {
        label: "Screenshots folder",
        kind: FieldKind::Folder,
        unset: DEFAULT_SCREENSHOTS_DIR,
        tab: Tab::Apps,
        role: Role::Default,
        scope: Scope::Project,
    }
    limit_fps: Option<NonZeroU32> = None,
    "The most frames a second an app draws. A benchmark is not held to it." {
        label: "Frame rate",
        kind: FieldKind::Limit { unit: "fps" },
        unset: "No limit",
        tab: Tab::Apps,
        role: Role::Limit,
        scope: Scope::Project,
    }
    max_memory_mb: Option<NonZeroU32> = None,
    "The most memory an app aims to use, in mebibytes. It is a target the engine streams assets to stay under." {
        label: "Memory",
        kind: FieldKind::Limit { unit: "MB" },
        unset: "No limit",
        tab: Tab::Apps,
        role: Role::Limit,
        scope: Scope::Project,
    }
    job_threads: Option<NonZeroU32> = None,
    "The most worker threads an app's job pool runs." {
        label: "Worker threads",
        kind: FieldKind::Limit { unit: "threads" },
        unset: "No limit",
        tab: Tab::Apps,
        role: Role::Limit,
        scope: Scope::Project,
    }
    export_format: BundleFormat = BundleFormat::Zip,
    "How an export writes the app, unless `cn export --format` says." {
        label: "Format",
        kind: FieldKind::Choice {
            options: &[choice("zip", "Zip archive"), choice("dir", "Folder")],
        },
        tab: Tab::Export,
        role: Role::Default,
        scope: Scope::Project,
    }
    export_dir: Option<String> = None,
    "The folder exports go in, relative to the project, unless `cn export --out` says." {
        label: "Export folder",
        kind: FieldKind::Folder,
        unset: DEFAULT_EXPORT_DIR,
        tab: Tab::Export,
        role: Role::Default,
        scope: Scope::Project,
    }
    install_tools: bool = true,
    "Download the pinned shader compiler when a session opened from the server's page needs it and this machine has none." {
        label: "Install shader tools",
        tab: Tab::Tools,
    }
    projects: Vec<PathBuf> = Vec::new(),
    "The project folders sessions may open, beside the one the server started in. The page adds and removes them." {
        label: "Projects",
        kind: FieldKind::Folders,
        shown: false,
    }
    setup_hidden: bool = false,
    "Whether the setup on the server's page stays closed until it is asked for from the settings: it then neither opens by itself nor says a step is still to do. The page sets it." {
        label: "Setup hidden",
        shown: false,
    }
}

/// The setting called `name`.
pub(super) fn field(name: &str) -> Option<&'static Field> {
    FIELDS.iter().find(|field| field.name == name)
}
