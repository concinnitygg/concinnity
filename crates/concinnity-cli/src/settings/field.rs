//! What is known of a setting beside its value: how the page shows it, what it
//! may hold, and whether a project can set its own.

use serde_json::Value;

/// How a setting is edited, and what it may hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum FieldKind {
    /// On or off.
    Flag,
    /// On, off or unset.
    Switch,
    /// A port number.
    Port,
    /// A count of tokens, a whole number from 1.
    Tokens,
    /// A whole number from 1 to `most`.
    Count { most: u8 },
    /// The most of something an app may have, a whole number from 1, or unset
    /// for no limit.
    Limit { unit: &'static str },
    /// One of a few names.
    Choice { options: &'static [Choice] },
    /// A folder, relative to the project.
    Folder,
    /// The name of a folder at the top of the project: one plain name, no
    /// path.
    FolderName,
    /// Where each agent program is, which the form lists from the programs
    /// the server knows.
    Programs,
    /// The id of an agent program.
    Program,
    /// A list of folders.
    Folders,
}

/// One of the names a setting may hold, as the file writes it and as the page
/// reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Choice {
    pub(crate) value: &'static str,
    pub(crate) label: &'static str,
}

/// The tab of the page's form a setting is on, in their order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Tab {
    /// The server and its page.
    General,
    /// The agent the page's prompt runs.
    Agent,
    /// The apps run from here.
    Apps,
    /// What `cn export` writes.
    Export,
    /// The third-party tools the server installs.
    Tools,
}

impl Tab {
    /// Every tab, in order.
    pub(crate) const ALL: [Self; 5] = [
        Self::General,
        Self::Agent,
        Self::Apps,
        Self::Export,
        Self::Tools,
    ];

    /// The tab's name, as the page and the docs title it.
    pub(crate) fn title(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::Agent => "Agent",
            Self::Apps => "Running apps",
            Self::Export => "Export",
            Self::Tools => "Tools",
        }
    }
}

/// Which settings files may hold a setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Scope {
    /// The person's own alone, as any setting is unless the table says
    /// otherwise: a project may come from anyone, and what it holds must not
    /// spend, run or install anything on its own say.
    User,
    /// The person's, and a project's over it, which lowers a limit but never
    /// raises it.
    Project,
    /// A project's alone: it says what the project is, so everyone who has
    /// the project reads the same, whatever their own settings hold.
    ProjectOnly,
}

/// How a setting meets what an app or a command asks for itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Role {
    /// It does not: it is the tool's own.
    Own,
    /// It is used when they ask for nothing.
    Default,
    /// It lowers what they ask for.
    Limit,
}

/// One setting, as the page, the schema and the docs show it.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct Field {
    /// Its key in the file.
    pub(crate) name: &'static str,
    pub(crate) label: &'static str,
    pub(crate) description: &'static str,
    pub(crate) kind: FieldKind,
    /// What leaving it unset means, empty for one that always has a value.
    pub(crate) unset: &'static str,
    /// Whether a running server takes a change at once, rather than at its
    /// next start.
    pub(crate) live: bool,
    pub(crate) tab: Tab,
    pub(crate) scope: Scope,
    pub(crate) role: Role,
    /// Whether the page's form shows it.
    pub(crate) shown: bool,
}

impl Field {
    /// What most settings are, for the table to change.
    pub(super) const COMMON: Self = Self {
        name: "",
        label: "",
        description: "",
        kind: FieldKind::Flag,
        unset: "",
        live: true,
        tab: Tab::General,
        scope: Scope::User,
        role: Role::Own,
        shown: true,
    };

    /// Check the range `value` is in, its type being known to fit.
    ///
    /// # Errors
    ///
    /// When it is outside what the setting may hold.
    pub(super) fn check(&self, value: &Value) -> Result<(), String> {
        let name = self.name;
        match self.kind {
            FieldKind::Tokens if value.as_u64().is_none_or(|tokens| tokens == 0) => Err(format!(
                "{name} must be a whole number above 0, not {value}"
            )),
            FieldKind::Count { most }
                if value
                    .as_u64()
                    .is_none_or(|n| !(1..=u64::from(most)).contains(&n)) =>
            {
                Err(format!("{name} must be from 1 to {most}, not {value}"))
            }
            FieldKind::Choice { options }
                if !value.is_null() && options.iter().all(|o| value != o.value) =>
            {
                let names: Vec<&str> = options.iter().map(|o| o.value).collect();
                Err(format!(
                    "{name} must be one of {}, not {value}",
                    names.join(", ")
                ))
            }
            FieldKind::FolderName => match value.as_str() {
                Some(folder) => super::folder::plain(folder)
                    .map_err(|why| format!("{name} must be one folder name, and {folder} {why}")),
                None => Ok(()),
            },
            _ => Ok(()),
        }
    }
}
