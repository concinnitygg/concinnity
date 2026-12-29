//! Whether a prompt's workers and fixers run commands, such as the project's
//! tests and builds, and what a command may reach. With the user's
//! `agent_sandbox` on, each agent program runs its commands in a sandbox of its
//! own, set from what this says: a command writes in the project and the
//! system's temporary folders alone, never in the folders [`Scope::kept`]
//! names, and reaches no network. Reading is not limited, as neither program
//! limits it. Where a program's sandbox cannot start, its agents run no
//! commands at all, never ones outside it. With it off, commands run on every
//! machine with no sandbox, as the user's own account, and the agent searches
//! and reads the web.
//!
//! A command's writes are the agent's own, past the server's tools: they are
//! not in the undo, and a file one changed is read again before the next write.

use std::path::{Path, PathBuf};

use super::locate;
use super::provider::Provider;
use super::scope::Scope;

/// What an agent's commands may reach, when it runs any.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Commands {
    /// The project's folder, where links are resolved, which commands write.
    pub(super) root: PathBuf,
    /// The folders in it that no command writes, as the project names them.
    pub(super) kept: Vec<String>,
    /// Whether commands run in the program's sandbox. Off, they reach the
    /// network and write anywhere, and the agent has the web.
    pub(super) sandboxed: bool,
}

/// What the commands of agents of `provider`, run by the program at
/// `program`, in the project of `scope` may reach, `sandboxed` or not: none
/// when they are to be and its sandbox cannot start here.
pub(super) fn commands(
    provider: &Provider,
    program: &Path,
    scope: &Scope,
    sandboxed: bool,
) -> Option<Commands> {
    if sandboxed && !(provider.sandboxed)(program) {
        return None;
    }
    Some(Commands {
        root: scope.layout().root().canonicalize().ok()?,
        kept: scope.kept(),
        sandboxed,
    })
}

/// Whether `program`, a path or a name on `PATH`, runs here with `args` and
/// ends well.
pub(super) fn runs(program: &Path, args: &[&str]) -> bool {
    locate::ask(program, args).is_ok_and(|answer| answer.ok)
}
