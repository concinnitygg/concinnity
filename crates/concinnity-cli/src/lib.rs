//! concinnity-cli: the `cn` command line, and the local server `cn serve` and
//! `cn mcp` run.
//!
//! What a command does is `concinnity-api`'s. Here are the arguments it is
//! given, the commands that print what that crate answers, the HTTP server,
//! `cn update`, and a web build served to a browser.
//!
//! The binary declares the global allocator, does the work of a server's child
//! when it is one ([`concinnity_api::child::run`]), resolves the project's
//! state tree, installs the crash hooks, and hands the rest to
//! [`cli::Invocation`].

/// The `cn` command line: the arguments a run was given, and the command they
/// name.
pub mod cli;
// The `cn` subcommands that print what `concinnity-api` answers.
mod command;
mod http;
mod server;
mod update;
// `cn run --platform web`.
mod web;

// Process-global test serialization lock; test builds only.
#[cfg(test)]
mod test_support;
