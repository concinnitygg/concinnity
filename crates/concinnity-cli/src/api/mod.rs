//! The Concinnity API: the tools an outside caller opens, inspects and drives a
//! world with, and the server `cn serve` and `cn mcp` run, which
//! serves them.
//!
//! The host answers the session tools itself and hands every other call to the
//! open session as a verb.
//!
//! Every verb is one tool, called by name with its parameters as the tool
//! arguments, and declared once in `self::verbs` beside its handler: its topic,
//! its description, whether it reads or mutates, and its typed parameters.
//! `self::catalog` collects them into the table every call goes through. A
//! call is checked against the parameters before the handler runs. A verb that
//! reads answers from the snapshot; one that needs the world, the animation
//! system or the render backend queues a closure [`ApiHook`] runs on the engine
//! thread, and blocks on its result for at most a few frames.
//!
//! The engine knows nothing of this: the only coupling is the `FrameHook` trait,
//! which the run loop invokes once per frame on the main thread (see
//! `crate::frame_hook`). `ApiHook::tick` snapshots the live world into shared
//! state, which calls on other threads are answered from.
//!
//! A reply is a JSON object: `{"ok":true,...}` with the verb's fields, or
//! `{"ok":false,"error":"..."}`.

// Submodules:
//   hook       the per-frame drive
//   catalog    the verb table and the entry point that answers a call
//   verb       the vocabulary a tool is declared in: params, schema, checks
//   topic      what a tool is about, for grouping the reference
//   verbs      the verbs themselves, grouped by what they reach
//   call       what a handler is handed: the snapshot and the engine queue
//   queue      the jobs handlers queue for the engine thread
//   state      the shared world-snapshot data model
//   handoff    borrows of the parked render backend
//   host       the sessions the server opens, each in a child process, and
//              the session tools
//   transport  the protocol calls arrive in
//   router     the local HTTP server: its checks, the UI's files, the page's
//              calls and feed, and MCP
//   console    the page's own methods: the settings, projects and docs
//   feed       what the page is told as it happens
//   agent      the page's prompt: one agent's run, its tools and its undo
//   export     the page's exports, each in a child process
//   upload     files the page uploads into a project and adds to it
//   picture    pictures a session draws, made small to send on
//   opener     the system's own program for an address or a folder
//   backend    all of it together, as a front end starts, calls and stops it
//   instance   `cn serve` and `cn mcp`: the backend with its transports
pub(crate) mod agent;
mod backend;
mod call;
pub(crate) mod catalog;
mod console;
mod export;
mod feed;
pub(crate) mod handoff;
mod hook;
pub(crate) mod host;
mod instance;
mod memory;
mod opener;
mod picture;
mod queue;
mod router;
pub(crate) mod state;
pub(crate) mod topic;
pub(crate) mod transport;
mod upload;
pub(crate) mod verb;
mod verbs;

#[cfg(unix)]
pub(crate) use agent::watch::watch;
pub(crate) use export::control as control_export;
pub(crate) use hook::ApiHook;
pub(crate) use host::control::control;
pub(crate) use instance::{Hosting, mcp, serve};
