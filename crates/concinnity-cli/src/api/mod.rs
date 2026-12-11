//! The Concinnity API: the tools an outside caller opens, inspects and drives a
//! world with, and `concinnity serve`, which serves them.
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
//   host       the sessions `concinnity serve` opens, and the session tools
//   transport  the protocol calls arrive in
//   serve      `concinnity serve`: the host with its transports
mod call;
pub(crate) mod catalog;
pub(crate) mod handoff;
mod hook;
pub(crate) mod host;
mod memory;
mod queue;
mod serve;
pub(crate) mod state;
pub(crate) mod topic;
pub(crate) mod transport;
pub(crate) mod verb;
mod verbs;

pub(crate) use hook::ApiHook;
pub(crate) use serve::{DEFAULT_HTTP_PORT, serve};
