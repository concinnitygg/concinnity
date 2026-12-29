//! The local server `cn serve` and `cn mcp` run, which carries the calls of
//! MCP clients and the page to a [`Backend`](concinnity_api::backend::Backend)
//! over HTTP.
//!
//!   instance  `cn serve` and `cn mcp`: the backend with its transports
//!   router    the local HTTP server: its checks, the UI's files, the page's
//!             calls and feed, and MCP
//!   rpc       one JSON-RPC message read from a request, and its answer
//!   upload    the files the page uploads
//!   client    one message posted to a running server
//!   forward   stdio carried to a running server through the client

mod client;
mod forward;
mod instance;
mod router;
mod rpc;
mod upload;

pub(crate) use instance::{Hosting, mcp, serve};
