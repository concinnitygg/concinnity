//! The Model Context Protocol, over the ways a client reaches the server:
//! newline-delimited JSON on stdin and stdout, for a client that spawns
//! `concinnity mcp`, and the stateless Streamable HTTP transport, for any other
//! and for a `concinnity mcp` carrying its client to the running server.
//!
//! Nothing here declares a tool or runs one. `Server` is handed the tools it
//! lists and the executor that carries a call out, and an executor may answer
//! after it returns, so a transport goes on answering the protocol's own methods
//! while a call runs. The split keeps the protocol testable without a socket:
//!   jsonrpc  message parsing and response building, transport-agnostic
//!   tools    tool declarations and results as MCP renders them
//!   server   the methods answered, over an injected call executor
//!   http     one request, one response, over any byte streams
//!   stdio    newline-delimited framing over any byte streams
//!   stdout   this process's stdout, kept for the protocol alone
//!   client   one message posted to a running server
//!   forward  stdio carried to a running server through the client

pub(super) mod client;
pub(super) mod forward;
pub(super) mod http;
mod jsonrpc;
pub(super) mod server;
pub(super) mod stdio;
pub(super) mod stdout;
pub(crate) mod tools;
