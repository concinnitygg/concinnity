//! The Model Context Protocol, over the ways a client reaches the backend:
//! newline-delimited JSON on stdin and stdout, for a client that spawns
//! `cn mcp`, and whatever else a front end carries messages with.
//!
//! Nothing here declares a tool or runs one. `Server` is handed the tools it
//! lists and the executor that carries a call out, and an executor may answer
//! after it returns, so a transport goes on answering the protocol's own methods
//! while a call runs. The split keeps the protocol testable without a socket:
//!   jsonrpc  message parsing and response building, transport-agnostic
//!   tools    tool declarations and results as MCP renders them
//!   server   the methods answered, over an injected call executor
//!   stdio    newline-delimited framing over any byte streams
//!   stdout   this process's stdout, kept for the protocol alone

pub mod jsonrpc;
pub mod server;
pub mod stdio;
pub mod stdout;
pub mod tools;
