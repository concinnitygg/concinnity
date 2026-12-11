//! The Model Context Protocol, over the two ways a client reaches `cn serve`:
//! newline-delimited JSON on stdin and stdout, for a client that spawns it, and
//! the stateless Streamable HTTP transport on a loopback port, for any other.
//!
//! Nothing here declares a tool or runs one. `Server` is handed the tools it
//! lists and the executor that carries a call out, and an executor may answer
//! after it returns, so a transport goes on answering the protocol's own methods
//! while a call runs. The split keeps the protocol testable without a socket:
//!   jsonrpc  message parsing and response building, transport-agnostic
//!   tools    tool declarations and results as MCP renders them
//!   server   the methods answered, over an injected call executor
//!   http     one request, one response, over any byte streams
//!   listen   the loopback listener that serves http
//!   stdio    newline-delimited framing over any byte streams
//!   stdout   this process's stdout, kept for the protocol alone

mod http;
mod jsonrpc;
pub(super) mod listen;
pub(super) mod server;
pub(super) mod stdio;
pub(super) mod stdout;
pub(crate) mod tools;
