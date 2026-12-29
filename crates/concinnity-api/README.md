# concinnity-api

The shared layer behind the front ends of
[Concinnity](https://crates.io/crates/concinnity): project and world authoring,
sessions, hot reload, the API and its tools, the page prompt's agents, export,
downloads and docs generation.

## Constraints

- Development only: a shipped app never runs this crate's code.
- No command line and no HTTP server. Those are
  [concinnity-cli](https://crates.io/crates/concinnity-cli)'s.
