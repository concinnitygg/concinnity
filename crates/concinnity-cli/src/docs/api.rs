// The API reference page: every tool the server serves, by topic, with
// its description and parameters, read off the tables each call is checked
// against.

use super::page::AUTOGEN_MARKER;
use super::prose::sentence;
use super::reference::AssetDoc;
use crate::api::agent::tools::AGENT_TOOLS;
use crate::api::catalog;
use crate::api::host::tools::SESSION_TOOLS;
use crate::api::host::vendor::VENDOR_TOOLS;
use crate::api::topic::Topic;
use crate::api::verb::{Param, Tool};

// Where the page lands, relative to the directory given on the command line.
pub(super) const PAGE: &str = "docs/user/api.md";

// The JSON-RPC messages the page shows a client posting.
const EXAMPLES: [&str; 2] = [
    r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"session-open","arguments":{"file":"arena.jsonl"}}}"#,
    r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"camera-set","arguments":{"position":[0,2,5]}}}"#,
];

/// The API reference page.
pub(super) fn render(docs: &[AssetDoc]) -> String {
    let mut out = intro();
    for topic in Topic::ALL {
        let (name, summary) = heading(topic);
        out.extend(["\n## ", name, "\n\n", summary, "\n"]);
        for (_, section) in sections().filter(|(t, _)| *t == topic) {
            out.push('\n');
            out.push_str(&link_types(&section, docs));
        }
    }
    out
}

// Every tool's topic and section, the host's own ahead of the verbs.
fn sections() -> impl Iterator<Item = (Topic, String)> {
    let session = SESSION_TOOLS.iter().map(|t| (t.topic, tool_section(t)));
    let vendor = VENDOR_TOOLS.iter().map(|t| (t.topic, tool_section(t)));
    let agent = AGENT_TOOLS.iter().map(|t| (t.topic, tool_section(t)));
    session
        .chain(vendor)
        .chain(agent)
        .chain(catalog::all().map(|t| (t.topic, tool_section(t))))
}

fn intro() -> String {
    let posts = EXAMPLES
        .map(|call| {
            format!(
                "curl -H \"Authorization: Bearer $TOKEN\" http://127.0.0.1:$PORT/mcp -d '{call}'"
            )
        })
        .join("\n");
    format!(
        "{AUTOGEN_MARKER}

# Concinnity API

The tools the Concinnity server serves, which
[`cn serve`](cli.md#cn-serve) or
[`cn mcp`](cli.md#cn-mcp) runs, for opening an application and
inspecting, editing and driving it from outside.
Only this machine can reach them, and an exported application serves none.

Each is a Model Context Protocol (MCP) tool. An MCP client spawns
[`cn mcp`](cli.md#cn-mcp) and speaks to it over stdin and
stdout. Any HTTP client can post a call to the server's `/mcp` with its token.
The server records its port and token in `server.json` in the tool's per-user
folder, `~/.local/share/concinnity` (`$XDG_DATA_HOME/concinnity` on Linux when it
is set, and `%USERPROFILE%\\.local\\share\\concinnity` on Windows). The token
changes each time it starts:

```sh
RECORD=\"$HOME/.local/share/concinnity/server.json\"
PORT=$(jq .port \"$RECORD\")
TOKEN=$(jq -r .token \"$RECORD\")
{posts}
```

The server's page calls the same tools at `/api`, with methods of its own that
read and change the tool's settings and projects and describe the machine the
server runs on, and reads a live feed of sessions, status lines and log lines
at `/events`. Both take only the page's own token, which `server.json` does not
hold, so no MCP client reaches them: the server prints it in the page's address
when it starts, and a page it opens swaps a one-time code for it. The page can
turn MCP off, which refuses every call to `/mcp`; that applies at once and is
kept in the tool's [`settings.json`](settings.md). The running server owns that
file, so a change made to it by hand while the server runs is replaced by the
page's next change.

The server holds one session at a time. `session-open` starts one in a project
folder the server knows, or in the demo it downloads, and every tool outside
[Sessions](#sessions) needs it open. The application draws only while a call is
in flight, or when `session-step` asks for frames, so nothing moves between
calls, unless it was opened with `play`, which draws freely for a person to
play, or with `bench`, which benchmarks it. A session that ends by itself,
because its window closed, its benchmark finished or the GPU was lost, leaves
the server ready to open another. Each session runs in a process of its own,
so one that crashes or stops responding leaves the server running:
`session-status` says where it stands, and `session-close` always ends it. Before it compiles anything, `session-open`
from the server's page installs the pinned shader compiler when this machine
has none, unless the tool's settings turn `install_tools` off. From an MCP
client it installs nothing, and MCP clients are not offered `vendor-fetch`.

The result's text is a JSON object: `{{\"ok\":true}}` with the tool's own fields,
or `{{\"ok\":false,\"error\":\"...\"}}`. A failure a client can act on adds
fields: `session-open` refused for a missing shader tool adds
`\"code\":\"missing_tool\"` and the `component` that provides it. An agent
tells the person, who installs it from the server's page.

A tool marked read-only leaves the application as it is. A parameter is
optional unless marked required.
"
    )
}

// A topic's heading and the line under it.
fn heading(topic: Topic) -> (&'static str, &'static str) {
    match topic {
        Topic::Session => (
            "Sessions",
            "Opening, stepping and closing the session every other tool acts on.",
        ),
        Topic::Vendor => (
            "Third-party tools",
            "The pinned third-party components this machine can install, as `cn vendor` fetches them.",
        ),
        Topic::Agent => (
            "Page agent",
            "The tools the agents a prompt on the server's page starts are offered: the coordinator plans the prompt's tasks and a worker carries out each one. Each is offered its role's tools alone, and MCP clients none of them.",
        ),
        Topic::App => ("Application", "The running application itself."),
        Topic::Content => (
            "Content",
            "What the running world has loaded, and reloading it from source.",
        ),
        Topic::Performance => ("Performance", "Where time and memory go."),
        Topic::Camera => ("Camera", "The active camera."),
        Topic::Rendering => (
            "Rendering",
            "The window, the image drawn in it, and screenshots of it.",
        ),
        Topic::World => ("World", "What the running world holds, and its story."),
        Topic::Animation => ("Animation", "One skinned mesh's animation."),
        Topic::Settings => (
            "Settings",
            "The player's settings, each named by its [SettingKey](assets/SettingKey.md).",
        ),
    }
}

fn tool_section<R>(tool: &Tool<R>) -> String {
    let mut out = format!("### `{}`\n\n{}", tool.name, tool.description);
    if tool.access.is_read_only() {
        out.push_str(" Read-only.");
    }
    out.push('\n');
    if !tool.params.is_empty() {
        out.push('\n');
        for param in tool.params {
            out.push_str(&param_line(param));
        }
    }
    out
}

// One bullet: the values the parameter takes, its description, and whether a
// call must carry it.
fn param_line(param: &Param) -> String {
    let mut line = format!(
        "- `{}`: {} {}",
        param.name,
        sentence(&param.kind.expected()),
        param.description
    );
    if param.required {
        line.push_str(" Required.");
    }
    line.push('\n');
    line
}

// Link each code span that is exactly a documented type's name to its page. The
// verb table holds plain text, since a client reads it without these pages.
fn link_types(text: &str, docs: &[AssetDoc]) -> String {
    let spans = text.split('`').enumerate().map(|(i, span)| {
        if i % 2 == 0 {
            span.to_string()
        } else if docs.iter().any(|d| d.type_name == span) {
            format!("[`{span}`](assets/{span}.md)")
        } else {
            format!("`{span}`")
        }
    });
    spans.collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::verb::{Kind, optional, required};
    use crate::docs::reference;
    use serde_json::Value;

    #[test]
    fn a_parameter_states_its_type_values_and_whether_it_is_required() {
        assert_eq!(
            param_line(&required(
                "op",
                Kind::Choice(&["next", "prev"]),
                "A direction."
            )),
            "- `op`: One of `next`, `prev`. A direction. Required.\n"
        );
        assert_eq!(
            param_line(&optional("at", Kind::Vec3, "A point.")),
            "- `at`: An array of 3 numbers. A point.\n"
        );
    }

    #[test]
    fn a_section_marks_only_a_read_only_tool() {
        let section = |name| tool_section(catalog::find(name).expect(name));
        assert!(section("ping").ends_with(" Read-only.\n"));
        assert!(!section("shutdown").contains("Read-only."));
        assert!(section("window-size").contains("\n\n- `width`: "));
    }

    // Holds `Topic::ALL` to every topic a tool is declared under.
    #[test]
    fn the_page_documents_every_tool_once() {
        let page = render(&[]);
        for (_, section) in sections() {
            assert_eq!(page.matches(&section).count(), 1, "{section}");
        }
    }

    #[test]
    fn a_documented_types_code_span_links_to_its_page() {
        let docs = reference::build(&reference::registry_assets());
        assert_eq!(
            link_types("A `ParticleEmitter`, `$id` or Window.", &docs),
            "A [`ParticleEmitter`](assets/ParticleEmitter.md), `$id` or Window."
        );
        let page = render(&docs);
        assert!(page.contains("](assets/ParticleEmitter.md)"), "{page}");
    }

    #[test]
    fn every_topic_has_a_tool() {
        for topic in Topic::ALL {
            assert!(sections().any(|(t, _)| t == topic), "{topic:?}");
        }
    }

    // A bare `<name>` is an HTML tag to a markdown renderer, which drops it.
    #[test]
    fn no_placeholder_sits_outside_a_code_span() {
        for (_, section) in sections() {
            let prose: String = section.split('`').step_by(2).collect();
            assert!(!prose.contains('<'), "{section}");
        }
    }

    #[test]
    fn the_examples_call_tools_with_parameters_they_declare() {
        for example in EXAMPLES {
            let call: Value = serde_json::from_str(example).expect("JSON");
            let params = &call["params"];
            let name = params["name"].as_str().expect("name");
            let declared = SESSION_TOOLS
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.params)
                .or_else(|| catalog::find(name).map(|t| t.params))
                .expect("a tool");
            for key in params["arguments"].as_object().expect("arguments").keys() {
                assert!(declared.iter().any(|p| p.name == key), "{key}");
            }
        }
    }
}
