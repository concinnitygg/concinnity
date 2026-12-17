//! The tools a run's agent is offered, and only it: the reference, the check,
//! a question for the user and the end of its work. None waits on a person:
//! `ask` ends the agent's turn, and the answer comes as its next message.

use std::path::Path;

use concinnity_host::store::paths::StateTree;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::run::Question;
use crate::api::topic::Topic;
use crate::api::transport::server::{Executor, Reply};
use crate::api::transport::tools::call_result;
use crate::api::verb::{Access, Kind, Tool, optional, required};
use crate::authoring::{locate, top_files, validate};
use crate::command::data_files;

/// Which agent tool a call is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AgentCall {
    Docs,
    Check,
    Ask,
    Done,
}

/// A tool the page's agent is offered.
pub(crate) type AgentTool = Tool<AgentCall>;

// The most choices a question offers.
const CHOICES: usize = 4;

pub(crate) const AGENT_TOOLS: &[AgentTool] = &[
    Tool {
        name: "docs",
        topic: Topic::Agent,
        description: "Read the reference for this engine's version: the pages `topics` names, the pages that mention `search`, or with neither, every topic with a one-line summary.",
        access: Access::ReadOnly,
        params: &[
            optional(
                "topics",
                Kind::TextList,
                "The pages to read, such as `PointLight` or `cli`.",
            ),
            optional("search", Kind::Text, "A word to find the pages of."),
        ],
        run: AgentCall::Docs,
    },
    Tool {
        name: "check",
        topic: Topic::Agent,
        description: "Validate every `.jsonl` file in the project without cooking, each included file within the files that include it, and list each problem by its file and line.",
        access: Access::ReadOnly,
        params: &[],
        run: AgentCall::Check,
    },
    Tool {
        name: "ask",
        topic: Topic::Agent,
        description: "Ask the user one question, offering up to four short choices where they fit, then end your turn. Their answer comes as the next message.",
        access: Access::ReadOnly,
        params: &[
            required("question", Kind::Name, "The question, in a sentence."),
            optional(
                "choices",
                Kind::TextList,
                "Short answers the user can pick, at most four.",
            ),
        ],
        run: AgentCall::Ask,
    },
    Tool {
        name: "done",
        topic: Topic::Agent,
        description: "Finish the request: a short summary for the user, and the decisions worth keeping for later requests, such as names, styles and choices the user made. The server then checks the project.",
        access: Access::Mutating,
        params: &[
            required(
                "summary",
                Kind::Name,
                "What was done, in a sentence or two.",
            ),
            optional(
                "decisions",
                Kind::TextList,
                "Decisions to keep, each a short sentence.",
            ),
        ],
        run: AgentCall::Done,
    },
];

/// The agent tools as `tools/list` entries.
pub(in crate::api) fn list() -> Vec<Value> {
    AGENT_TOOLS
        .iter()
        .map(|tool| {
            json!({
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.schema(),
            })
        })
        .collect()
}

/// What a run's agent asked or said through its tools, for its run.
pub(in crate::api) enum Told {
    Asked(Question),
    Done {
        summary: String,
        decisions: Vec<String>,
    },
}

/// Where the agent tools reach the live run: its folder, and where what the
/// agent tells goes. `None` when no run is live.
pub(in crate::api) trait Runs: Send + Sync {
    fn folder(&self) -> Option<std::path::PathBuf>;
    fn tell(&self, told: Told) -> bool;
}

/// Answers the agent tools for the live run of `runs`.
pub(in crate::api) struct AgentCalls<R>(pub(super) R);

impl<R: Runs> Executor for AgentCalls<R> {
    fn call(&self, name: &str, arguments: Map<String, Value>, reply: Reply) {
        reply.send(call_result(self.answer(name, arguments)));
    }
}

impl<R: Runs> AgentCalls<R> {
    fn answer(&self, name: &str, arguments: Map<String, Value>) -> Result<Value, String> {
        let tool = AGENT_TOOLS
            .iter()
            .find(|tool| tool.name == name)
            .ok_or_else(|| format!("unknown tool: {name}"))?;
        let args = tool.arguments(arguments)?;
        let folder = self.0.folder().ok_or("no run is live")?;
        match tool.run {
            AgentCall::Docs => {
                let asked: DocsArgs = args.parse()?;
                docs(&asked).map(|text| json!({ "text": text }))
            }
            AgentCall::Check => Ok(match check(&folder) {
                Ok(files) => json!({ "passed": true, "files": files }),
                Err(problems) => json!({ "passed": false, "problems": problems }),
            }),
            AgentCall::Ask => {
                let asked: AskArgs = args.parse()?;
                if asked.choices.len() > CHOICES {
                    return Err(format!("ask: offer at most {CHOICES} choices"));
                }
                self.tell(Told::Asked(Question {
                    question: asked.question,
                    choices: asked.choices,
                }))?;
                Ok(
                    json!({ "asked": true, "next": "End your turn now; the answer comes as the next message." }),
                )
            }
            AgentCall::Done => {
                let done: DoneArgs = args.parse()?;
                self.tell(Told::Done {
                    summary: done.summary,
                    decisions: done.decisions,
                })?;
                Ok(
                    json!({ "done": true, "next": "End your turn now; the server checks the project." }),
                )
            }
        }
    }

    fn tell(&self, told: Told) -> Result<(), String> {
        if self.0.tell(told) {
            Ok(())
        } else {
            Err("no run is live".to_string())
        }
    }
}

#[derive(Deserialize)]
struct DocsArgs {
    #[serde(default)]
    topics: Vec<String>,
    search: Option<String>,
}

#[derive(Deserialize)]
struct AskArgs {
    question: String,
    #[serde(default)]
    choices: Vec<String>,
}

#[derive(Deserialize)]
struct DoneArgs {
    summary: String,
    #[serde(default)]
    decisions: Vec<String>,
}

// The pages `asked` names, one after another.
fn docs(asked: &DocsArgs) -> Result<String, String> {
    if let Some(word) = &asked.search {
        return crate::docs::search(word).map_err(|e| e.to_string());
    }
    if asked.topics.is_empty() {
        return Ok(crate::docs::topic_list());
    }
    let pages: Vec<String> = asked
        .topics
        .iter()
        .map(|topic| crate::docs::topic_page(topic).unwrap_or_else(|e| format!("{topic}: {e}\n")))
        .collect();
    Ok(pages.join("\n"))
}

/// Validate every asset file in the project at `root`, with includes resolved
/// against `root`: each file no other one includes as a whole, which checks
/// the files it includes within it. How many files passed, or each problem
/// found, prefixed with the file and line it is written at, once.
pub(super) fn check(root: &Path) -> Result<usize, Vec<String>> {
    let found = data_files(root, &StateTree::at(root).output_dirs());
    let mut problems: Vec<String> = found
        .unreadable
        .iter()
        .map(|(dir, e)| format!("{}: {e}", label(root, dir)))
        .collect();
    for file in top_files(&found.files, root) {
        let label = label(root, &file);
        match validate(&file, Some(root)) {
            Ok(Ok(_)) => {}
            Ok(Err(errors)) => {
                for error in locate(&file, Some(root), errors) {
                    let shown = error.shown(Some(root));
                    let problem = if error.file.is_some() {
                        shown.to_string()
                    } else {
                        format!("{label}: {shown}")
                    };
                    if !problems.contains(&problem) {
                        problems.push(problem);
                    }
                }
            }
            Err(e) => problems.push(format!("{label}: {e}")),
        }
    }
    if problems.is_empty() {
        Ok(found.files.len())
    } else {
        Err(problems)
    }
}

fn label(root: &Path, path: &Path) -> String {
    crate::authoring::slashed(path.strip_prefix(root).unwrap_or(path))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Mutex;

    use concinnity_testing::TempTree;

    use super::*;

    #[derive(Default)]
    struct Fake {
        folder: Option<PathBuf>,
        told: Mutex<Vec<String>>,
    }

    impl Runs for &Fake {
        fn folder(&self) -> Option<PathBuf> {
            self.folder.clone()
        }

        fn tell(&self, told: Told) -> bool {
            let line = match told {
                Told::Asked(q) => format!("asked {} {:?}", q.question, q.choices),
                Told::Done { summary, decisions } => format!("done {summary} {decisions:?}"),
            };
            self.told.lock().unwrap().push(line);
            true
        }
    }

    fn call(fake: &Fake, name: &str, arguments: Value) -> Result<Value, String> {
        let Value::Object(arguments) = arguments else {
            panic!("an object");
        };
        AgentCalls(fake).answer(name, arguments)
    }

    fn live(tree: &TempTree) -> Fake {
        Fake {
            folder: Some(tree.path().to_path_buf()),
            ..Fake::default()
        }
    }

    #[test]
    fn a_question_and_the_end_go_to_the_run() {
        let tree = TempTree::new();
        let fake = live(&tree);
        call(
            &fake,
            "ask",
            json!({ "question": "Which?", "choices": ["red", "blue"] }),
        )
        .unwrap();
        call(
            &fake,
            "done",
            json!({ "summary": "Added a lamp.", "decisions": ["warm"] }),
        )
        .unwrap();
        assert_eq!(
            *fake.told.lock().unwrap(),
            [
                r#"asked Which? ["red", "blue"]"#,
                r#"done Added a lamp. ["warm"]"#
            ]
        );
    }

    #[test]
    fn a_question_offers_at_most_four_choices() {
        let tree = TempTree::new();
        let fake = live(&tree);
        let refused = call(
            &fake,
            "ask",
            json!({ "question": "Which?", "choices": ["a", "b", "c", "d", "e"] }),
        )
        .unwrap_err();
        assert!(refused.contains("at most 4"), "{refused}");
        assert!(fake.told.lock().unwrap().is_empty());
    }

    #[test]
    fn no_tool_answers_without_a_live_run() {
        let fake = Fake::default();
        let refused = call(&fake, "check", json!({})).unwrap_err();
        assert_eq!(refused, "no run is live");
    }

    #[test]
    fn the_docs_read_several_pages_at_once() {
        let tree = TempTree::new();
        let fake = live(&tree);
        let read = call(&fake, "docs", json!({ "topics": ["PointLight", "Prop"] })).unwrap();
        let text = read["text"].as_str().unwrap();
        assert!(
            text.contains("PointLight") && text.contains("Prop"),
            "{text}"
        );
        let listed = call(&fake, "docs", json!({})).unwrap();
        assert!(listed["text"].as_str().unwrap().contains("PointLight"));
    }

    #[test]
    fn the_check_names_each_problem_by_its_file() {
        let tree = TempTree::new();
        tree.write("app.jsonl", "[\"PhysicsConfig\",{\"$id\":\"phys\"}]\n");
        let fake = live(&tree);
        let passed = call(&fake, "check", json!({})).unwrap();
        assert_eq!(passed, json!({ "passed": true, "files": 1 }));
        tree.write("scenes/bad.jsonl", "[\"NotARealAssetType\",{}]\n");
        let failed = check(tree.path()).unwrap_err();
        assert!(
            failed.iter().all(|p| p.starts_with("scenes/bad.jsonl:1: ")),
            "{failed:?}"
        );
        assert!(!failed.is_empty());
    }

    #[test]
    fn the_check_takes_an_included_file_with_its_includer_and_names_its_line() {
        let tree = TempTree::new();
        tree.write(
            "app.jsonl",
            concat!(
                r#"["Material",{"$id":"warm"}]"#,
                "\n",
                r#"["ProceduralMesh",{"$id":"cube","generator":"box"}]"#,
                "\n",
                r#"["Include",{"path":"parts/lamps.jsonl"}]"#,
                "\n",
            ),
        );
        tree.write(
            "parts/lamps.jsonl",
            "[\"Prop\",{\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        assert_eq!(check(tree.path()), Ok(2));
        tree.write(
            "parts/lamps.jsonl",
            "[\"Prop\",{\"mesh\":\"cube\",\"material\":\"warm\"}]\n[\"Prop\",{\"mesh\":\"cone\",\"material\":\"warm\"}]\n",
        );
        let failed = check(tree.path()).unwrap_err();
        assert!(
            failed
                .iter()
                .all(|p| p.starts_with("parts/lamps.jsonl:2: Prop 'Prop#1'")),
            "{failed:?}"
        );
        assert!(!failed.is_empty());
    }

    #[test]
    fn every_tool_is_listed_with_its_schema() {
        let names: Vec<Value> = list()
            .into_iter()
            .map(|tool| tool["name"].clone())
            .collect();
        assert_eq!(
            names,
            [json!("docs"), json!("check"), json!("ask"), json!("done")]
        );
        assert_eq!(list()[2]["inputSchema"]["required"], json!(["question"]));
    }
}
