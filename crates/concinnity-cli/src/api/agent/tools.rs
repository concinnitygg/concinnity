//! The tools a run's agent is offered, and only it: the reference, its claim,
//! the check, a question for the user and the end of its work. None waits on
//! a person: `ask` ends the agent's turn, and the answer comes as its next
//! message.

use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::check::{capped, check, route};
use super::claim::{Ask, Claim};
use super::run::Question;
use super::runner::Routing;
use crate::api::topic::Topic;
use crate::api::transport::server::{Executor, Reply};
use crate::api::transport::tools::call_result;
use crate::api::verb::{Access, Kind, Tool, optional, required};

/// Which agent tool a call is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AgentCall {
    Docs,
    Claim,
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
        name: "claim",
        topic: Topic::Agent,
        description: "Claim what you will write, before you write it, in one call: areas to make (`new_areas`), areas already there (`areas`), and files outside `areas/` (`files`), such as the application's file. All of it is granted or none, and a part another task holds is refused, naming it. A new area is the folder `areas/NAME/` with the index file `areas/NAME/NAME.jsonl`, which the server makes and includes from the application. A later call adds to what you hold.",
        access: Access::Mutating,
        params: &[
            optional(
                "new_areas",
                Kind::TextList,
                "Areas to make, each named for what it holds in lowercase words joined by dashes, such as `market`.",
            ),
            optional(
                "areas",
                Kind::TextList,
                "Areas already in `areas/` to change.",
            ),
            optional(
                "files",
                Kind::TextList,
                "Files outside `areas/` to change or make, as the project names them, such as `app.jsonl`.",
            ),
        ],
        run: AgentCall::Claim,
    },
    Tool {
        name: "check",
        topic: Topic::Agent,
        description: "Validate every `.jsonl` file in the project without cooking, each included file within the files that include it, and list each problem by its file and line: `problems` are yours to fix, `appeared_elsewhere` are new in files you have not written, and `not_yours` were there before this run.",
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

/// Where the agent tools reach the live run: its folder, where what the agent
/// tells goes, and its task's claim. `None` when no run is live.
pub(in crate::api) trait Runs: Send + Sync {
    fn folder(&self) -> Option<std::path::PathBuf>;
    fn tell(&self, told: Told) -> bool;
    /// Grant `ask` to the live run's task: all it now holds, or why not.
    fn claim(&self, ask: &Ask) -> Result<Claim, String>;
    /// What the live run's problems are told apart by.
    fn routing(&self) -> Option<Routing>;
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
            AgentCall::Claim => {
                let ask: Ask = args.parse()?;
                let claim = self.0.claim(&ask)?;
                Ok(json!({ "granted": true, "holding": claim }))
            }
            AgentCall::Check => {
                let checked = check(&folder);
                if checked.problems.is_empty() {
                    return Ok(json!({ "passed": true, "files": checked.files }));
                }
                let Some(Routing { wrote, before }) = self.0.routing() else {
                    let problems: Vec<String> =
                        checked.problems.into_iter().map(|p| p.text).collect();
                    return Ok(json!({ "passed": false, "problems": capped(&problems) }));
                };
                let routed = route(&checked.problems, &wrote, &before);
                let mut answer = json!({
                    "passed": routed.mine.is_empty(),
                    "problems": capped(&routed.mine),
                });
                if !routed.appeared.is_empty() {
                    answer["appeared_elsewhere"] = json!(capped(&routed.appeared));
                    answer["about_appeared_elsewhere"] = json!(
                        "New since this run began, in files you have not written. If your \
                         change caused them, claim those files and fix them."
                    );
                }
                if !routed.old.is_empty() {
                    answer["not_yours"] = json!(capped(&routed.old));
                    answer["about_not_yours"] =
                        json!("There before this run began. Leave them unless the user asked.");
                }
                Ok(answer)
            }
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::sync::Mutex;

    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::agent::check::Problem;

    #[derive(Default)]
    struct Fake {
        folder: Option<PathBuf>,
        told: Mutex<Vec<String>>,
        routing: Option<(BTreeSet<String>, Vec<Problem>)>,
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

        fn claim(&self, ask: &Ask) -> Result<Claim, String> {
            self.told.lock().unwrap().push(format!(
                "claimed {:?} {:?} {:?}",
                ask.new_areas, ask.areas, ask.files
            ));
            Ok(Claim {
                areas: ask.new_areas.iter().cloned().collect(),
                files: ask.files.iter().cloned().collect(),
            })
        }

        fn routing(&self) -> Option<Routing> {
            let (wrote, before) = self.routing.clone()?;
            Some(Routing { wrote, before })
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
    fn the_check_lists_each_problem_by_its_file() {
        let tree = TempTree::new();
        tree.write("app.jsonl", "[\"PhysicsConfig\",{\"$id\":\"phys\"}]\n");
        let fake = live(&tree);
        let passed = call(&fake, "check", json!({})).unwrap();
        assert_eq!(passed, json!({ "passed": true, "files": 1 }));
        tree.write("scenes/bad.jsonl", "[\"NotARealAssetType\",{}]\n");
        let failed = call(&fake, "check", json!({})).unwrap();
        assert_eq!(failed["passed"], false);
        let problems = failed["problems"].as_array().unwrap();
        assert!(!problems.is_empty());
        assert!(
            problems
                .iter()
                .all(|p| p.as_str().unwrap().starts_with("scenes/bad.jsonl:1: ")),
            "{problems:?}"
        );
    }

    #[test]
    fn the_check_tells_the_agents_problems_from_the_others() {
        let tree = TempTree::new();
        tree.write("app.jsonl", "[\"PhysicsConfig\",{\"$id\":\"phys\"}]\n");
        tree.write("scenes/old.jsonl", "[\"NotARealAssetType\",{}]\n");
        let before = check(tree.path()).problems;
        tree.write("scenes/mine.jsonl", "[\"Lampp\",{}]\n");
        tree.write("scenes/theirs.jsonl", "[\"Lamppp\",{}]\n");
        let fake = Fake {
            routing: Some((BTreeSet::from(["scenes/mine.jsonl".to_string()]), before)),
            ..live(&tree)
        };
        let answer = call(&fake, "check", json!({})).unwrap();
        let list = |key: &str| -> Vec<String> {
            answer[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p.as_str().unwrap().split(':').next().unwrap().to_string())
                .collect()
        };
        assert_eq!(answer["passed"], false);
        assert_eq!(list("problems"), ["scenes/mine.jsonl"]);
        assert_eq!(list("appeared_elsewhere"), ["scenes/theirs.jsonl"]);
        assert_eq!(list("not_yours"), ["scenes/old.jsonl"]);
    }

    #[test]
    fn a_claim_goes_to_the_run_and_answers_what_it_holds() {
        let tree = TempTree::new();
        let fake = live(&tree);
        let granted = call(
            &fake,
            "claim",
            json!({ "new_areas": ["market"], "files": ["app.jsonl"] }),
        )
        .unwrap();
        assert_eq!(granted["holding"]["areas"], json!(["market"]));
        assert_eq!(granted["holding"]["files"], json!(["app.jsonl"]));
        assert_eq!(
            *fake.told.lock().unwrap(),
            [r#"claimed ["market"] [] ["app.jsonl"]"#]
        );
    }

    #[test]
    fn every_tool_is_listed_with_its_schema() {
        let names: Vec<Value> = list()
            .into_iter()
            .map(|tool| tool["name"].clone())
            .collect();
        assert_eq!(
            names,
            [
                json!("docs"),
                json!("claim"),
                json!("check"),
                json!("ask"),
                json!("done")
            ]
        );
        assert_eq!(list()[3]["inputSchema"]["required"], json!(["question"]));
    }
}
