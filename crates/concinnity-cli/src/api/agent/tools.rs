//! The tools a prompt's agents are offered, and only they, by role: the
//! coordinator reads the reference, plans and asks; a task's worker reads the
//! reference, widens its claim, checks, looks at its work, asks and says it is
//! done. None waits on a person: `ask` ends the agent's turn, and the answer
//! comes as its next message.

use std::path::Path;

use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::check::{capped, check, route};
use super::claim::{Ask, Claim};
use super::look::{Look, View};
use super::plan::{self, Plan};
use super::run::Question;
use super::runner::Routing;
use super::scope::Scope;
use crate::api::topic::Topic;
use crate::api::transport::server::{Executor, Reply};
use crate::api::transport::tools::{call_result, picture_result};
use crate::api::verb::{Access, Kind, Param, Tool, optional, required};

/// Which agent tool a call is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AgentCall {
    Docs,
    Plan,
    Claim,
    Check,
    Look,
    Ask,
    Done,
}

/// A tool the page's agents are offered.
pub(crate) type AgentTool = Tool<AgentCall>;

/// Which of a prompt's agents calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::api) enum Role {
    /// Plans the prompt's tasks, and writes nothing.
    Coordinator,
    /// Carries out one task.
    Worker,
}

impl Role {
    /// Its name, in lowercase.
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Coordinator => "coordinator",
            Self::Worker => "worker",
        }
    }

    /// The server's tools it is offered, by name.
    pub(super) fn tools(self) -> &'static [&'static str] {
        match self {
            Self::Coordinator => &["docs", "plan", "ask"],
            Self::Worker => &["docs", "claim", "check", "look", "ask", "done"],
        }
    }

    /// The agent program's own tools it is given: the coordinator only reads.
    pub(super) fn builtins(self) -> &'static [&'static str] {
        match self {
            Self::Coordinator => &["Read", "Glob", "Grep"],
            Self::Worker => &["Read", "Write", "Edit", "Glob", "Grep"],
        }
    }
}

// A plan's task, as the `plan` tool takes it.
const TASK_FIELDS: &[Param] = &[
    required(
        "title",
        Kind::Name,
        "What the user sees of the task: a few words, at most 60 characters.",
    ),
    required(
        "brief",
        Kind::Name,
        "What the worker builds, in full. The user never sees it, and the worker sees only it, the request, what it holds and what earlier tasks did.",
    ),
    optional(
        "new_areas",
        Kind::TextList,
        "Areas the task makes, each named for what it holds, such as `market`.",
    ),
    optional(
        "areas",
        Kind::TextList,
        "Areas already in `areas/` the task changes.",
    ),
    optional(
        "files",
        Kind::TextList,
        "Files outside `areas/` the task changes, such as the application's file.",
    ),
    optional(
        "docs",
        Kind::TextList,
        "The reference pages its worker needs, such as `PointLight`.",
    ),
];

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
        name: "plan",
        topic: Topic::Agent,
        description: "Coordinator only. Plan the request in one call: the tasks workers carry out one at a time, in order, each writing only what it names, and no area or file given to two tasks. The plan is checked whole, and refused whole with why. With no tasks, `answer` is the reply to a request that needs no change. After a task fails, a new plan replaces the tasks not run yet.",
        access: Access::Mutating,
        params: &[
            optional(
                "tasks",
                Kind::Records(TASK_FIELDS),
                "The tasks, in the order they run, at most 8.",
            ),
            optional(
                "answer",
                Kind::Text,
                "With no tasks: the reply for the user, or why the request ends.",
            ),
        ],
        run: AgentCall::Plan,
    },
    Tool {
        name: "claim",
        topic: Topic::Agent,
        description: "Worker only. Claim more than your task holds, in one call: areas to make (`new_areas`), areas already there (`areas`), and files outside `areas/` (`files`), such as the application's file. All of it is granted or none; a part a later task of the request writes, or another task holds, is refused, naming it. A new area is the folder `areas/NAME/` with the index file `areas/NAME/NAME.jsonl`, which the server makes and includes from the application. Each call adds to what you hold.",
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
        description: "Worker only. Validate every `.jsonl` file in the project without cooking, each included file within the files that include it, and list each problem by its file and line: `problems` are yours to fix, `appeared_elsewhere` are new in files you have not written, and `not_yours` were there before your task began.",
        access: Access::ReadOnly,
        params: &[],
        run: AgentCall::Check,
    },
    Tool {
        name: "look",
        topic: Topic::Agent,
        description: "Worker only. Draw what your task has made and see it: its areas alone on a stage with a floor and a sky, or the whole application when you hold only files outside `areas/`, framed from each view in `views`. Answers with a picture for each. A task gets three looks, and one waits up to a minute while the user plays.",
        access: Access::ReadOnly,
        params: &[optional(
            "views",
            Kind::TextList,
            "The sides to look from, at most three: `front`, `three-quarter` and `top`. Defaults to the first two.",
        )],
        run: AgentCall::Look,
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
        description: "Worker only. Finish your task: a short summary for the user, and the decisions worth keeping for later requests, such as names, styles and choices the user made. The server then checks the project.",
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

/// The tools `role` is offered, as `tools/list` entries.
pub(in crate::api) fn list(role: Role) -> Vec<Value> {
    AGENT_TOOLS
        .iter()
        .filter(|tool| role.tools().contains(&tool.name))
        .map(|tool| {
            json!({
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.schema(),
            })
        })
        .collect()
}

/// What a prompt's agent asked or said through its tools.
pub(in crate::api) enum Told {
    /// The coordinator's plan, checked whole.
    Planned(Plan),
    Asked(Question),
    Done {
        summary: String,
        decisions: Vec<String>,
    },
}

/// Where the agent tools reach the live prompt: its folder, where what an
/// agent tells goes, and its task's claim. `None` when no prompt is live.
pub(in crate::api) trait Runs: Send + Sync {
    fn folder(&self) -> Option<std::path::PathBuf>;
    fn tell(&self, role: Role, told: Told) -> bool;
    /// Grant `ask` to the running task: all it now holds, or why not.
    fn claim(&self, ask: &Ask) -> Result<Claim, String>;
    /// What the running task's problems are told apart by.
    fn routing(&self) -> Option<Routing>;
    /// The running task checked its work: bring its stage up to it.
    fn checked(&self);
    /// Draw what the running task has made from `views`.
    fn look(&self, views: &[View]) -> Result<Look, String>;
}

/// Answers the agent tools `role` is offered for the live prompt of `runs`.
pub(in crate::api) struct AgentCalls<R> {
    pub(super) runs: R,
    pub(super) role: Role,
}

// What a call answers with.
enum Answer {
    Fields(Value),
    Saw(Look),
}

impl<R: Runs> Executor for AgentCalls<R> {
    fn call(&self, name: &str, arguments: Map<String, Value>, reply: Reply) {
        reply.send(match self.answer(name, arguments) {
            Ok(Answer::Fields(fields)) => call_result(Ok(fields)),
            Ok(Answer::Saw(look)) => picture_result(&look.text, &look.pictures),
            Err(why) => call_result(Err(why)),
        });
    }
}

impl<R: Runs> AgentCalls<R> {
    fn answer(&self, name: &str, arguments: Map<String, Value>) -> Result<Answer, String> {
        let tool = AGENT_TOOLS
            .iter()
            .find(|tool| tool.name == name && self.role.tools().contains(&tool.name))
            .ok_or_else(|| format!("unknown tool: {name}"))?;
        let args = tool.arguments(arguments)?;
        let folder = self.runs.folder().ok_or("no run is live")?;
        let fields: Result<Value, String> = match tool.run {
            AgentCall::Look => {
                let asked: LookArgs = args.parse()?;
                return self.runs.look(&views(&asked.views)?).map(Answer::Saw);
            }
            AgentCall::Docs => {
                let asked: DocsArgs = args.parse()?;
                docs(&asked).map(|text| json!({ "text": text }))
            }
            AgentCall::Plan => {
                let planned: Plan = args.parse()?;
                let topic = |page: &str| crate::docs::topic_page(page).is_ok();
                plan::check(&folder, &planned, &Scope::of(&folder), topic)?;
                let tasks = planned.tasks.len();
                self.tell(Told::Planned(planned))?;
                Ok(json!({
                    "planned": tasks,
                    "next": "End your turn now; the server runs the tasks and tells you if one fails.",
                }))
            }
            AgentCall::Claim => {
                let ask: Ask = args.parse()?;
                let claim = self.runs.claim(&ask)?;
                Ok(json!({ "granted": true, "holding": claim }))
            }
            AgentCall::Check => Ok(self.check(&folder)),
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
        };
        fields.map(Answer::Fields)
    }

    // The check of the project at `folder`, by whose each problem is.
    fn check(&self, folder: &Path) -> Value {
        let checked = check(folder);
        self.runs.checked();
        if checked.problems.is_empty() {
            return json!({ "passed": true, "files": checked.files });
        }
        let Some(Routing { wrote, before }) = self.runs.routing() else {
            let problems: Vec<String> = checked.problems.into_iter().map(|p| p.text).collect();
            return json!({ "passed": false, "problems": capped(&problems) });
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
                json!("There before your task began. Leave them unless the user asked.");
        }
        answer
    }

    fn tell(&self, told: Told) -> Result<(), String> {
        if self.runs.tell(self.role, told) {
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
struct LookArgs {
    #[serde(default)]
    views: Vec<String>,
}

// The views `names` asks for, each once, or the usual ones.
fn views(names: &[String]) -> Result<Vec<View>, String> {
    if names.is_empty() {
        return Ok(View::USUAL.to_vec());
    }
    if let Some(unknown) = names
        .iter()
        .find(|name| !View::ALL.iter().any(|view| view.name() == *name))
    {
        let known = View::ALL.map(View::name).join(", ");
        return Err(format!("look: no view '{unknown}'; the views are {known}"));
    }
    Ok(View::ALL
        .into_iter()
        .filter(|view| names.iter().any(|name| name == view.name()))
        .collect())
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
    Ok(pages(&asked.topics))
}

/// The reference pages `topics` names, one after another.
pub(super) fn pages(topics: &[String]) -> String {
    let pages: Vec<String> = topics
        .iter()
        .map(|topic| crate::docs::topic_page(topic).unwrap_or_else(|e| format!("{topic}: {e}\n")))
        .collect();
    pages.join("\n")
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

        fn tell(&self, role: Role, told: Told) -> bool {
            let line = match told {
                Told::Planned(plan) => format!(
                    "{role:?} planned {:?} {:?}",
                    plan.tasks
                        .iter()
                        .map(|t| t.title.as_str())
                        .collect::<Vec<_>>(),
                    plan.answer
                ),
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

        fn checked(&self) {}

        fn look(&self, views: &[View]) -> Result<Look, String> {
            Ok(Look {
                text: format!("{views:?}"),
                pictures: Vec::new(),
            })
        }

        fn routing(&self) -> Option<Routing> {
            let (wrote, before) = self.routing.clone()?;
            Some(Routing { wrote, before })
        }
    }

    fn call(fake: &Fake, name: &str, arguments: Value) -> Result<Value, String> {
        called(fake, Role::Worker, name, arguments)
    }

    fn called(fake: &Fake, role: Role, name: &str, arguments: Value) -> Result<Value, String> {
        let Value::Object(arguments) = arguments else {
            panic!("an object");
        };
        match (AgentCalls { runs: fake, role }).answer(name, arguments)? {
            Answer::Fields(fields) => Ok(fields),
            Answer::Saw(look) => Ok(json!(look.text)),
        }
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
    fn a_look_takes_each_view_once_and_refuses_one_there_is_not() {
        let tree = TempTree::new();
        let fake = live(&tree);
        let look = |views: Value| call(&fake, "look", json!({ "views": views }));
        assert_eq!(look(json!([])).unwrap(), "[Front, ThreeQuarter]");
        assert_eq!(
            look(json!(["top", "front", "top"])).unwrap(),
            "[Front, Top]"
        );
        assert!(look(json!(["back"])).unwrap_err().contains("three-quarter"));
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
    fn a_plan_is_checked_whole_before_it_goes_to_the_prompt() {
        let tree = TempTree::new();
        tree.write("app.jsonl", "[\"AppConfig\",{\"name\":\"arena\"}]\n");
        let fake = live(&tree);
        let task = |title: &str, area: &str| json!({ "title": title, "brief": "build it", "new_areas": [area], "docs": ["Prop"] });
        let refused = called(
            &fake,
            Role::Coordinator,
            "plan",
            json!({ "tasks": [task("Market", "market"), task("Stalls", "market")] }),
        )
        .unwrap_err();
        assert!(refused.contains("task 2 ('Stalls')"), "{refused}");
        assert!(fake.told.lock().unwrap().is_empty());
        let planned = called(
            &fake,
            Role::Coordinator,
            "plan",
            json!({ "tasks": [task("Market", "market"), task("Lamps", "lamps")] }),
        )
        .unwrap();
        assert_eq!(planned["planned"], 2);
        let answered = called(
            &fake,
            Role::Coordinator,
            "plan",
            json!({ "answer": "There is one lamp." }),
        )
        .unwrap();
        assert_eq!(answered["planned"], 0);
        assert_eq!(
            *fake.told.lock().unwrap(),
            [
                r#"Coordinator planned ["Market", "Lamps"] None"#,
                r#"Coordinator planned [] Some("There is one lamp.")"#
            ]
        );
        let field = called(
            &fake,
            Role::Coordinator,
            "plan",
            json!({ "tasks": [{ "title": "A", "brief": "b", "colour": "red" }] }),
        );
        assert!(field.is_err());
    }

    #[test]
    fn each_role_is_answered_only_for_its_own_tools() {
        let tree = TempTree::new();
        let fake = live(&tree);
        let refused = call(&fake, "plan", json!({ "answer": "hi" })).unwrap_err();
        assert_eq!(refused, "unknown tool: plan");
        for tool in ["claim", "check", "look", "done"] {
            let refused = called(&fake, Role::Coordinator, tool, json!({})).unwrap_err();
            assert_eq!(refused, format!("unknown tool: {tool}"));
        }
    }

    #[test]
    fn each_role_is_listed_its_tools_with_their_schemas() {
        let names = |role| -> Vec<Value> {
            list(role)
                .into_iter()
                .map(|tool| tool["name"].clone())
                .collect()
        };
        assert_eq!(
            names(Role::Worker),
            [
                json!("docs"),
                json!("claim"),
                json!("check"),
                json!("look"),
                json!("ask"),
                json!("done")
            ]
        );
        assert_eq!(
            names(Role::Coordinator),
            [json!("docs"), json!("plan"), json!("ask")]
        );
        assert_eq!(
            list(Role::Worker)[4]["inputSchema"]["required"],
            json!(["question"])
        );
        let tasks = &list(Role::Coordinator)[1]["inputSchema"]["properties"]["tasks"];
        assert_eq!(tasks["items"]["required"], json!(["title", "brief"]));
    }
}
