//! The tools a prompt's agents are offered, and only they, by role: the
//! coordinator answers, sends a change to one worker or passes the request
//! to the planner; the planner plans; a task's worker reads the reference,
//! checks, looks at its work, asks and says it is done, and the worker of the
//! coordinator's change can hand its task to the planner. Each also reads the
//! project's files with them, and a worker writes, deletes and moves them.
//! None waits on a person: `ask` ends the agent's turn, and the answer comes
//! as its next message.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::check::{Routing, settled};
use super::files;
use super::journal::hash_of;
use super::look::{Look, Play, View};
use super::plan::{self, Plan, Route, Task};
use super::problem::{capped, listed};
use super::run::{Question, Report};
use super::runner::Pass;
use super::scope::Scope;
use super::writes::{Change, Written};
use crate::api::topic::Topic;
use crate::api::transport::server::{Executor, Reply};
use crate::api::transport::tools::{call_result, picture_result};
use crate::api::verb::{Access, Kind, Param, Tool, optional, required};
use crate::api::verbs::play;
use crate::project::Layout;

/// Which agent tool a call is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AgentCall {
    Docs,
    Reply,
    Fix,
    ToPlanner,
    Plan,
    HandBack,
    Check,
    Look,
    Play,
    Ask,
    Done,
    Read,
    Find,
    Search,
    Write,
    Edit,
    Delete,
    Move,
}

/// A tool the page's agents are offered.
pub(crate) type AgentTool = Tool<AgentCall>;

/// Which of a prompt's agents calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::api) enum Role {
    /// Reads each message first: answers it, sends a change to one worker, or
    /// passes it to the planner. Writes nothing.
    Coordinator,
    /// Plans the prompt's tasks, and writes nothing.
    Planner,
    /// Carries out one task of a plan.
    Worker,
    /// Carries out the change the coordinator sent, which it may hand to the
    /// planner.
    Fixer,
}

impl Role {
    /// Every role, in the order `list` keeps their tools.
    pub(super) const ALL: [Self; 4] = [Self::Coordinator, Self::Planner, Self::Worker, Self::Fixer];

    /// Its name, in lowercase.
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Coordinator => "coordinator",
            Self::Planner => "planner",
            Self::Worker => "worker",
            Self::Fixer => "fixer",
        }
    }

    /// Whether it may run commands in the project, where its program's sandbox
    /// allows: a worker and a fixer, which make changes and may test them.
    pub(super) fn runs_commands(self) -> bool {
        matches!(self, Self::Worker | Self::Fixer)
    }

    /// The tools it is offered, by name.
    pub(super) fn tools(self) -> &'static [&'static str] {
        match self {
            Self::Coordinator => &[
                "docs",
                "reply",
                "fix",
                "to_planner",
                "ask",
                "read",
                "find",
                "search",
            ],
            Self::Planner => &["docs", "plan", "ask", "read", "find", "search"],
            Self::Worker => &[
                "docs", "check", "look", "play", "ask", "done", "read", "find", "search", "write",
                "edit", "delete", "move",
            ],
            Self::Fixer => &[
                "docs",
                "check",
                "look",
                "play",
                "ask",
                "done",
                "hand_back",
                "read",
                "find",
                "search",
                "write",
                "edit",
                "delete",
                "move",
            ],
        }
    }
}

// A change for one worker, as the `fix` tool takes it.
const FIX_FIELDS: &[Param] = &[
    required(
        "title",
        Kind::Name,
        "What the user sees of the change: a few words, at most 60 characters.",
    ),
    required(
        "brief",
        Kind::Name,
        "What the worker changes, in full: what the user asked for and what you know of where it is. The user never sees it.",
    ),
    required(
        "files",
        Kind::TextList,
        "The files you expect it to change or make, named from the project's folder, such as `arena.jsonl` or `src/parse.rs`; or the folders they are in, such as `assets/areas/market`.",
    ),
    optional(
        "docs",
        Kind::TextList,
        "The reference pages its worker needs, such as `PointLight`.",
    ),
];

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
        "What the worker builds, in full. The user never sees it.",
    ),
    optional(
        "files",
        Kind::TextList,
        "The files you expect the task to make or change, named from the project's folder, such as `assets/areas/market/market.jsonl`. The workers of the other tasks are told them; none is reserved.",
    ),
    optional(
        "docs",
        Kind::TextList,
        "The reference pages its worker needs, such as `PointLight`.",
    ),
    optional(
        "after",
        Kind::NumberList,
        "The numbers of earlier tasks, counted from 1, that must be done before this one starts: those that make an asset or a variable its files name, or whose result its brief cannot state. Name each, as this one is told what they decided. Tasks with nothing between them run at once.",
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
        name: "reply",
        topic: Topic::Agent,
        description: "Coordinator only. Answer the message yourself, when it needs no change to the project, such as a question. The prompt ends with `text` as what the user is told.",
        access: Access::Mutating,
        params: &[required("text", Kind::Name, "The reply for the user.")],
        run: AgentCall::Reply,
    },
    Tool {
        name: "fix",
        topic: Topic::Agent,
        description: "Coordinator only. Send the request straight to one worker: a change to the project's code, docs or configuration, of any size, or a small change to something an application already has, which leaves its overall look alone, such as a jump that is too low or a lamp's color. Name the files you expect it to change or make. A worker that finds it needs more hands it to the planner.",
        access: Access::Mutating,
        params: FIX_FIELDS,
        run: AgentCall::Fix,
    },
    Tool {
        name: "to_planner",
        topic: Topic::Agent,
        description: "Coordinator only. Pass the request to the planner, which splits it into tasks: a new application, a new part of one, a change to several of its parts or to its look, or anything you are unsure of.",
        access: Access::Mutating,
        params: &[optional(
            "note",
            Kind::Text,
            "What the planner should know of the request that the request does not say, such as how you read it. Leave it out when there is nothing.",
        )],
        run: AgentCall::ToPlanner,
    },
    Tool {
        name: "plan",
        topic: Topic::Agent,
        description: "Planner only. Plan the request in one call: the tasks workers carry out. Tasks run at once unless `after` says one waits for another. `direction` is the look every task keeps to, and `polish` adds a last task that looks at the whole application and improves what it sees. The plan is checked whole, and refused whole with why. With no tasks, `answer` is the reply to a request that needs no change. After a task fails, a new plan replaces the tasks not run yet.",
        access: Access::Mutating,
        params: &[
            optional(
                "tasks",
                Kind::Records(TASK_FIELDS),
                "The tasks, at most 50, each started once the tasks its `after` names are done.",
            ),
            optional(
                "title",
                Kind::Text,
                "For a request for a new application, in its first plan: what the application is called, a few words that fit the request, such as `Island Hop`. The server names its file and its `AppConfig` from it. Leave it out otherwise.",
            ),
            optional(
                "direction",
                Kind::Text,
                "The look every task of the request keeps to, told to each worker: the style, the palette, the light, the scale, where things are and what the user first sees. A few sentences, at most 2000 characters. Give it when several tasks build what is seen or the request changes the look, and always whole, with where any new parts stand, as it replaces the look the application has. Leave it out otherwise.",
            ),
            optional(
                "polish",
                Kind::Flag,
                "Whether, once every task is done, a last task looks at the whole application through its own camera and improves how it looks, changing what the other tasks wrote. For a request with several tasks that build what is seen; leave it out for a small change.",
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
        name: "hand_back",
        topic: Topic::Agent,
        description: "Coordinator's change only. Hand the request to the planner, when it needs more than one worker: a new application, a new part of one, a change to several of its parts or to its look. What you changed stays, and the planner plans the request with `why`.",
        access: Access::Mutating,
        params: &[required(
            "why",
            Kind::Name,
            "What the request needs that one worker cannot give, in a sentence or two.",
        )],
        run: AgentCall::HandBack,
    },
    Tool {
        name: "check",
        topic: Topic::Agent,
        description: "Worker only. Validate every `.jsonl` file of the applications without cooking, each included file within the files that include it, and list each problem by its file and line, one found in many assets of a file as one line with all their lines: `problems` are in lines you wrote, or a file you made that no application includes, and yours to fix, `appeared_elsewhere` are new in lines you have not written, `other_tasks` are in lines another running task of the request wrote, `not_yours` were there before the request began, in lines you have not written, or were left by a task that failed, and `unused` names the areas and files no application includes, whose problems are left out unless this request wrote there. `no_longer_included` lists files an application included when your task began or since, and none does now.",
        access: Access::ReadOnly,
        params: &[],
        run: AgentCall::Check,
    },
    Tool {
        name: "look",
        topic: Topic::Agent,
        description: "Worker only. Draw what your task has made and see it: its areas alone on a stage with a floor and a sky, framed from each view in `views`. With the view `opening`, or when you wrote nothing in `assets/areas/`, it is the whole application instead, as far as every task has built it: `opening` is what the user first sees, through the application's own camera, and the other views frame what you wrote within it, drawn without its HUD and screens. Answers with a picture for each. A task gets three looks, and one waits up to a minute while the user plays.",
        access: Access::ReadOnly,
        params: &[optional(
            "views",
            Kind::TextList,
            "The views to take: `opening`, `front`, `three-quarter` and `top`. Defaults to `front` and `three-quarter`, or to `opening` for a task that looks at the whole application.",
        )],
        run: AgentCall::Look,
    },
    Tool {
        name: "play",
        topic: Topic::Agent,
        description: "Worker only. Play the whole application as a player does, as far as every task has built it, to see that what you made works: it starts afresh, as for a new player, presses the keys, clicks and looks around as `inputs` say, and reads the variables and positions you name on the way. Answers with `samples` over the play, the lowest and highest value of each as `ranges`, `errors` when the application logged any, and a picture for each of `pictures`. A sample says `menu` while an open screen keeps the keys from the world, and `dropped` lists each input that would do nothing for a player, such as a click while the mouse steers the camera. A task gets eight plays, and one waits up to a minute while the user plays.",
        access: Access::ReadOnly,
        params: &[
            play::SECONDS,
            play::INPUTS,
            play::VARIABLES,
            play::POSITIONS,
            play::EVERY,
            optional(
                "pictures",
                Kind::NumberList,
                "The moments to see, in seconds from the start, at most three. Defaults to the end.",
            ),
        ],
        run: AgentCall::Play,
    },
    Tool {
        name: "ask",
        topic: Topic::Agent,
        description: "Ask the user one question, offering up to four short choices where they fit, then end your turn. Their answer comes as the next message. With `issue`, no task starts until they have answered, and a plan sent before it is dropped.",
        access: Access::ReadOnly,
        params: &[
            required(
                "question",
                Kind::Name,
                "The question, in a sentence. With `issue`, say first what will not be built as asked and why.",
            ),
            optional(
                "choices",
                Kind::TextList,
                "Short answers the user can pick, at most four.",
            ),
            optional(
                "issue",
                Kind::Flag,
                "Whether you cannot or will not build what the user asked for, or would build something materially different. Leave it out for any other question.",
            ),
        ],
        run: AgentCall::Ask,
    },
    Tool {
        name: "done",
        topic: Topic::Agent,
        description: "Worker only. Finish your task: a short summary for the user, the decisions later tasks and requests must keep to, such as names, places, styles and choices the user made, and the problems you saw and leave. The server then checks the project.",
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
            optional(
                "unsolved",
                Kind::TextList,
                "Problems you saw and did not fix, such as one in another task's part, each a short sentence that names the file or the id. Later tasks are told of them; say in the summary what the user should know.",
            ),
        ],
        run: AgentCall::Done,
    },
    Tool {
        name: "read",
        topic: Topic::Agent,
        description: "Read a file of the project, each line numbered: from line `offset`, `limit` lines, at most 2000. A PNG, JPEG, GIF or WebP picture is shown. Paths are named from the project's folder, such as `assets/areas/market/market.jsonl` or `src/main.rs`. Any file in the project's folder can be read, hidden ones too, and none outside it.",
        access: Access::ReadOnly,
        params: &[
            required(
                "path",
                Kind::Name,
                "The file, named from the project's folder.",
            ),
            optional(
                "offset",
                Kind::Count,
                "The line to start at, counted from 1.",
            ),
            optional("limit", Kind::Count, "How many lines to read."),
        ],
        run: AgentCall::Read,
    },
    Tool {
        name: "find",
        topic: Topic::Agent,
        description: "Name the project's files whose path matches `pattern`: `*` and `?` within a name, `**` across folders, such as `assets/areas/**/*.jsonl`. A pattern with no `/` matches a file's name in any folder. `.git`, `node_modules`, `target` and folders tagged as caches are passed by, and so are links.",
        access: Access::ReadOnly,
        params: &[required(
            "pattern",
            Kind::Name,
            "The pattern, such as `*.jsonl`.",
        )],
        run: AgentCall::Find,
    },
    Tool {
        name: "search",
        topic: Topic::Agent,
        description: "List each line of the project's files that holds `text`, as `path:line: line`, at most 200. Case is ignored unless `text` has a capital. `files` keeps it to the files a pattern matches, as `find` takes it, and it passes by what `find` does.",
        access: Access::ReadOnly,
        params: &[
            required(
                "text",
                Kind::Name,
                "The text to find: words, not a pattern.",
            ),
            optional("files", Kind::Text, "A pattern of the files to look in."),
        ],
        run: AgentCall::Search,
    },
    Tool {
        name: "write",
        topic: Topic::Agent,
        description: "Worker only. Write a whole file, making it and its folders if need be. Any file in the project's folder may be written, but none in a `.git` folder. Read a file that is there already first: a write over one you have not read, or that has changed since, by the user or by another task, is refused. Then read it again and make your change to what it holds now.",
        access: Access::Mutating,
        params: &[
            required(
                "path",
                Kind::Name,
                "The file, named from the project's folder.",
            ),
            required("content", Kind::Text, "All of the file's text."),
        ],
        run: AgentCall::Write,
    },
    Tool {
        name: "edit",
        topic: Topic::Agent,
        description: "Worker only. Replace `old` with `new` in a file: the one place `old` is, or every place with `all`. Copy `old` exactly from a read, with enough of the lines around it to be found once. Read the file first: an edit of one you have not read, or that has changed since, by the user or by another task, is refused. Then read it again and edit what it holds now.",
        access: Access::Mutating,
        params: &[
            required(
                "path",
                Kind::Name,
                "The file, named from the project's folder.",
            ),
            required("old", Kind::Name, "The text to replace, exactly as it is."),
            required("new", Kind::Text, "The text to put in its place."),
            optional("all", Kind::Flag, "Replace every place `old` is."),
        ],
        run: AgentCall::Edit,
    },
    Tool {
        name: "delete",
        topic: Topic::Agent,
        description: "Worker only. Delete a file of the project, not a folder or a link, and none in a `.git` folder. Read it first, even a picture or a file that is not text: deleting one you have not read, or that has changed since, by the user or by another task, is refused. The user's Undo brings it back.",
        access: Access::Mutating,
        params: &[required(
            "path",
            Kind::Name,
            "The file, named from the project's folder.",
        )],
        run: AgentCall::Delete,
    },
    Tool {
        name: "move",
        topic: Topic::Agent,
        description: "Worker only. Move or rename a file of the project, not a link, making the folders it goes in. Read it first, even a picture or a file that is not text: moving one you have not read, or that has changed since, is refused, and so is moving it onto a file that is there. Nothing in a `.git` folder is moved, nor anything into one.",
        access: Access::Mutating,
        params: &[
            required(
                "path",
                Kind::Name,
                "The file, named from the project's folder.",
            ),
            required(
                "to",
                Kind::Name,
                "Where it goes, named from the project's folder, where no file is.",
            ),
        ],
        run: AgentCall::Move,
    },
];

/// The tools `role` is offered, as `tools/list` entries. Each list is built
/// once, as every request of an agent's asks for its own.
pub(super) fn list(role: Role) -> Arc<[Value]> {
    static LISTS: [OnceLock<Arc<[Value]>>; Role::ALL.len()] =
        [const { OnceLock::new() }; Role::ALL.len()];
    let at = Role::ALL
        .iter()
        .position(|r| *r == role)
        .unwrap_or_default();
    Arc::clone(LISTS[at].get_or_init(|| entries(role)))
}

fn entries(role: Role) -> Arc<[Value]> {
    let offered = role.tools();
    AGENT_TOOLS
        .iter()
        .filter(|tool| offered.contains(&tool.name))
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
    Asked(Question),
    Done(Report),
    /// The worker of the coordinator's change handed its task to the planner, for this.
    HandedBack(String),
    /// A worker's own check found these problems of its task's.
    CheckFailed(String),
    /// A worker's write was refused, for this.
    Refused(String),
    /// A worker wrote a file.
    Wrote,
}

/// Where the agent tools reach the live prompt: the project its agents work in,
/// where what an agent tells goes, and the task of the agent `pass` names. `None`
/// when no prompt is live.
pub(in crate::api) trait Runs: Send + Sync {
    fn layout(&self) -> Option<Layout>;
    /// The file of the application the live prompt is about, when it names one.
    fn app(&self) -> Option<String>;
    /// Whether the live prompt asks for a new application that has no file
    /// yet.
    fn unnamed(&self) -> bool;
    fn tell(&self, pass: &Pass, told: Told) -> bool;
    /// Take the coordinator's route for the request, or say why not.
    fn route(&self, pass: &Pass, route: Route) -> Result<(), String>;
    /// Take the planner's plan, checked whole, or say why not.
    fn plan(&self, pass: &Pass, plan: Plan) -> Result<(), String>;
    /// What the agent's task's problems are told apart by.
    fn routing(&self, pass: &Pass) -> Option<Routing>;
    /// Draw what the agent's task has made from `views`, the usual ones when
    /// it names none.
    fn look(&self, pass: &Pass, views: &[View]) -> Result<Look, String>;
    /// Play the application the agent's task is part of.
    fn play(&self, pass: &Pass, play: Play) -> Result<Look, String>;
    /// The agent read the file the project names `path`, which held what hashes
    /// to `hash`: `shown` it as text, or not, as a picture or a file that is no
    /// text is not.
    fn saw(&self, pass: &Pass, path: String, hash: String, shown: bool);
    /// Make `change` to the file at `full` for the agent, now one of its
    /// task's, or say why not.
    fn write(&self, pass: &Pass, full: &Path, change: Change) -> Result<Written, String>;
}

/// Answers the agent tools the agent `pass` names is offered, for the live
/// prompt of `runs`.
pub(in crate::api) struct AgentCalls<R> {
    pub(super) runs: R,
    pub(super) pass: Pass,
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
        let offered = self.pass.role.tools();
        let tool = AGENT_TOOLS
            .iter()
            .find(|tool| tool.name == name && offered.contains(&tool.name))
            .ok_or_else(|| format!("unknown tool: {name}"))?;
        let args = tool.arguments(arguments)?;
        let at = self.runs.layout().ok_or("no run is live")?;
        let scope = Scope::of(at.clone());
        let fields: Result<Value, String> = match tool.run {
            AgentCall::Look => {
                let asked: LookArgs = args.parse()?;
                return self
                    .runs
                    .look(&self.pass, &views(&asked.views)?)
                    .map(Answer::Saw);
            }
            AgentCall::Play => {
                return self.runs.play(&self.pass, args.parse()?).map(Answer::Saw);
            }
            AgentCall::Docs => {
                let asked: DocsArgs = args.parse()?;
                docs(&asked).map(|text| json!({ "text": text }))
            }
            AgentCall::Reply => {
                let asked: ReplyArgs = args.parse()?;
                if asked.text.trim().is_empty() {
                    return Err("reply: the text is empty".to_string());
                }
                self.runs.route(&self.pass, Route::Reply(asked.text))?;
                Ok(json!({ "replied": true, "next": "End your turn now." }))
            }
            AgentCall::Fix => {
                let task: Task = args.parse()?;
                if self.runs.unnamed() {
                    return Err("the application is not made yet: call `to_planner`".to_string());
                }
                plan::check_fix(&task, &scope, |page: &str| {
                    crate::docs::topic_page(page).is_ok()
                })?;
                self.runs.route(&self.pass, Route::Fix(task))?;
                Ok(json!({
                    "sent": true,
                    "next": "End your turn now; a worker makes the fix.",
                }))
            }
            AgentCall::ToPlanner => {
                let asked: ToPlannerArgs = args.parse()?;
                self.runs.route(&self.pass, Route::Planner(asked.note))?;
                Ok(json!({
                    "passed": true,
                    "next": "End your turn now; the planner takes the request.",
                }))
            }
            AgentCall::HandBack => {
                let asked: HandBackArgs = args.parse()?;
                if asked.why.trim().is_empty() {
                    return Err("hand_back: say why".to_string());
                }
                self.tell(Told::HandedBack(asked.why))?;
                Ok(json!({
                    "handed": true,
                    "next": "End your turn now; the planner takes the request.",
                }))
            }
            AgentCall::Plan => {
                let planned: Plan = args.parse()?;
                plan::check(&planned, |page| crate::docs::topic_page(page).is_ok())?;
                let tasks = planned.tasks.len();
                self.runs.plan(&self.pass, planned)?;
                Ok(json!({
                    "planned": tasks,
                    "next": "End your turn now; the server runs the tasks and tells you if one fails.",
                }))
            }
            AgentCall::Check => Ok(self.check(&at)),
            AgentCall::Ask => {
                let asked: AskArgs = args.parse()?;
                if asked.choices.len() > CHOICES {
                    return Err(format!("ask: offer at most {CHOICES} choices"));
                }
                self.tell(Told::Asked(Question {
                    question: asked.question,
                    choices: asked.choices,
                    issue: asked.issue,
                }))?;
                Ok(
                    json!({ "asked": true, "next": "End your turn now; the answer comes as the next message." }),
                )
            }
            AgentCall::Read => {
                let asked: ReadArgs = args.parse()?;
                let read = files::picture(&scope, &asked.path).and_then(|picture| match picture {
                    Some(picture) => Ok(Read::Picture(picture)),
                    None => {
                        files::read(&scope, &asked.path, asked.offset, asked.limit).map(Read::Text)
                    }
                });
                match read {
                    Ok(Read::Picture(picture)) => {
                        let named = scope.find(&asked.path)?;
                        self.runs.saw(&self.pass, named, hash_of(&picture), false);
                        return Ok(Answer::Saw(Look {
                            text: asked.path,
                            pictures: vec![picture],
                        }));
                    }
                    Ok(Read::Text(shown)) => {
                        self.runs.saw(&self.pass, shown.path, shown.hash, true);
                        Ok(json!({ "text": shown.text }))
                    }
                    // A file that is no text, or too large to be, is still one
                    // the agent may delete or move once it has asked for it.
                    Err(why) => {
                        if let Some((named, hash)) = files::glimpse(&scope, &asked.path) {
                            self.runs.saw(&self.pass, named, hash, false);
                        }
                        Err(why)
                    }
                }
            }
            AgentCall::Find => {
                let asked: FindArgs = args.parse()?;
                Ok(json!({ "files": files::find(&scope, &asked.pattern) }))
            }
            AgentCall::Search => {
                let asked: SearchArgs = args.parse()?;
                let found = files::search(&scope, &asked.text, asked.files.as_deref());
                Ok(json!({ "found": found }))
            }
            AgentCall::Write => {
                let asked: WriteArgs = args.parse()?;
                let (full, _) = files::resolve(&scope, &asked.path)?;
                let written = self
                    .runs
                    .write(&self.pass, &full, Change::Whole(asked.content))?;
                Ok(json!({ "written": written.path }))
            }
            AgentCall::Edit => {
                let asked: EditArgs = args.parse()?;
                let (full, _) = files::resolve(&scope, &asked.path)?;
                let change = Change::Part {
                    old: asked.old,
                    new: asked.new,
                    all: asked.all,
                };
                let written = self.runs.write(&self.pass, &full, change)?;
                Ok(json!({ "edited": written.path, "replaced": written.replaced }))
            }
            AgentCall::Delete => {
                let asked: PathArgs = args.parse()?;
                files::not_a_link(&scope, &asked.path)?;
                let (full, _) = files::resolve(&scope, &asked.path)?;
                let written = self.runs.write(&self.pass, &full, Change::Delete)?;
                Ok(json!({ "deleted": written.path }))
            }
            AgentCall::Move => {
                let asked: MoveArgs = args.parse()?;
                files::not_a_link(&scope, &asked.path)?;
                files::not_a_link(&scope, &asked.to)?;
                let (full, from) = files::resolve(&scope, &asked.path)?;
                let (to, _) = files::resolve(&scope, &asked.to)?;
                let written = self.runs.write(&self.pass, &full, Change::Move(to))?;
                Ok(json!({ "moved": from, "to": written.path }))
            }
            AgentCall::Done => {
                self.tell(Told::Done(args.parse()?))?;
                Ok(
                    json!({ "done": true, "next": "End your turn now; the server checks the project." }),
                )
            }
        };
        fields.map(Answer::Fields)
    }

    // The check of the project at `at`, by whose each problem is.
    fn check(&self, at: &Layout) -> Value {
        let (checked, routing) = settled(at, || self.runs.routing(&self.pass));
        let files = checked.files;
        let Some(routing) = routing else {
            let found = checked.known().problems;
            if found.is_empty() {
                return json!({ "passed": true, "files": files });
            }
            return json!({ "passed": false, "problems": listed(&found) });
        };
        let routed = checked.routed(&routing);
        let mine = listed(&routed.mine);
        if !mine.is_empty() {
            // Only kept for the record, so an ended run loses nothing by it.
            self.runs
                .tell(&self.pass, Told::CheckFailed(mine.join("\n")));
        }
        let mut answer = if routed.is_clean() {
            json!({ "passed": true, "files": files })
        } else {
            json!({ "passed": mine.is_empty(), "problems": mine })
        };
        if !routed.unused.is_empty() {
            answer["unused"] = json!(capped(&routed.unused));
            answer["about_unused"] = json!(
                "No application includes these, so they are not cooked. Include what you \
                 made for this task; leave the rest, but for any in `no_longer_included`."
            );
        }
        if !routed.dropped.is_empty() {
            answer["no_longer_included"] = json!(capped(&routed.dropped));
            answer["about_no_longer_included"] = json!(
                "An application included these when your task began or since. If your change took \
                 them out, put the `Include` back unless the request was to remove them."
            );
        }
        if !routed.appeared.is_empty() {
            answer["appeared_elsewhere"] = json!(listed(&routed.appeared));
            answer["about_appeared_elsewhere"] = json!(
                "New since this request began, in lines you have not written. If your \
                 change or an earlier task's caused them, fix them. Leave those lines \
                 as they are otherwise."
            );
        }
        if !routed.theirs.is_empty() {
            answer["other_tasks"] = json!(listed(&routed.theirs));
            answer["about_other_tasks"] = json!(
                "In lines another task of this request wrote, which is running. Leave them \
                 to it, and do not take its lines out."
            );
        }
        if !routed.noted.is_empty() {
            answer["not_yours"] = json!(listed(&routed.noted));
            answer["about_not_yours"] = json!(
                "There before this request began, or left by a task that failed. Leave them \
                 unless the user asked."
            );
        }
        answer
    }

    fn tell(&self, told: Told) -> Result<(), String> {
        if self.runs.tell(&self.pass, told) {
            Ok(())
        } else {
            Err("no run is live".to_string())
        }
    }
}

#[derive(Deserialize)]
struct ReplyArgs {
    text: String,
}

#[derive(Deserialize)]
struct ToPlannerArgs {
    note: Option<String>,
}

#[derive(Deserialize)]
struct HandBackArgs {
    why: String,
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

// The views `names` asks for, each once and the opening one first, or none
// for the usual ones.
fn views(names: &[String]) -> Result<Vec<View>, String> {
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
    #[serde(default)]
    issue: bool,
}

// What a `read` found.
enum Read {
    Picture(Vec<u8>),
    Text(files::Shown),
}

#[derive(Deserialize)]
struct ReadArgs {
    path: String,
    offset: Option<usize>,
    limit: Option<usize>,
}

#[derive(Deserialize)]
struct FindArgs {
    pattern: String,
}

#[derive(Deserialize)]
struct SearchArgs {
    text: String,
    files: Option<String>,
}

#[derive(Deserialize)]
struct WriteArgs {
    path: String,
    content: String,
}

#[derive(Deserialize)]
struct PathArgs {
    path: String,
}

#[derive(Deserialize)]
struct MoveArgs {
    path: String,
    to: String,
}

#[derive(Deserialize)]
struct EditArgs {
    path: String,
    old: String,
    new: String,
    #[serde(default)]
    all: bool,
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
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::PathBuf;
    use std::sync::Mutex;

    use concinnity_testing::TempTree;

    use super::super::lines::{Authored, Lines};
    use super::super::writes::tests::writes as writes_in;
    use super::super::writes::{Standing, Writes};
    use super::*;

    #[derive(Default)]
    struct Fake {
        folder: Option<PathBuf>,
        // The file of the application the live prompt is about.
        app: Option<String>,
        told: Mutex<Vec<String>>,
        routing: Option<Routing>,
        // Why a write is refused, when it is.
        refuse: Option<String>,
        writes: Mutex<Option<Writes>>,
    }

    impl Runs for &Fake {
        fn layout(&self) -> Option<Layout> {
            Some(Layout::of(self.folder.as_deref()?).unwrap())
        }

        fn app(&self) -> Option<String> {
            self.app.clone()
        }

        fn unnamed(&self) -> bool {
            false
        }

        fn tell(&self, _: &Pass, told: Told) -> bool {
            let line = match told {
                Told::Asked(q) => {
                    let issue = if q.issue { " as an issue" } else { "" };
                    format!("asked {} {:?}{issue}", q.question, q.choices)
                }
                Told::Done(report) => format!(
                    "done {} {:?} {:?}",
                    report.summary, report.decisions, report.unsolved
                ),
                Told::CheckFailed(problems) => format!("check failed {problems}"),
                Told::HandedBack(why) => format!("handed back {why}"),
                Told::Refused(why) => format!("refused {why}"),
                Told::Wrote => "wrote".to_string(),
            };
            self.told.lock().unwrap().push(line);
            true
        }

        fn route(&self, _: &Pass, route: Route) -> Result<(), String> {
            let line = match route {
                Route::Reply(text) => format!("replied {text}"),
                Route::Fix(task) => format!("fix {} {:?}", task.title, task.files),
                Route::Planner(note) => format!("to the planner {note:?}"),
            };
            self.told.lock().unwrap().push(line);
            Ok(())
        }

        fn plan(&self, pass: &Pass, plan: Plan) -> Result<(), String> {
            let titles: Vec<&str> = plan.tasks.iter().map(|t| t.title.as_str()).collect();
            self.told.lock().unwrap().push(format!(
                "{:?} planned {titles:?} {:?}",
                pass.role, plan.answer
            ));
            Ok(())
        }

        fn look(&self, _: &Pass, views: &[View]) -> Result<Look, String> {
            Ok(Look {
                text: format!("{views:?}"),
                pictures: Vec::new(),
            })
        }

        fn play(&self, _: &Pass, play: Play) -> Result<Look, String> {
            Ok(Look {
                text: format!("{play:?}"),
                pictures: Vec::new(),
            })
        }

        fn routing(&self, _: &Pass) -> Option<Routing> {
            self.routing.clone()
        }

        fn saw(&self, pass: &Pass, path: String, hash: String, shown: bool) {
            if let Some(writes) = self.writes.lock().unwrap().as_ref() {
                if shown {
                    writes.saw(pass.agent, &path, hash);
                } else {
                    writes.glimpsed(pass.agent, &path, hash);
                }
            }
        }

        fn write(&self, pass: &Pass, full: &Path, change: Change) -> Result<Written, String> {
            if let Some(why) = &self.refuse {
                return Err(why.clone());
            }
            let folder = self.folder.as_ref().ok_or("no run is live")?;
            let named = full.strip_prefix(folder).map_err(|e| e.to_string())?;
            let named = named.to_string_lossy().replace('\\', "/");
            self.told.lock().unwrap().push(format!(
                "{} wrote {named}",
                pass.task.as_deref().unwrap_or("-")
            ));
            let mut writes = self.writes.lock().unwrap();
            let writes = writes.get_or_insert_with(|| writes_in(folder));
            writes.change(pass.agent, full, change)
        }
    }

    fn call(fake: &Fake, name: &str, arguments: Value) -> Result<Value, String> {
        called(fake, Role::Worker, name, arguments)
    }

    fn called(fake: &Fake, role: Role, name: &str, arguments: Value) -> Result<Value, String> {
        let Value::Object(arguments) = arguments else {
            panic!("an object");
        };
        let pass = Pass {
            role,
            agent: 1,
            task: matches!(role, Role::Worker | Role::Fixer).then(|| "7.1".to_string()),
        };
        let agent = AgentCalls { runs: fake, pass };
        match agent.answer(name, arguments)? {
            Answer::Fields(fields) => Ok(fields),
            Answer::Saw(look) => Ok(json!(look.text)),
        }
    }

    fn live(tree: &TempTree) -> Fake {
        Fake {
            // As the server keeps it, and as the file tools name it.
            folder: Some(tree.path().canonicalize().unwrap()),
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
            "ask",
            json!({ "question": "Not that. This?", "issue": true }),
        )
        .unwrap();
        call(
            &fake,
            "done",
            json!({ "summary": "Added a lamp.", "decisions": ["warm"], "unsolved": ["dim"] }),
        )
        .unwrap();
        assert_eq!(
            *fake.told.lock().unwrap(),
            [
                r#"asked Which? ["red", "blue"]"#,
                "asked Not that. This? [] as an issue",
                r#"done Added a lamp. ["warm"] ["dim"]"#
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
        assert_eq!(look(json!([])).unwrap(), "[]");
        assert_eq!(
            look(json!(["top", "opening", "front", "top"])).unwrap(),
            "[Opening, Front, Top]"
        );
        assert!(look(json!(["back"])).unwrap_err().contains("three-quarter"));
    }

    #[test]
    fn the_check_lists_each_problem_by_its_file() {
        let tree = TempTree::new();
        tree.write(
            "assets/app.jsonl",
            "[\"PhysicsConfig\",{\"$id\":\"phys\"}]\n",
        );
        let fake = live(&tree);
        let passed = call(&fake, "check", json!({})).unwrap();
        assert_eq!(passed, json!({ "passed": true, "files": 1 }));
        tree.write("assets/scenes/bad.jsonl", "[\"NotARealAssetType\",{}]\n");
        let failed = call(&fake, "check", json!({})).unwrap();
        assert_eq!(failed["passed"], false);
        let problems = failed["problems"].as_array().unwrap();
        assert!(!problems.is_empty());
        assert!(
            problems.iter().all(|p| p
                .as_str()
                .unwrap()
                .starts_with("assets/scenes/bad.jsonl:1: ")),
            "{problems:?}"
        );
    }

    #[test]
    fn the_check_tells_the_agents_problems_from_the_others() {
        let tree = TempTree::new();
        tree.write(
            "app.jsonl",
            "[\"AppConfig\",{\"name\":\"arena\"}]\n[\"Include\",{\"path\":\"assets/scenes/old.jsonl\"}]\n\
             [\"Include\",{\"path\":\"assets/scenes/theirs.jsonl\"}]\n",
        );
        tree.write("assets/scenes/theirs.jsonl", "");
        tree.write("assets/scenes/old.jsonl", "[\"NotARealAssetType\",{}]\n");
        tree.write("assets/scenes/left.jsonl", "[\"NotARealAssetType\",{}]\n");
        let before = super::super::check::check(&Layout::of(tree.path()).unwrap()).known();
        tree.write("assets/scenes/mine.jsonl", "[\"Lampp\",{}]\n");
        tree.write("assets/scenes/theirs.jsonl", "[\"Lamppp\",{}]\n");
        let mut lines = Lines::default();
        let text = "[\"Lampp\",{}]\n".to_string();
        lines.change("1.1", "", &text);
        let authored = Authored { text, lines };
        let standing = Standing {
            authored: BTreeMap::from([("assets/scenes/mine.jsonl".to_string(), authored)]),
            ..Standing::default()
        };
        let fake = Fake {
            routing: Some(Routing {
                task: "1.1".to_string(),
                standing,
                wrote: BTreeSet::from(["assets/scenes/mine.jsonl".to_string()]),
                outset: before.problems.clone(),
                before,
                ..Routing::default()
            }),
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
        assert_eq!(list("problems"), ["assets/scenes/mine.jsonl"]);
        let told = format!("check failed {}", answer["problems"][0].as_str().unwrap());
        assert_eq!(*fake.told.lock().unwrap(), [told], "only its own");
        assert_eq!(list("appeared_elsewhere"), ["assets/scenes/theirs.jsonl"]);
        assert_eq!(list("not_yours"), ["assets/scenes/old.jsonl"]);
        // What the agent wrote is told to it though nothing includes it yet.
        assert_eq!(
            list("unused"),
            ["assets/scenes/left.jsonl", "assets/scenes/mine.jsonl"]
        );
    }

    #[test]
    fn a_plan_is_checked_whole_before_it_goes_to_the_prompt() {
        let tree = TempTree::new();
        tree.write("app.jsonl", "[\"AppConfig\",{\"name\":\"arena\"}]\n");
        let fake = live(&tree);
        let task = |title: &str| json!({ "title": title, "brief": "build it", "docs": ["Prop"] });
        let refused = called(
            &fake,
            Role::Planner,
            "plan",
            json!({ "tasks": [task("Market"), json!({ "title": "Stalls", "brief": "" })] }),
        )
        .unwrap_err();
        assert!(refused.contains("task 2 ('Stalls')"), "{refused}");
        assert!(fake.told.lock().unwrap().is_empty());
        let planned = called(
            &fake,
            Role::Planner,
            "plan",
            json!({ "tasks": [task("Market"), task("Lamps")] }),
        )
        .unwrap();
        assert_eq!(planned["planned"], 2);
        let answered = called(
            &fake,
            Role::Planner,
            "plan",
            json!({ "answer": "There is one lamp." }),
        )
        .unwrap();
        assert_eq!(answered["planned"], 0);
        assert_eq!(
            *fake.told.lock().unwrap(),
            [
                r#"Planner planned ["Market", "Lamps"] None"#,
                r#"Planner planned [] Some("There is one lamp.")"#
            ]
        );
        let field = called(
            &fake,
            Role::Planner,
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
        assert_eq!(
            call(&fake, "hand_back", json!({ "why": "x" })).unwrap_err(),
            "unknown tool: hand_back"
        );
        let leads = [Role::Coordinator, Role::Planner];
        for (role, tool) in leads.iter().flat_map(|role| {
            [
                "check", "look", "play", "done", "write", "edit", "delete", "move",
            ]
            .map(|tool| (*role, tool))
        }) {
            let refused = called(&fake, role, tool, json!({})).unwrap_err();
            assert_eq!(refused, format!("unknown tool: {tool}"));
        }
        let refused = called(&fake, Role::Coordinator, "plan", json!({})).unwrap_err();
        assert_eq!(refused, "unknown tool: plan");
        let refused = called(&fake, Role::Planner, "fix", json!({})).unwrap_err();
        assert_eq!(refused, "unknown tool: fix");
    }

    #[test]
    fn the_coordinator_replies_passes_on_or_sends_a_change_in_the_project() {
        let tree = TempTree::new();
        tree.write("app.jsonl", "[\"AppConfig\",{\"name\":\"arena\"}]\n");
        tree.write("assets/areas/hero/hero.jsonl", "");
        let fake = live(&tree);
        let coordinator =
            |name: &str, arguments: Value| called(&fake, Role::Coordinator, name, arguments);
        coordinator("reply", json!({ "text": "Space jumps." })).unwrap();
        assert!(coordinator("reply", json!({ "text": " " })).is_err());
        coordinator("to_planner", json!({ "note": "a new level" })).unwrap();
        let fix = |parts: Value| {
            let mut fix = json!({ "title": "Higher jump", "brief": "jump to 3 m" });
            fix.as_object_mut()
                .unwrap()
                .extend(parts.as_object().unwrap().clone());
            coordinator("fix", fix)
        };
        fix(json!({ "files": ["assets/areas/hero", "app.jsonl"] })).unwrap();
        // What it makes is not there yet.
        fix(json!({ "files": ["src/jump.rs", "tests/jump.rs"] })).unwrap();
        for wrong in [
            json!({}),
            json!({ "files": ["../elsewhere.rs"] }),
            json!({ "files": ["."] }),
        ] {
            assert!(fix(wrong.clone()).is_err(), "{wrong}");
        }
        assert_eq!(
            *fake.told.lock().unwrap(),
            [
                "replied Space jumps.",
                r#"to the planner Some("a new level")"#,
                r#"fix Higher jump ["assets/areas/hero", "app.jsonl"]"#,
                r#"fix Higher jump ["src/jump.rs", "tests/jump.rs"]"#,
            ]
        );
    }

    #[test]
    fn each_role_is_listed_its_tools_with_their_schemas() {
        let names =
            |role| -> Vec<Value> { list(role).iter().map(|tool| tool["name"].clone()).collect() };
        assert_eq!(
            names(Role::Worker),
            [
                json!("docs"),
                json!("check"),
                json!("look"),
                json!("play"),
                json!("ask"),
                json!("done"),
                json!("read"),
                json!("find"),
                json!("search"),
                json!("write"),
                json!("edit"),
                json!("delete"),
                json!("move")
            ]
        );
        assert_eq!(
            names(Role::Planner),
            [
                json!("docs"),
                json!("plan"),
                json!("ask"),
                json!("read"),
                json!("find"),
                json!("search")
            ]
        );
        assert_eq!(
            names(Role::Coordinator),
            [
                json!("docs"),
                json!("reply"),
                json!("fix"),
                json!("to_planner"),
                json!("ask"),
                json!("read"),
                json!("find"),
                json!("search")
            ]
        );
        let fixer = names(Role::Fixer);
        assert_eq!(fixer.len(), names(Role::Worker).len() + 1);
        assert!(fixer.contains(&json!("hand_back")));
        assert_eq!(
            list(Role::Worker)[4]["inputSchema"]["required"],
            json!(["question"])
        );
        let tasks = &list(Role::Planner)[1]["inputSchema"]["properties"]["tasks"];
        assert_eq!(tasks["items"]["required"], json!(["title", "brief"]));
        assert_eq!(tasks["items"]["properties"]["after"]["type"], "array");
    }

    #[test]
    fn a_server_write_is_asked_of_the_run_for_the_task_and_then_made() {
        let tree = TempTree::new();
        tree.write("assets/scenes/lamp.jsonl", "[\"PointLight\",{}]\n");
        let fake = live(&tree);
        let server = |name: &str, arguments: Value| call(&fake, name, arguments);
        let written = server(
            "write",
            json!({ "path": "assets/scenes/market.jsonl", "content": "[]\n" }),
        )
        .unwrap();
        assert_eq!(written["written"], "assets/scenes/market.jsonl");
        let lamp =
            json!({ "path": "assets/scenes/lamp.jsonl", "old": "PointLight", "new": "SpotLight" });
        let refused = server("edit", lamp.clone()).unwrap_err();
        assert!(refused.contains("have not read it"), "{refused}");
        server("read", json!({ "path": "assets/scenes/lamp.jsonl" })).unwrap();
        let edited = server("edit", lamp).unwrap();
        assert_eq!(edited["replaced"], 1);
        assert_eq!(
            std::fs::read_to_string(tree.join("assets/scenes/lamp.jsonl")).unwrap(),
            "[\"SpotLight\",{}]\n"
        );
        // Someone else's change since the agent read a file stops both.
        let market = "assets/scenes/market.jsonl";
        let read = server("read", json!({ "path": market })).unwrap();
        assert!(read["text"].as_str().unwrap().contains("[]"), "{read}");
        tree.write(market, "[]\n// theirs\n");
        let whole = json!({ "path": market, "content": "// mine\n" });
        let refused = server("write", whole.clone()).unwrap_err();
        assert!(refused.contains("read it again"), "{refused}");
        let part = json!({ "path": market, "old": "[]", "new": "// []" });
        let refused = server("edit", part).unwrap_err();
        assert!(refused.contains("read it again"), "{refused}");
        server("read", json!({ "path": market })).unwrap();
        server("write", whole).unwrap();
        fake.told.lock().unwrap().truncate(2);
        // A picture is shown, not read as text.
        tree.write("assets/logo.png", b"\x89PNG\r\n\x1a\n\0");
        let shown = server("read", json!({ "path": "assets/logo.png" })).unwrap();
        assert_eq!(shown, "assets/logo.png");
        assert_eq!(
            *fake.told.lock().unwrap(),
            [
                "7.1 wrote assets/scenes/market.jsonl",
                "7.1 wrote assets/scenes/lamp.jsonl"
            ]
        );

        let refusing = Fake {
            refuse: Some("assets/scenes/x.jsonl is not yours".into()),
            ..live(&tree)
        };
        let refused = call(
            &refusing,
            "write",
            json!({ "path": "assets/scenes/x.jsonl", "content": "[]\n" }),
        )
        .unwrap_err();
        assert_eq!(refused, "assets/scenes/x.jsonl is not yours");
        assert!(!tree.join("assets/scenes/x.jsonl").exists());
    }
}
