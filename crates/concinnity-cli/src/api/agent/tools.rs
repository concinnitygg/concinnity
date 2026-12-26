//! The tools a prompt's agents are offered, and only they, by role: the
//! coordinator reads the reference, plans and asks; a task's worker reads the
//! reference, widens its claim, checks, looks at its work, asks and says it is
//! done. An agent program that uses the server's file tools is also offered
//! those: the coordinator's only read. None waits on a person: `ask` ends the
//! agent's turn, and the answer comes as its next message.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::check::{Judged, Routing, check, route};
use super::claim::{Ask, Claim};
use super::files;
use super::look::{Look, Play, View};
use super::plan::{self, Plan};
use super::problem::{capped, listed};
use super::provider::Files;
use super::run::{Question, Report};
use super::runner::Pass;
use super::scope::Scope;
use crate::api::topic::Topic;
use crate::api::transport::server::{Executor, Reply};
use crate::api::transport::tools::{call_result, picture_result};
use crate::api::verb::{Access, Kind, Param, Tool, optional, required};
use crate::api::verbs::play;

/// Which agent tool a call is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AgentCall {
    Docs,
    Plan,
    Claim,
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

    /// The server's tools it is offered, by name, when its program writes
    /// `files` as it does: the server's file tools only for a program that
    /// uses them, and only the reading ones for the coordinator.
    pub(super) fn tools(self, files: Files) -> Vec<&'static str> {
        let (own, reads, writes): (&[&str], &[&str], &[&str]) = match self {
            Self::Coordinator => (&["docs", "plan", "ask"], &FILE_READS, &[]),
            Self::Worker => (
                &["docs", "claim", "check", "look", "play", "ask", "done"],
                &FILE_READS,
                &FILE_WRITES,
            ),
        };
        let mut tools = own.to_vec();
        if files == Files::Server {
            tools.extend(reads.iter().chain(writes));
        }
        tools
    }
}

// The server's file tools that read, and those that write.
const FILE_READS: [&str; 3] = ["read", "find", "search"];
const FILE_WRITES: [&str; 2] = ["write", "edit"];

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
        name: "plan",
        topic: Topic::Agent,
        description: "Coordinator only. Plan the request in one call: the tasks workers carry out, each writing only what it names, and no area or file given to two tasks. Tasks run at once unless `after` says one waits for another. `direction` is the look every task keeps to, and `polish` adds a last task that looks at the whole application and improves what it sees. The plan is checked whole, and refused whole with why. With no tasks, `answer` is the reply to a request that needs no change. After a task fails, a new plan replaces the tasks not run yet.",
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
                "Files outside `areas/` to change or make, named from the assets folder, such as `arena.jsonl`.",
            ),
        ],
        run: AgentCall::Claim,
    },
    Tool {
        name: "check",
        topic: Topic::Agent,
        description: "Worker only. Validate every `.jsonl` file in the project without cooking, each included file within the files that include it, and list each problem by its file and line, one found in many assets of a file as one line with all their lines: `problems` are yours to fix, `appeared_elsewhere` are new in files you have not written, `not_yours` were there before your task began, and `unused` names the areas and files no application includes, whose problems are left out unless this request wrote there. `no_longer_included` lists files an application included until your task began.",
        access: Access::ReadOnly,
        params: &[],
        run: AgentCall::Check,
    },
    Tool {
        name: "look",
        topic: Topic::Agent,
        description: "Worker only. Draw what your task has made and see it: its areas alone on a stage with a floor and a sky, framed from each view in `views`. With the view `opening`, or when you hold only files outside `areas/`, it is the whole application instead, as far as every task has built it: `opening` is what the user first sees, through the application's own camera, and the other views frame what you hold within it, drawn without its HUD and screens. Answers with a picture for each. A task gets three looks, and one waits up to a minute while the user plays.",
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
                "Problems you saw and did not fix, such as one in another task's area, each a short sentence that names the file or the id. Later tasks are told of them; say in the summary what the user should know.",
            ),
        ],
        run: AgentCall::Done,
    },
    Tool {
        name: "read",
        topic: Topic::Agent,
        description: "Read a file of the project, each line numbered: from line `offset`, `limit` lines, at most 2000. Paths are named from the assets folder, such as `areas/market/market.jsonl`.",
        access: Access::ReadOnly,
        params: &[
            required(
                "path",
                Kind::Name,
                "The file, named from the assets folder.",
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
        description: "Name the project's files whose path matches `pattern`: `*` and `?` within a name, `**` across folders, such as `areas/**/*.jsonl`. A pattern with no `/` matches a file's name in any folder. Hidden entries are passed by.",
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
        description: "List each line of the project's files that holds `text`, as `path:line: line`, at most 200. Case is ignored unless `text` has a capital. `files` keeps it to the files a pattern matches, as `find` takes it.",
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
        description: "Worker only. Write a whole file, making it and its folders if need be. Only a file your task holds may be written: one in your areas, or a file you hold outside them. A refusal says why; `claim` holds more.",
        access: Access::Mutating,
        params: &[
            required(
                "path",
                Kind::Name,
                "The file, named from the assets folder.",
            ),
            required("content", Kind::Text, "All of the file's text."),
        ],
        run: AgentCall::Write,
    },
    Tool {
        name: "edit",
        topic: Topic::Agent,
        description: "Worker only. Replace `old` with `new` in a file your task holds: the one place `old` is, or every place with `all`. Copy `old` exactly from a read, with enough of the lines around it to be found once.",
        access: Access::Mutating,
        params: &[
            required(
                "path",
                Kind::Name,
                "The file, named from the assets folder.",
            ),
            required("old", Kind::Name, "The text to replace, exactly as it is."),
            required("new", Kind::Text, "The text to put in its place."),
            optional("all", Kind::Flag, "Replace every place `old` is."),
        ],
        run: AgentCall::Edit,
    },
];

/// The tools `role` is offered when its program writes `files` as it does,
/// as `tools/list` entries. Each list is built once, as every request of an
/// agent's asks for its own.
pub(super) fn list(role: Role, files: Files) -> Arc<[Value]> {
    static LISTS: [OnceLock<Arc<[Value]>>; 4] = [const { OnceLock::new() }; 4];
    let at = match (role, files) {
        (Role::Coordinator, Files::Own) => 0,
        (Role::Coordinator, Files::Server) => 1,
        (Role::Worker, Files::Own) => 2,
        (Role::Worker, Files::Server) => 3,
    };
    Arc::clone(LISTS[at].get_or_init(|| entries(role, files)))
}

fn entries(role: Role, files: Files) -> Arc<[Value]> {
    let offered = role.tools(files);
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
    /// A worker's own check found these problems of its task's.
    CheckFailed(String),
}

/// Where the agent tools reach the live prompt: the assets folder its agents
/// work in, where what an agent tells goes, and the claim of the task of the agent `pass` names.
/// `None` when no prompt is live.
pub(in crate::api) trait Runs: Send + Sync {
    fn folder(&self) -> Option<std::path::PathBuf>;
    /// The file, in that folder, of the application the live prompt is about,
    /// when it names one.
    fn app(&self) -> Option<String>;
    /// Whether the live prompt asks for a new application that has no file
    /// yet.
    fn unnamed(&self) -> bool;
    fn tell(&self, pass: &Pass, told: Told) -> bool;
    /// Take the coordinator's plan, checked whole, or say why not.
    fn plan(&self, pass: &Pass, plan: Plan) -> Result<(), String>;
    /// Grant `ask` to the agent's task: all it now holds, or why not.
    fn claim(&self, pass: &Pass, ask: &Ask) -> Result<Claim, String>;
    /// What the agent's task's problems are told apart by.
    fn routing(&self, pass: &Pass) -> Option<Routing>;
    /// Draw what the agent's task has made from `views`, the usual ones when
    /// it names none.
    fn look(&self, pass: &Pass, views: &[View]) -> Result<Look, String>;
    /// Play the application the agent's task is part of.
    fn play(&self, pass: &Pass, play: Play) -> Result<Look, String>;
    /// May the agent write the file at `full`: the path the project names it
    /// by, now its task's, or why not.
    fn write(&self, pass: &Pass, full: &Path) -> Result<String, String>;
    /// The write the agent was let make to the file the project names
    /// `named` is done, whether or not it wrote.
    fn written(&self, named: &str);
}

/// Answers the agent tools the agent `pass` names is offered, for the live
/// prompt of `runs`, its program writing `files` as it does.
pub(in crate::api) struct AgentCalls<R> {
    pub(super) runs: R,
    pub(super) pass: Pass,
    pub(super) files: Files,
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
        let offered = self.pass.role.tools(self.files);
        let tool = AGENT_TOOLS
            .iter()
            .find(|tool| tool.name == name && offered.contains(&tool.name))
            .ok_or_else(|| format!("unknown tool: {name}"))?;
        let args = tool.arguments(arguments)?;
        let folder = self.runs.folder().ok_or("no run is live")?;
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
            AgentCall::Plan => {
                let planned: Plan = args.parse()?;
                let topic = |page: &str| crate::docs::topic_page(page).is_ok();
                let app = self.runs.app();
                plan::check(
                    &folder,
                    app.as_deref(),
                    self.runs.unnamed(),
                    &planned,
                    &Scope::of(&folder),
                    topic,
                )?;
                let tasks = planned.tasks.len();
                self.runs.plan(&self.pass, planned)?;
                Ok(json!({
                    "planned": tasks,
                    "next": "End your turn now; the server runs the tasks and tells you if one fails.",
                }))
            }
            AgentCall::Claim => {
                let ask: Ask = args.parse()?;
                let claim = self.runs.claim(&self.pass, &ask)?;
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
                    issue: asked.issue,
                }))?;
                Ok(
                    json!({ "asked": true, "next": "End your turn now; the answer comes as the next message." }),
                )
            }
            AgentCall::Read => {
                let asked: ReadArgs = args.parse()?;
                files::read(&folder, &asked.path, asked.offset, asked.limit)
                    .map(|text| json!({ "text": text }))
            }
            AgentCall::Find => {
                let asked: FindArgs = args.parse()?;
                Ok(json!({ "files": files::find(&folder, &asked.pattern) }))
            }
            AgentCall::Search => {
                let asked: SearchArgs = args.parse()?;
                let found = files::search(&folder, &asked.text, asked.files.as_deref());
                Ok(json!({ "found": found }))
            }
            AgentCall::Write => {
                let asked: WriteArgs = args.parse()?;
                let (full, _) = files::resolve(&folder, &asked.path)?;
                let named = self.runs.write(&self.pass, &full)?;
                let wrote = files::write(&full, &asked.content);
                self.runs.written(&named);
                wrote.map_err(|e| format!("{named}: {e}"))?;
                Ok(json!({ "written": named }))
            }
            AgentCall::Edit => {
                let asked: EditArgs = args.parse()?;
                let (full, _) = files::resolve(&folder, &asked.path)?;
                let named = self.runs.write(&self.pass, &full)?;
                let replaced = files::edit(&full, &asked.old, &asked.new, asked.all);
                self.runs.written(&named);
                let replaced = replaced.map_err(|e| format!("{named}: {e}"))?;
                Ok(json!({ "edited": named, "replaced": replaced }))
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

    // The check of the project at `folder`, by whose each problem is.
    fn check(&self, folder: &Path) -> Value {
        let checked = check(folder);
        let files = checked.files;
        let Some(routing) = self.runs.routing(&self.pass) else {
            let found = checked.known().problems;
            if found.is_empty() {
                return json!({ "passed": true, "files": files });
            }
            return json!({ "passed": false, "problems": listed(&found) });
        };
        let Judged {
            problems,
            unused,
            dropped,
        } = checked.judged(&routing);
        let before = &routing.before.problems;
        let routed = route(&problems, &routing.wrote, before, &routing.others);
        let mine = listed(&routed.mine);
        if !mine.is_empty() {
            // Only kept for the record, so an ended run loses nothing by it.
            self.runs
                .tell(&self.pass, Told::CheckFailed(mine.join("\n")));
        }
        let mut answer = if problems.is_empty() {
            json!({ "passed": true, "files": files })
        } else {
            json!({ "passed": mine.is_empty(), "problems": mine })
        };
        if !unused.is_empty() {
            answer["unused"] = json!(capped(&unused));
            answer["about_unused"] = json!(
                "No application includes these, so they are not cooked. Include what you \
                 made for this task; leave the rest, but for any in `no_longer_included`."
            );
        }
        if !dropped.is_empty() {
            answer["no_longer_included"] = json!(capped(&dropped));
            answer["about_no_longer_included"] = json!(
                "An application included these when your task began. If your change took \
                 them out, put the `Include` back unless the request was to remove them."
            );
        }
        if !routed.appeared.is_empty() {
            answer["appeared_elsewhere"] = json!(listed(&routed.appeared));
            answer["about_appeared_elsewhere"] = json!(
                "New since this run began, in files you have not written. If your \
                 change caused them, claim those files and fix them."
            );
        }
        if !routed.theirs.is_empty() {
            answer["other_tasks"] = json!(listed(&routed.theirs));
            answer["about_other_tasks"] = json!(
                "In what another task of this request holds while it runs. Leave them to it."
            );
        }
        if !routed.old.is_empty() {
            answer["not_yours"] = json!(listed(&routed.old));
            answer["about_not_yours"] =
                json!("There before your task began. Leave them unless the user asked.");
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
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::sync::Mutex;

    use concinnity_testing::TempTree;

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
    }

    impl Runs for &Fake {
        fn folder(&self) -> Option<PathBuf> {
            self.folder.clone()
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
            };
            self.told.lock().unwrap().push(line);
            true
        }

        fn plan(&self, pass: &Pass, plan: Plan) -> Result<(), String> {
            let titles: Vec<&str> = plan.tasks.iter().map(|t| t.title.as_str()).collect();
            self.told.lock().unwrap().push(format!(
                "{:?} planned {titles:?} {:?}",
                pass.role, plan.answer
            ));
            Ok(())
        }

        fn claim(&self, _: &Pass, ask: &Ask) -> Result<Claim, String> {
            self.told.lock().unwrap().push(format!(
                "claimed {:?} {:?} {:?}",
                ask.new_areas, ask.areas, ask.files
            ));
            Ok(Claim {
                areas: ask.new_areas.iter().cloned().collect(),
                files: ask.files.iter().cloned().collect(),
            })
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

        fn written(&self, _: &str) {}

        fn write(&self, pass: &Pass, full: &Path) -> Result<String, String> {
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
            Ok(named)
        }
    }

    fn call(fake: &Fake, name: &str, arguments: Value) -> Result<Value, String> {
        called(fake, Role::Worker, name, arguments)
    }

    fn called(fake: &Fake, role: Role, name: &str, arguments: Value) -> Result<Value, String> {
        calls(fake, role, Files::Own, name, arguments)
    }

    fn calls(
        fake: &Fake,
        role: Role,
        files: Files,
        name: &str,
        arguments: Value,
    ) -> Result<Value, String> {
        let Value::Object(arguments) = arguments else {
            panic!("an object");
        };
        let pass = Pass {
            role,
            agent: 1,
            task: (role == Role::Worker).then(|| "7.1".to_string()),
        };
        let agent = AgentCalls {
            runs: fake,
            pass,
            files,
        };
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
        tree.write(
            "app.jsonl",
            "[\"AppConfig\",{\"name\":\"arena\"}]\n[\"Include\",{\"path\":\"scenes/old.jsonl\"}]\n\
             [\"Include\",{\"path\":\"scenes/theirs.jsonl\"}]\n",
        );
        tree.write("scenes/theirs.jsonl", "");
        tree.write("scenes/old.jsonl", "[\"NotARealAssetType\",{}]\n");
        tree.write("scenes/left.jsonl", "[\"NotARealAssetType\",{}]\n");
        let before = check(tree.path()).known();
        tree.write("scenes/mine.jsonl", "[\"Lampp\",{}]\n");
        tree.write("scenes/theirs.jsonl", "[\"Lamppp\",{}]\n");
        let fake = Fake {
            routing: Some(Routing {
                wrote: BTreeSet::from(["scenes/mine.jsonl".to_string()]),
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
        assert_eq!(list("problems"), ["scenes/mine.jsonl"]);
        let told = format!("check failed {}", answer["problems"][0].as_str().unwrap());
        assert_eq!(*fake.told.lock().unwrap(), [told], "only its own");
        assert_eq!(list("appeared_elsewhere"), ["scenes/theirs.jsonl"]);
        assert_eq!(list("not_yours"), ["scenes/old.jsonl"]);
        // What the agent wrote is told to it though nothing includes it yet.
        assert_eq!(list("unused"), ["scenes/left.jsonl", "scenes/mine.jsonl"]);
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
        // Among several applications, a new area needs the one the live
        // prompt is about.
        tree.write("bench.jsonl", "[\"AppConfig\",{\"name\":\"bench\"}]\n");
        let lamps = json!({ "tasks": [task("Lamps", "lamps")] });
        let refused = called(&fake, Role::Coordinator, "plan", lamps.clone()).unwrap_err();
        assert!(refused.contains("several applications"), "{refused}");
        let about = Fake {
            app: Some("bench.jsonl".into()),
            ..live(&tree)
        };
        let planned = called(&about, Role::Coordinator, "plan", lamps).unwrap();
        assert_eq!(planned["planned"], 1);
        std::fs::remove_file(tree.join("bench.jsonl")).unwrap();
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
        for tool in ["claim", "check", "look", "play", "done"] {
            let refused = called(&fake, Role::Coordinator, tool, json!({})).unwrap_err();
            assert_eq!(refused, format!("unknown tool: {tool}"));
        }
    }

    #[test]
    fn each_role_is_listed_its_tools_with_their_schemas() {
        let names = |role| -> Vec<Value> {
            list(role, Files::Own)
                .iter()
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
                json!("play"),
                json!("ask"),
                json!("done")
            ]
        );
        assert_eq!(
            names(Role::Coordinator),
            [json!("docs"), json!("plan"), json!("ask")]
        );
        assert_eq!(
            list(Role::Worker, Files::Own)[5]["inputSchema"]["required"],
            json!(["question"])
        );
        let tasks = &list(Role::Coordinator, Files::Own)[1]["inputSchema"]["properties"]["tasks"];
        assert_eq!(tasks["items"]["required"], json!(["title", "brief"]));
        assert_eq!(tasks["items"]["properties"]["after"]["type"], "array");
    }

    #[test]
    fn the_servers_file_tools_are_offered_only_to_a_program_that_uses_them() {
        let names = |role, files| -> Vec<String> {
            list(role, files)
                .iter()
                .map(|tool| tool["name"].as_str().unwrap().to_string())
                .collect()
        };
        for tool in ["read", "find", "search", "write", "edit"] {
            assert!(
                !names(Role::Worker, Files::Own).contains(&tool.into()),
                "{tool}"
            );
            assert!(
                names(Role::Worker, Files::Server).contains(&tool.into()),
                "{tool}"
            );
        }
        let coordinator = names(Role::Coordinator, Files::Server);
        assert!(coordinator.contains(&"read".into()));
        assert!(!coordinator.contains(&"write".into()));
        let tree = TempTree::new();
        let fake = live(&tree);
        let refused = calls(
            &fake,
            Role::Coordinator,
            Files::Server,
            "write",
            json!({ "path": "a.jsonl", "content": "" }),
        )
        .unwrap_err();
        assert_eq!(refused, "unknown tool: write");
        let refused = call(&fake, "read", json!({ "path": "a.jsonl" })).unwrap_err();
        assert_eq!(refused, "unknown tool: read");
    }

    #[test]
    fn a_server_write_is_asked_of_the_run_for_the_task_and_then_made() {
        let tree = TempTree::new();
        tree.write("scenes/lamp.jsonl", "[\"PointLight\",{}]\n");
        let fake = live(&tree);
        let server = |name: &str, arguments: Value| {
            calls(&fake, Role::Worker, Files::Server, name, arguments)
        };
        let written = server(
            "write",
            json!({ "path": "scenes/market.jsonl", "content": "[]\n" }),
        )
        .unwrap();
        assert_eq!(written["written"], "scenes/market.jsonl");
        let edited = server(
            "edit",
            json!({ "path": "scenes/lamp.jsonl", "old": "PointLight", "new": "SpotLight" }),
        )
        .unwrap();
        assert_eq!(edited["replaced"], 1);
        assert_eq!(
            std::fs::read_to_string(tree.join("scenes/lamp.jsonl")).unwrap(),
            "[\"SpotLight\",{}]\n"
        );
        let read = server("read", json!({ "path": "scenes/market.jsonl" })).unwrap();
        assert!(read["text"].as_str().unwrap().contains("[]"), "{read}");
        assert_eq!(
            *fake.told.lock().unwrap(),
            [
                "7.1 wrote scenes/market.jsonl",
                "7.1 wrote scenes/lamp.jsonl"
            ]
        );

        let refusing = Fake {
            refuse: Some("scenes/x.jsonl is not yours".into()),
            ..live(&tree)
        };
        let refused = calls(
            &refusing,
            Role::Worker,
            Files::Server,
            "write",
            json!({ "path": "scenes/x.jsonl", "content": "[]\n" }),
        )
        .unwrap_err();
        assert_eq!(refused, "scenes/x.jsonl is not yours");
        assert!(!tree.join("scenes/x.jsonl").exists());
    }
}
