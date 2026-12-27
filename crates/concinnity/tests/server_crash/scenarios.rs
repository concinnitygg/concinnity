//! The scenarios. A new one is a function here, listed in `all`.

use super::scenario::{
    APP, Edit, End, Event, Files, Kill, Left, PICTURE, Raced, Scenario, Sight, Step, Task, Undo,
    app, area, include, joined, light,
};

const KIT: &str = "assets/kit.jsonl";
/// A line no project may have. Another with its type is the same mistake.
pub(crate) const BROKEN: &str = "[\"NotARealAssetType\",{}]\n";
/// A line that is no entry.
pub(crate) const UNREAD: &str = "nonsense\n";

// The mistake of `BROKEN` in an asset of its own.
macro_rules! broken {
    ($id:literal) => {
        concat!("[\"NotARealAssetType\",{\"$id\":\"", $id, "\"}]\n")
    };
}

// Another application's file.
const GARDEN: &str = "garden.jsonl";

const NOT_INCLUDED: &str = "no application includes this file";

// What the cook says of a picture that is none.
const NOT_A_PNG: &str = "Invalid PNG signature";

// The tokens a prompt may use, and that a step uses to reach that.
const TOKENS: u64 = 500_000;

pub(crate) fn all() -> Vec<Scenario> {
    let mut all = vec![
        before_any_write(),
        two_tasks(),
        edited_between_tasks(),
        edited_before_the_next_write(),
        edited_before_the_next_edit(),
        edited_after_the_last_write("edited_after_the_last_write", Event::Holding("one")),
        edited_after_the_last_write("edited_after_the_kill", Event::Killed),
        a_failed_task_is_mended(),
        a_fix_handed_back_is_mended(),
        one_of_two_fails(),
        one_of_two_on_a_file_fails(),
        a_shared_file_a_dead_task_broke_is_mended(),
        beside_a_half_done_area("beside_a_half_done_area", false),
        beside_a_half_done_area("beside_a_half_done_area_begun_last", true),
        after_a_done_area(),
        beside_a_picture_that_does_not_cook(),
        a_done_areas_include_is_taken_out(),
        a_running_areas_include_is_taken_out(),
        three_areas_beside_an_old_error("three_areas_beside_an_old_error", BROKEN),
        three_areas_beside_an_old_error("three_areas_beside_a_line_that_does_not_parse", UNREAD),
        an_area_is_included_once_told("an_area_is_included_once_told", APP),
        an_area_is_included_once_told("an_area_is_included_in_one_of_several", GARDEN),
        an_area_never_included(),
        two_on_a_file_that_keep_breaking_it(),
        two_race_on_a_file(),
        two_on_a_file_with_an_edit_between(),
        an_old_problem_is_mended(),
        a_polish_breaks("polish_fails", End::Fails("NotARealAssetType"), None),
        a_polish_breaks(
            "polish_out_of_tokens",
            End::Fails("token limit"),
            Some(TOKENS),
        ),
        polish_breaks_the_cook("polish_dies", End::Dies, vec![], false),
        polish_breaks_the_cook(
            "polish_out_of_tokens_before_its_cook",
            End::Fails("token limit"),
            vec![Step::Spend(TOKENS)],
            false,
        ),
        polish_breaks_the_cook(
            "polish_out_of_tokens_with_the_cook_mended",
            End::Fails("token limit"),
            vec![
                Step::Told(NOT_A_PNG),
                Step::Write(KIT.to_string(), light("mended")),
                Step::Spend(TOKENS),
            ],
            true,
        ),
        polish_breaks_the_cook("polish_cut_short", End::Cut, vec![], false),
        edited_during_the_undo(),
    ];
    all.extend(writes_cut_short());
    all.extend(races_cut_short());
    all.extend(areas_cut_short());
    all.extend(applications_cut_short());
    all.extend(open_folder());
    all.push(told_whether_it_runs_commands());
    all.push(commands_with_no_sandbox());
    all.push(a_command_a_write_and_an_edit_side_by_side());
    if commands_here() {
        all.extend(commands());
    }
    if cfg!(unix) {
        all.extend(commands_left_running());
    }
    all
}

// Whether a worker runs commands on this machine, as the server decides it for
// Claude Code: not on Windows, and on Linux only where the tools its sandbox
// runs on do.
fn commands_here() -> bool {
    let runs = |program: &str, args: &[&str]| {
        std::process::Command::new(program)
            .args(args)
            .output()
            .is_ok_and(|ran| ran.status.success())
    };
    if cfg!(windows) {
        false
    } else if cfg!(target_os = "linux") {
        let bwrap = [
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--unshare-net",
            "true",
        ];
        runs("bwrap", &bwrap) && runs("socat", &["-V"])
    } else {
        true
    }
}

// What a worker is told of commands, and whether it is given its shell, which a
// lead never is.
fn told_whether_it_runs_commands() -> Scenario {
    let here = commands_here();
    let told = if here {
        "You can run commands with your shell"
    } else {
        "You cannot run commands"
    };
    let start = with_kit(light("lamp"));
    let mut steps = vec![
        Step::Runs(here),
        Step::Knows(told),
        Step::Knows("## Commands"),
    ];
    if here {
        steps.push(Step::Sandboxed(true));
    }
    Scenario {
        tasks: vec![Task::writes("one", &[KIT], steps, End::Cut)],
        left: vec![start.clone()],
        start,
        ..Scenario::of("told_whether_it_runs_commands")
    }
}

// With the user's sandbox off, a worker runs commands on every machine, with no
// sandbox and the web, and may write beside the project; the server's own
// tools keep to it.
fn commands_with_no_sandbox() -> Scenario {
    let start = with_kit(light("lamp"));
    let steps = vec![
        Step::Runs(true),
        Step::Sandboxed(false),
        Step::Knows("The user has turned the sandbox off"),
        Step::ShellOutside("outside.txt", "made\n".to_string()),
        Step::Refused("../outside.txt", "x".to_string(), "outside the project"),
    ];
    Scenario {
        tasks: vec![Task::writes("one", &[KIT], steps, End::Cut)],
        left: vec![start.clone()],
        start,
        sandboxed: false,
        ..Scenario::of("commands_with_no_sandbox")
    }
}

// What an agent's commands change, past the server's tools.
fn commands() -> Vec<Scenario> {
    vec![
        a_file_a_command_changed_is_read_again(),
        a_command_changes_a_file_the_prompt_wrote(),
        a_file_a_command_made_is_not_undone(),
        a_command_that_breaks_the_application_is_checked(),
        a_command_left_running_ends(
            "a_command_left_running_ends_with_the_server",
            Left::Grouped,
            Kill::Played,
            true,
        ),
    ]
}

// What a task is told of problems in lines no task wrote.
const NOT_YOURS: &str = "appeared in lines you have not written";

const GENERATED: &str = "assets/generated.jsonl";
const USERS: &str = "assets/users.jsonl";
const BAD_PNG: &str = "assets/bad.png";

// The project of `a_command_a_write_and_an_edit_side_by_side`, with each file
// the application includes as given.
fn side_by_side(kit: String, generated: String, users: String) -> Files {
    let includes = [include(KIT), include(GENERATED), include(USERS)];
    vec![
        (APP.to_string(), app(&includes)),
        (KIT.to_string(), kit),
        (GENERATED.to_string(), generated),
        (USERS.to_string(), users),
        (BAD_PNG.to_string(), "no picture\n".to_string()),
    ]
}

// A picture that does not cook, which the user adds.
fn bad_texture() -> String {
    format!("[\"Texture\",{{\"$id\":\"tex\",\"source\":\"{BAD_PNG}\"}}]\n")
}

// Two tasks with commands and no sandbox run side by side: one changes a file
// the application includes by a command, the other writes another with the
// server's tools, and the user adds a picture that does not cook to a third.
// The problem in the line the second wrote is that one's to fix, and the first
// waits for it; the cook's error in the user's line is no one's, so each is told
// it is in a line it did not write, and the prompt shows it. Neither is sent to
// fix what it did not write, though all three files changed while it ran.
fn a_command_a_write_and_an_edit_side_by_side() -> Scenario {
    let commanded = vec![
        Step::Await(Event::Edited),
        Step::Shell(GENERATED, light("generated")),
        Step::Told(NOT_YOURS),
    ];
    let wrote = vec![
        Step::Rewrite(KIT.to_string(), light("lantern") + BROKEN),
        Step::Mark(Event::Wrote("wrote")),
        Step::Await(Event::Edited),
        Step::Told("NotARealAssetType"),
        Step::Rewrite(KIT.to_string(), light("lantern")),
        Step::Told(NOT_YOURS),
    ];
    Scenario {
        start: side_by_side(light("lamp"), light("made"), light("mine")),
        tasks: vec![
            Task::writes("commanded", &[], commanded, End::Done),
            Task::writes("wrote", &[KIT], wrote, End::Done),
        ],
        edit: Some(Edit {
            once: Event::Wrote("wrote"),
            file: USERS,
            line: bad_texture(),
        }),
        kill: Kill::Ended,
        left: vec![side_by_side(
            light("lantern"),
            light("generated"),
            light("mine") + &bad_texture(),
        )],
        // The user's edit is no write of the prompt's either.
        commanded: vec![GENERATED, USERS],
        sandboxed: false,
        shows: Some("failed to read PNG info"),
        undo: Undo::RestoresTo(|| {
            side_by_side(
                light("lamp"),
                light("generated"),
                light("mine") + &bad_texture(),
            )
        }),
        ..Scenario::of("a_command_a_write_and_an_edit_side_by_side")
    }
}

// What an agent's commands with no sandbox leave running, however they leave
// it, ends with the server and with a Stop.
fn commands_left_running() -> Vec<Scenario> {
    vec![
        a_command_left_running_ends(
            "a_command_with_no_sandbox_left_running_ends_with_the_server",
            Left::Grouped,
            Kill::Played,
            false,
        ),
        a_command_left_running_ends(
            "a_command_forked_away_ends_with_the_server",
            Left::Forked,
            Kill::Played,
            false,
        ),
        a_command_left_running_ends(
            "a_command_forked_away_ends_with_a_stop",
            Left::Forked,
            Kill::Stopped,
            false,
        ),
        a_command_left_running_ends(
            "a_command_backgrounded_in_its_own_session_ends_with_the_server",
            Left::Backgrounded,
            Kill::Played,
            false,
        ),
        a_command_left_running_ends(
            "a_command_backgrounded_in_its_own_session_ends_with_a_stop",
            Left::Backgrounded,
            Kill::Stopped,
            false,
        ),
    ]
}

// A command changes a file its agent read: the agent's next write is refused
// until it reads the file again. The command's change is no write of the
// prompt's, so the Undo leaves it.
fn a_file_a_command_changed_is_read_again() -> Scenario {
    let steps = vec![
        Step::Read(KIT),
        Step::Shell(KIT, light("built")),
        Step::Refused(KIT, light("mine"), "read it again"),
        Step::Append(KIT, light("second")),
    ];
    Scenario {
        start: with_kit(light("lamp")),
        tasks: vec![Task::writes("one", &[KIT], steps, End::Done)],
        kill: Kill::Ended,
        left: vec![with_kit(light("built") + &light("second"))],
        undo: Undo::RestoresTo(|| with_kit(light("built"))),
        ..Scenario::of("a_file_a_command_changed_is_read_again")
    }
}

// A command changes a file the prompt wrote: the Undo is refused, naming it.
fn a_command_changes_a_file_the_prompt_wrote() -> Scenario {
    let steps = vec![
        Step::Rewrite(KIT.to_string(), light("lantern")),
        Step::Shell(KIT, light("built")),
    ];
    Scenario {
        start: with_kit(light("lamp")),
        tasks: vec![Task::writes("one", &[KIT], steps, End::Done)],
        kill: Kill::Ended,
        left: vec![with_kit(light("built"))],
        undo: Undo::Refused(KIT),
        ..Scenario::of("a_command_changes_a_file_the_prompt_wrote")
    }
}

const BUILD_LOG: &str = "build/out.log";

// A command makes a file the prompt never wrote: the Undo takes back the
// prompt's own change and leaves that file.
fn a_file_a_command_made_is_not_undone() -> Scenario {
    let steps = vec![
        Step::Rewrite(KIT.to_string(), light("lantern")),
        Step::Shell(BUILD_LOG, "built\n".to_string()),
    ];
    let mut left = with_kit(light("lantern"));
    left.push((BUILD_LOG.to_string(), "built\n".to_string()));
    Scenario {
        start: with_kit(light("lamp")),
        fix: Some(Task::writes("one", &[KIT], steps, End::Done)),
        kill: Kill::Ended,
        left: vec![left],
        commanded: vec![BUILD_LOG],
        undo: Undo::RestoresTo(|| {
            let mut files = with_kit(light("lamp"));
            files.push((BUILD_LOG.to_string(), "built\n".to_string()));
            files
        }),
        ..Scenario::of("a_file_a_command_made_is_not_undone")
    }
}

const NOTES_MD: &str = "notes.md";

// A command breaks a file the application includes, though the agent's own
// writes change nothing it builds: the server checks the task all the same.
// It cannot tell who changed the file, so the problem is the agent's to look at
// but not to fix, as one in a line no task wrote is, and the prompt shows it.
fn a_command_that_breaks_the_application_is_checked() -> Scenario {
    let steps = vec![
        Step::Write(NOTES_MD.to_string(), "# Notes\n".to_string()),
        Step::Shell(KIT, BROKEN.to_string()),
        Step::Told(NOT_YOURS),
    ];
    let mut left = with_kit(BROKEN.to_string());
    left.push((NOTES_MD.to_string(), "# Notes\n".to_string()));
    Scenario {
        start: with_kit(light("lamp")),
        fix: Some(Task::writes("one", &[NOTES_MD], steps, End::Done)),
        kill: Kill::Ended,
        left: vec![left],
        commanded: vec![KIT],
        shows: Some("NotARealAssetType"),
        undo: Undo::RestoresTo(|| with_kit(BROKEN.to_string())),
        ..Scenario::of("a_command_that_breaks_the_application_is_checked")
    }
}

// A command leaves a process running as `left` says, and the prompt is ended as
// `kill` says: the process ends with it.
fn a_command_left_running_ends(
    name: &'static str,
    left: Left,
    kill: Kill,
    sandboxed: bool,
) -> Scenario {
    let start = with_kit(light("lamp"));
    Scenario {
        tasks: vec![Task::writes(
            "one",
            &[KIT],
            vec![Step::Spawns(left)],
            End::Cut,
        )],
        left: vec![start.clone()],
        start,
        sandboxed,
        kill,
        ..Scenario::of(name)
    }
}

// The project's application, which includes `KIT`, and that file as `kit`.
fn with_kit(kit: String) -> Files {
    vec![
        (APP.to_string(), app(&[include(KIT)])),
        (KIT.to_string(), kit),
    ]
}

fn before_any_write() -> Scenario {
    let start = with_kit(light("lamp"));
    Scenario {
        tasks: vec![Task::writes("one", &[KIT], vec![Step::Read(KIT)], End::Cut)],
        left: vec![start.clone()],
        start,
        ..Scenario::of("before_any_write")
    }
}

fn two_tasks() -> Scenario {
    let mut left = vec![(APP.to_string(), app(&[joined("one"), joined("two")]))];
    left.extend(area("one"));
    left.extend(area("two"));
    let mut other = left.clone();
    other[0].1 = app(&[joined("two"), joined("one")]);
    Scenario {
        tasks: vec![
            Task::makes_area(APP, "one", vec![], End::Cut),
            Task::makes_area(APP, "two", vec![], End::Cut),
        ],
        left: vec![left, other],
        ..Scenario::of("two_tasks")
    }
}

// The user edits a file of a finished task's, and then another task writes it
// too, having read it. The edit stays, and the Undo, which would take it away,
// is refused.
fn edited_between_tasks() -> Scenario {
    let (mine, extra) = (light("first.mine"), light("first.extra"));
    // Holds the last task back until the edit is made.
    let gate = Task::writes(
        "gate",
        &["assets/gate.jsonl"],
        vec![
            Step::Write("assets/gate.jsonl".to_string(), light("gate_lamp")),
            Step::Await(Event::Edited),
        ],
        End::Done,
    );
    let first = "assets/areas/first/first.jsonl";
    let last = Task {
        after: vec![1, 2],
        ..Task::writes(
            "last",
            &["assets/last.jsonl"],
            vec![Step::Append(first, extra.clone())],
            End::Cut,
        )
    };
    let mut left = vec![
        (APP.to_string(), app(&[joined("first")])),
        ("assets/gate.jsonl".to_string(), light("gate_lamp")),
    ];
    left.extend(area("first"));
    for (path, text) in &mut left {
        if path == first {
            text.push_str(&mine);
            text.push_str(&extra);
        }
    }
    Scenario {
        tasks: vec![
            Task::makes_area(APP, "first", vec![], End::Done),
            gate,
            last,
        ],
        edit: Some(Edit {
            once: Event::Over("first"),
            file: first,
            line: mine,
        }),
        left: vec![left],
        undo: Undo::Refused(first),
        ..Scenario::of("edited_between_tasks")
    }
}

// The user edits a file between two of its agent's writes: the next is refused
// until the agent has read the file again.
fn edited_before_the_next_write() -> Scenario {
    let mine = light("mine");
    let steps = vec![
        Step::Refused(KIT, light("first"), "have not read it"),
        Step::Read(KIT),
        Step::Write(KIT.to_string(), light("first")),
        Step::Mark(Event::Wrote("one")),
        Step::Await(Event::Edited),
        Step::Refused(KIT, light("second"), "read it again"),
        Step::Append(KIT, light("second")),
    ];
    let kit = [light("first"), mine.clone(), light("second")].concat();
    Scenario {
        start: with_kit(light("lamp")),
        tasks: vec![Task::writes("one", &[KIT], steps, End::Done)],
        edit: Some(Edit {
            once: Event::Wrote("one"),
            file: KIT,
            line: mine,
        }),
        kill: Kill::Ended,
        left: vec![with_kit(kit)],
        undo: Undo::Refused(KIT),
        ..Scenario::of("edited_before_the_next_write")
    }
}

// As above, for an agent that changes a part of the file.
fn edited_before_the_next_edit() -> Scenario {
    let mine = light("mine");
    let part = |why| Step::EditRefused(KIT, light("lamp"), light("lantern"), why);
    let steps = vec![
        part("have not read it"),
        Step::Refused(KIT, light("lantern"), "have not read it"),
        Step::Read(KIT),
        Step::Mark(Event::Wrote("one")),
        Step::Await(Event::Edited),
        part("read it again"),
        Step::Read(KIT),
        Step::Edit(KIT, light("lamp"), light("lantern")),
    ];
    let start = with_kit(light("lamp"));
    Scenario {
        start,
        tasks: vec![Task::writes("one", &[KIT], steps, End::Cut)],
        edit: Some(Edit {
            once: Event::Wrote("one"),
            file: KIT,
            line: mine.clone(),
        }),
        left: vec![with_kit(light("lantern") + &mine)],
        undo: Undo::RestoresTo(with_mine),
        ..Scenario::of("edited_before_the_next_edit")
    }
}

fn with_mine() -> Files {
    with_kit(light("lamp") + &light("mine"))
}

// The user edits a file its agent wrote last, and the server is killed.
fn edited_after_the_last_write(name: &'static str, once: Event) -> Scenario {
    let mine = light("mine");
    let steps = vec![
        Step::Read(KIT),
        Step::Write(KIT.to_string(), light("lantern")),
    ];
    Scenario {
        start: with_kit(light("lamp")),
        tasks: vec![Task::writes("one", &[KIT], steps, End::Cut)],
        left: vec![with_kit(light("lantern") + &mine)],
        edit: Some(Edit {
            once,
            file: KIT,
            line: mine,
        }),
        undo: Undo::Refused(KIT),
        ..Scenario::of(name)
    }
}

// A task that mends the file a failed one broke once the server tells its agent
// what is wrong there: its cook runs.
fn mends(path: &'static str) -> Task {
    let steps = vec![
        Step::Told("NotARealAssetType"),
        Step::Rewrite(path.to_string(), light("mended")),
    ];
    Task::writes("mend", &[path], steps, End::Done)
}

fn breaks(title: &'static str, first: Vec<Step>, end: End) -> Task {
    let mut steps = first;
    steps.push(Step::Read(KIT));
    steps.push(Step::Write(KIT.to_string(), BROKEN.to_string()));
    Task::writes(title, &[KIT], steps, end)
}

// What the planner is told of what `breaks` left.
fn told() -> Vec<String> {
    vec![
        format!("Changed: {KIT}."),
        format!("{KIT}:1: "),
        "NotARealAssetType".to_string(),
    ]
}

// What a failed task changed stays, the next planner is told of it, and the
// task that mends it is cooked.
fn a_failed_task_is_mended() -> Scenario {
    Scenario {
        start: with_kit(light("lamp")),
        tasks: vec![breaks("break", vec![], End::Fails("NotARealAssetType"))],
        again: vec![mends(KIT)],
        told: told(),
        kill: Kill::Ended,
        left: vec![with_kit(light("mended"))],
        ..Scenario::of("a_failed_task_is_mended")
    }
}

fn a_fix_handed_back_is_mended() -> Scenario {
    let mut told = told();
    told.push("it needs a new part".to_string());
    Scenario {
        start: with_kit(light("lamp")),
        fix: Some(breaks(
            "small",
            vec![],
            End::HandsBack("it needs a new part"),
        )),
        tasks: vec![mends(KIT)],
        told,
        kill: Kill::Ended,
        left: vec![with_kit(light("mended"))],
        ..Scenario::of("a_fix_handed_back_is_mended")
    }
}

// The project had an error before the prompt. A task that writes its line anew
// and leaves the error there is told of it.
fn an_old_problem_is_mended() -> Scenario {
    let steps = vec![
        Step::Rewrite(
            KIT.to_string(),
            light("lamp") + "[\"NotARealAssetType\", {}]\n",
        ),
        Step::Told("NotARealAssetType"),
        Step::Write(KIT.to_string(), light("lamp")),
    ];
    Scenario {
        start: with_kit(BROKEN.to_string()),
        fix: Some(Task::writes("small", &[KIT], steps, End::Done)),
        kill: Kill::Ended,
        left: vec![with_kit(light("lamp"))],
        ..Scenario::of("an_old_problem_is_mended")
    }
}

// The polish breaks what a done task wrote: the prompt is done all the same, and
// shows what is wrong.
fn a_polish_breaks(name: &'static str, end: End, token_limit: Option<u64>) -> Scenario {
    let first = vec![Step::Rewrite(KIT.to_string(), light("lantern"))];
    let mut polish = breaks("Polish", vec![], end);
    polish.steps.extend(token_limit.map(Step::Spend));
    Scenario {
        start: with_kit(light("lamp")),
        tasks: vec![Task::writes("one", &[KIT], first, End::Done)],
        polish: Some(polish),
        token_limit,
        shows: Some("NotARealAssetType"),
        kill: Kill::Ended,
        left: vec![with_kit(BROKEN.to_string())],
        ..Scenario::of(name)
    }
}

// The polish names a picture that is none, which the check does not see and the
// cook fails on, and does `then`, which leaves that `mended` or not.
fn polish_breaks_the_cook(name: &'static str, end: End, then: Vec<Step>, mended: bool) -> Scenario {
    let picture = "[\"Texture\",{\"$id\":\"tex\",\"source\":\"assets/bad.png\"}]\n";
    let with = |kit: String| {
        let mut files = with_kit(kit);
        files.push(("assets/bad.png".to_string(), "no picture".to_string()));
        files
    };
    let first = vec![Step::Rewrite(KIT.to_string(), light("lantern"))];
    let mut steps = vec![Step::Rewrite(KIT.to_string(), picture.to_string())];
    steps.extend(then);
    let ended = end != End::Cut;
    let left = if mended {
        light("mended")
    } else {
        picture.to_string()
    };
    Scenario {
        start: with(light("lamp")),
        tasks: vec![Task::writes("one", &[KIT], first, End::Done)],
        polish: Some(Task::writes("Polish", &[KIT], steps, end)),
        token_limit: Some(TOKENS),
        shows: (ended && !mended).then_some(NOT_A_PNG),
        kill: if ended { Kill::Ended } else { Kill::Played },
        left: vec![with(left)],
        ..Scenario::of(name)
    }
}

// The user edits the last of many files while the Undo is putting them back.
fn edited_during_the_undo() -> Scenario {
    const FIRST: &str = "assets/many/00.jsonl";
    const LAST: &str = "assets/many/59.jsonl";
    let files = |of: &str| -> Files {
        let many = (0..60).map(|n| {
            let path = format!("assets/many/{n:02}.jsonl");
            (path, light(&format!("{of}{n}")))
        });
        [(APP.to_string(), app(&[]))]
            .into_iter()
            .chain(many)
            .collect()
    };
    let texts = files("lantern").into_iter().skip(1);
    let steps = texts.map(|(path, text)| Step::Rewrite(path, text));
    Scenario {
        start: files("lamp"),
        tasks: vec![Task::writes("one", &[FIRST], steps.collect(), End::Cut)],
        left: vec![files("lantern")],
        undo: Undo::Overtaken(FIRST, LAST),
        ..Scenario::of("edited_during_the_undo")
    }
}

// Two tasks run at once, and one fails: the other is done all the same.
fn one_of_two_fails() -> Scenario {
    let one = Task::makes_area(
        APP,
        "one",
        vec![Step::Await(Event::Began("break"))],
        End::Done,
    );
    let mut left = vec![
        (APP.to_string(), app(&[include(KIT), joined("one")])),
        (KIT.to_string(), light("mended")),
    ];
    left.extend(area("one"));
    Scenario {
        start: with_kit(light("lamp")),
        tasks: vec![
            breaks(
                "break",
                vec![Step::Await(Event::Began("one"))],
                End::Fails("NotARealAssetType"),
            ),
            one,
        ],
        again: vec![mends(KIT)],
        told: told(),
        kill: Kill::Ended,
        left: vec![left],
        ..Scenario::of("one_of_two_fails")
    }
}

// A file of the project's own, whose line ends and missing last one an undo
// must keep.
const LONG: &str = "assets/long.jsonl";

// Almost as much as one call may carry, all of it `letter`'s.
fn long(letter: &str) -> String {
    light(&letter.repeat(80)).repeat(8_000)
}

// The server is killed at each point of one long write, and then at some
// moment of many.
fn writes_cut_short() -> Vec<Scenario> {
    let was = [light("a").trim_end(), light("b").trim_end()].join("\r\n");
    let start = vec![(APP.to_string(), app(&[])), (LONG.to_string(), was)];
    let holds = |text: String| vec![(APP.to_string(), app(&[])), (LONG.to_string(), text)];
    let at = |name, kill, step: Step| Scenario {
        start: start.clone(),
        tasks: vec![Task::writes(
            "one",
            &[LONG],
            vec![Step::Read(LONG), step],
            End::Cut,
        )],
        kill,
        left: vec![start.clone(), holds(long("x")), holds(long("y"))],
        ..Scenario::of(name)
    };
    let once = || Step::Write(LONG.to_string(), long("x"));
    let swap = || Step::Swap(LONG, long("x"), long("y"));
    let written = Sight::Written(LONG);
    vec![
        at("write_kept", Kill::Seen(Sight::Kept), once()),
        at("write_noted", Kill::Seen(Sight::Noted), once()),
        at("write_begun", Kill::Seen(Sight::Partial(LONG)), once()),
        at("write_made", Kill::Seen(written), once()),
        at("writes_after_1_ms", Kill::After(written, 1), swap()),
        at("writes_after_20_ms", Kill::After(written, 20), swap()),
        at("writes_after_45_ms", Kill::After(written, 45), swap()),
        at("writes_after_90_ms", Kill::After(written, 90), swap()),
        at("writes_after_170_ms", Kill::After(written, 170), swap()),
    ]
}

// The project in each state of making the area `one` for the application in
// `file`, whose text is `text`.
fn making_an_area(before: &Files, file: &str, text: &str) -> Vec<Files> {
    let mut states = vec![before.clone()];
    // The file an index includes comes before it.
    for made in area("one").into_iter().rev() {
        let mut state = states[states.len() - 1].clone();
        state.push(made);
        states.push(state);
    }
    let mut joins = states[states.len() - 1].clone();
    for (path, held) in &mut joins {
        if path == file {
            *held = format!("{text}{}", joined("one"));
        }
    }
    states.push(joins);
    states
}

fn areas_cut_short() -> Vec<Scenario> {
    let at = |name, sight| {
        let of = Scenario::of(name);
        Scenario {
            tasks: vec![Task::makes_area(APP, "one", vec![], End::Cut)],
            kill: Kill::Seen(sight),
            left: making_an_area(&of.start, APP, &app(&[])),
            ..of
        }
    };
    vec![
        at("area_noted", Sight::Noted),
        at("area_begun", Sight::Written("assets/areas/one/one.jsonl")),
        at("area_joined", Sight::Written(APP)),
    ]
}

fn applications_cut_short() -> Vec<Scenario> {
    const NIGHT: &str = "night.jsonl";
    let text = "[\"AppConfig\",{\"name\":\"Night\"}]\n";
    let at = |name, sight| {
        let of = Scenario::of(name);
        let mut made = of.start.clone();
        made.push((NIGHT.to_string(), text.to_string()));
        let mut left = making_an_area(&made, NIGHT, text);
        left.push(of.start.clone());
        Scenario {
            title: Some("Night"),
            tasks: vec![Task::makes_area(NIGHT, "one", vec![], End::Cut)],
            kill: Kill::Seen(sight),
            left,
            ..of
        }
    };
    vec![
        at("application_noted", Sight::Noted),
        at("application_made", Sight::Written(NIGHT)),
        at(
            "application_joined",
            Sight::Written("assets/areas/one/one.jsonl"),
        ),
    ]
}

// Two tasks that add lines to `KIT` at once, so many each.
fn racers(lines: usize, end: End) -> Vec<Task> {
    let racer = |title, other| {
        let steps = vec![Step::Await(Event::Began(other)), Step::Race(KIT, lines)];
        Task::writes(title, &[KIT], steps, end)
    };
    vec![racer("one", "two"), racer("two", "one")]
}

// Every line of both is there in the end, and both tasks are done.
fn two_race_on_a_file() -> Scenario {
    const LINES: usize = 60;
    let start = with_kit(light("lamp"));
    Scenario {
        tasks: racers(LINES, End::Done),
        kill: Kill::Ended,
        left: vec![start.clone()],
        raced: Some(Raced {
            file: KIT,
            lines: Some(LINES),
        }),
        start,
        ..Scenario::of("two_race_on_a_file")
    }
}

// The server is killed while two agents write one file, which holds whole lines
// of both. The user then edits it, or not.
fn races_cut_short() -> Vec<Scenario> {
    let at = |name, ms| Scenario {
        start: with_kit(light("lamp")),
        // Far more than are added before the server is killed.
        tasks: racers(100_000, End::Cut),
        kill: Kill::After(Sight::Written(KIT), ms),
        left: vec![with_kit(light("lamp"))],
        raced: Some(Raced {
            file: KIT,
            lines: None,
        }),
        ..Scenario::of(name)
    };
    let mine = light("mine");
    let edited = Scenario {
        left: vec![with_kit(light("lamp") + &mine)],
        edit: Some(Edit {
            once: Event::Killed,
            file: KIT,
            line: mine,
        }),
        undo: Undo::Refused(KIT),
        ..at("race_after_60_ms_then_edited", 60)
    };
    vec![
        at("race_after_0_ms", 0),
        at("race_after_10_ms", 10),
        at("race_after_35_ms", 35),
        at("race_after_120_ms", 120),
        edited,
    ]
}

// One agent has read the file when the other writes it, and then the user edits
// it: the first is refused until it has read all of that, which stays.
fn two_on_a_file_with_an_edit_between() -> Scenario {
    let mine = light("mine");
    let one = vec![
        Step::Read(KIT),
        Step::Mark(Event::Wrote("one")),
        Step::Await(Event::Edited),
        Step::Refused(KIT, light("one_lamp"), "read it again"),
        Step::Add(KIT, light("one_lamp")),
    ];
    let two = vec![
        Step::Await(Event::Wrote("one")),
        Step::Add(KIT, light("two_lamp")),
        Step::Mark(Event::Wrote("two")),
        Step::Await(Event::Edited),
    ];
    let kit = [
        &light("lamp"),
        &light("two_lamp"),
        &mine,
        &light("one_lamp"),
    ];
    Scenario {
        start: with_kit(light("lamp")),
        tasks: vec![
            Task::writes("one", &[KIT], one, End::Done),
            Task::writes("two", &[KIT], two, End::Done),
        ],
        left: vec![with_kit(kit.map(String::as_str).concat())],
        edit: Some(Edit {
            once: Event::Wrote("two"),
            file: KIT,
            line: mine,
        }),
        kill: Kill::Ended,
        undo: Undo::Refused(KIT),
        ..Scenario::of("two_on_a_file_with_an_edit_between")
    }
}

// One task is done with a file another then breaks: what both changed stays, the
// next planner is told of it, and the task that mends it is cooked.
fn one_of_two_on_a_file_fails() -> Scenario {
    let one = vec![Step::Add(KIT, light("one_lamp"))];
    let breaks = vec![
        Step::Await(Event::Over("one")),
        Step::Add(KIT, BROKEN.to_string()),
    ];
    Scenario {
        start: with_kit(light("lamp")),
        tasks: vec![
            Task::writes("one", &[KIT], one, End::Done),
            Task::writes("break", &[KIT], breaks, End::Fails("NotARealAssetType")),
        ],
        again: vec![mends(KIT)],
        told: vec![format!("Changed: {KIT}."), format!("{KIT}:3: ")],
        kill: Kill::Ended,
        left: vec![with_kit(light("mended"))],
        ..Scenario::of("one_of_two_on_a_file_fails")
    }
}

// The agent that broke the file both write is gone: its line is not the other
// task's to mend, which is done, and the next plan mends it.
fn a_shared_file_a_dead_task_broke_is_mended() -> Scenario {
    let one = vec![
        Step::Add(KIT, light("one_lamp")),
        Step::Mark(Event::Wrote("one")),
        Step::Await(Event::Wrote("break")),
    ];
    let breaks = vec![
        Step::Await(Event::Wrote("one")),
        Step::Add(KIT, BROKEN.to_string()),
        Step::Mark(Event::Wrote("break")),
    ];
    Scenario {
        start: with_kit(light("lamp")),
        tasks: vec![
            Task::writes("one", &[KIT], one, End::Done),
            Task::writes("break", &[KIT], breaks, End::Dies),
        ],
        again: vec![mends(KIT)],
        told: vec![format!("Changed: {KIT}.")],
        kill: Kill::Ended,
        left: vec![with_kit(light("mended"))],
        ..Scenario::of("a_shared_file_a_dead_task_broke_is_mended")
    }
}

// Two tasks write one file, and each breaks it again, in a line of its own,
// whenever it is sent what is wrong there, in every plan: the retries and the
// plans run out.
fn two_on_a_file_that_keep_breaking_it() -> Scenario {
    const TEXTS: [&str; 4] = [
        broken!("one"),
        broken!("two"),
        broken!("three"),
        broken!("four"),
    ];
    let breaker = |title, other, text: &'static str| {
        let steps = vec![
            Step::Await(Event::Began(other)),
            Step::Add(KIT, text.to_string()),
        ];
        let end = End::Breaks(KIT, text, "NotARealAssetType");
        Task::writes(title, &[KIT], steps, end)
    };
    let [one, two, three, four] = TEXTS;
    Scenario {
        start: with_kit(light("lamp")),
        tasks: vec![breaker("one", "two", one), breaker("two", "one", two)],
        again: vec![
            breaker("three", "four", three),
            breaker("four", "three", four),
        ],
        shows: Some("NotARealAssetType"),
        fails: true,
        kill: Kill::Ended,
        left: TEXTS.map(|text| with_kit(text.to_string())).to_vec(),
        ..Scenario::of("two_on_a_file_that_keep_breaking_it")
    }
}

// The application in `APP`, after `lines`, with the areas `names` in it, in
// each order their tasks may have joined them.
fn with_areas(lines: &str, names: &[&str]) -> Vec<Files> {
    let mut orders: Vec<Vec<&str>> = vec![Vec::new()];
    for name in names {
        let places = orders.iter().flat_map(|order| {
            (0..=order.len()).map(|at| {
                let mut longer = order.clone();
                longer.insert(at, name);
                longer
            })
        });
        orders = places.collect();
    }
    let joins = |order: &[&str]| -> String { order.iter().map(|name| joined(name)).collect() };
    let files = |order: Vec<&str>| {
        let mut files = vec![(APP.to_string(), app(&[lines.to_string(), joins(&order)]))];
        files.extend(names.iter().flat_map(|name| area(name)));
        files
    };
    orders.into_iter().map(files).collect()
}

// One task's `Include` comes before the file it names, and the other task ends
// meanwhile: that line is not the other's to mend, which waits, and both are
// done. `last` is whether the task with it is the last of the two.
fn beside_a_half_done_area(name: &'static str, last: bool) -> Scenario {
    let mut market = Task::makes_area(APP, "market", vec![], End::Done);
    market.steps.rotate_right(1);
    market.steps.insert(1, Step::Mark(Event::Wrote("market")));
    market.steps.insert(2, Step::Await(Event::Waits("lamps")));
    let mut lamps = Task::makes_area(APP, "lamps", vec![], End::Done);
    lamps.steps.insert(0, Step::Await(Event::Wrote("market")));
    lamps.steps.push(Step::Checks("other_tasks"));
    let tasks = if last {
        vec![lamps, market]
    } else {
        vec![market, lamps]
    };
    Scenario {
        tasks,
        kill: Kill::Ended,
        left: with_areas("", &["market", "lamps"]),
        ..Scenario::of(name)
    }
}

// A task adds a picture that is none to a file both write, and the other ends
// while it runs. The cook names only the picture's path: the other waits and is
// never sent that, and the one that added it is, and takes it out.
fn beside_a_picture_that_does_not_cook() -> Scenario {
    const PICTURE: &str = "assets/bad.png";
    let texture = format!("[\"Texture\",{{\"$id\":\"tex\",\"source\":\"{PICTURE}\"}}]\n");
    let mut start = with_kit(light("lamp"));
    start.push((PICTURE.to_string(), "no picture\n".to_string()));
    let mut left = with_kit(light("lamp") + &light("other"));
    left.push(start[2].clone());
    let pic = vec![
        Step::Add(KIT, texture.clone()),
        Step::Mark(Event::Wrote("pic")),
        Step::Await(Event::Waits("other")),
        Step::Told("assets/bad.png': failed to read PNG info"),
        Step::Drop(KIT, texture),
    ];
    let other = vec![
        Step::Await(Event::Wrote("pic")),
        Step::Add(KIT, light("other")),
    ];
    Scenario {
        start,
        tasks: vec![
            Task::writes("pic", &[KIT], pic, End::Done),
            Task::writes("other", &[KIT], other, End::Done),
        ],
        kill: Kill::Ended,
        left: vec![left],
        ..Scenario::of("beside_a_picture_that_does_not_cook")
    }
}

// The task with the half-done part ends first.
fn after_a_done_area() -> Scenario {
    let mut market = Task::makes_area(APP, "market", vec![], End::Done);
    market.steps.rotate_right(1);
    let mut lamps = Task::makes_area(APP, "lamps", vec![], End::Done);
    lamps.steps.push(Step::Await(Event::Over("market")));
    Scenario {
        tasks: vec![market, lamps],
        kill: Kill::Ended,
        left: with_areas("", &["market", "lamps"]),
        ..Scenario::of("after_a_done_area")
    }
}

// A task takes out the `Include` of an area whose task is done: it is told, and
// puts it back.
fn a_done_areas_include_is_taken_out() -> Scenario {
    let market = Task::makes_area(APP, "market", vec![], End::Done);
    let mut lamps = Task::makes_area(APP, "lamps", vec![], End::Done);
    lamps.steps.extend([
        Step::Await(Event::Over("market")),
        Step::Drop(APP, joined("market")),
        Step::Told("assets/areas/market/market.jsonl"),
        Step::Add(APP, joined("market")),
    ]);
    Scenario {
        tasks: vec![market, lamps],
        kill: Kill::Ended,
        left: with_areas("", &["market", "lamps"]),
        ..Scenario::of("a_done_areas_include_is_taken_out")
    }
}

// A task takes out the `Include` of an area whose task still runs: that one is
// told as it ends, and puts it back.
fn a_running_areas_include_is_taken_out() -> Scenario {
    let mut market = Task::makes_area(APP, "market", vec![], End::Done);
    market.steps.extend([
        Step::Mark(Event::Wrote("market")),
        Step::Await(Event::Wrote("lamps")),
        Step::Told(NOT_INCLUDED),
        Step::Add(APP, joined("market")),
    ]);
    let mut lamps = Task::makes_area(APP, "lamps", vec![], End::Done);
    lamps.steps.extend([
        Step::Await(Event::Wrote("market")),
        Step::Drop(APP, joined("market")),
        Step::Mark(Event::Wrote("lamps")),
    ]);
    Scenario {
        tasks: vec![market, lamps],
        kill: Kill::Ended,
        left: with_areas("", &["market", "lamps"]),
        ..Scenario::of("a_running_areas_include_is_taken_out")
    }
}

// The user's own line of the application's file was wrong before the prompt,
// and three tasks add to the file: none is failed for the line or sent it, and
// it stays.
fn three_areas_beside_an_old_error(name: &'static str, line: &'static str) -> Scenario {
    let names = ["market", "lamps", "hall"];
    let makes = |title| Task::makes_area(APP, title, vec![Step::Checks("not_yours")], End::Done);
    Scenario {
        start: vec![(APP.to_string(), app(&[line.to_string()]))],
        tasks: names.map(makes).into(),
        shows: Some(if line == UNREAD {
            "expected ident"
        } else {
            "NotARealAssetType"
        }),
        kill: Kill::Ended,
        left: with_areas(line, &names),
        ..Scenario::of(name)
    }
}

// The project's application, and beside it another.
fn with_garden() -> Files {
    let garden = "[\"AppConfig\",{\"name\":\"garden\"}]\n";
    vec![
        (APP.to_string(), app(&[])),
        (GARDEN.to_string(), garden.to_string()),
    ]
}

// A task that makes an area, and joins it to no application.
fn leaves_out(then: Vec<Step>, end: End) -> Task {
    let mut task = Task::makes_area(APP, "market", vec![], end);
    task.steps.pop();
    task.steps.extend(then);
    task
}

// A task leaves its area out: it is told which application's file it may go in,
// and is done once it is in the one in `file`.
fn an_area_is_included_once_told(name: &'static str, file: &'static str) -> Scenario {
    let start = if file == APP {
        Scenario::of(name).start
    } else {
        with_garden()
    };
    let mut left = start.clone();
    for (path, text) in &mut left {
        if path == file {
            text.push_str(&joined("market"));
        }
    }
    left.extend(area("market"));
    let then = vec![Step::Told(file), Step::Add(file, joined("market"))];
    Scenario {
        start,
        tasks: vec![leaves_out(then, End::Done)],
        kill: Kill::Ended,
        left: vec![left],
        ..Scenario::of(name)
    }
}

// A task never includes its area: it fails, and the next plan's task does.
fn an_area_never_included() -> Scenario {
    let then = vec![Step::Add(APP, joined("market"))];
    Scenario {
        tasks: vec![leaves_out(vec![], End::Fails(NOT_INCLUDED))],
        again: vec![Task::writes("mend", &[APP], then, End::Done)],
        told: vec![NOT_INCLUDED.to_string()],
        kill: Kill::Ended,
        left: with_areas("", &["market"]),
        ..Scenario::of("an_area_never_included")
    }
}

// What a project's own instructions say, at their start and past what an agent
// is told of them.
const OWN_FIRST: &str = "OWN_RULES_BEGIN";
const OWN_LAST: &str = "OWN_RULES_END";
const NOTES: &str = "notes.txt";
const MOVED: &str = "docs/new/notes.txt";

fn open_folder() -> Vec<Scenario> {
    let mut all = vec![
        code_in_a_folder_with_no_application(),
        code_beside_an_application_is_not_checked(),
        a_change_for_one_worker_to_an_application_is_checked(),
        any_file_of_the_project(),
        what_no_agent_may_write(),
        changed_after_an_edit("deleted_after_an_edit", Step::Delete(NOTES), None),
        changed_after_an_edit("moved_after_an_edit", Step::Move(NOTES, MOVED), Some(MOVED)),
        moved_then_edited(),
        pictures_and_files_that_are_no_text(),
        links_are_neither_deleted_nor_moved(),
        named_by_the_application(
            "a_story_the_application_names_is_checked",
            STORY,
            story("**ghost:** Boo."),
            "not declared",
            story("**guide:** Hello again."),
        ),
        named_by_the_application(
            "a_shader_the_application_names_is_checked",
            SHADER,
            "float4 shade(Surface s) { return 1; }\n".to_string(),
            "unknown type name",
            shader("0.5"),
        ),
        a_picture_the_application_names_is_checked_once_deleted(),
    ];
    all.extend(deletes_cut_short());
    all.extend(moves_cut_short());
    all
}

// The project of one application, which includes `KIT`, and `NOTES`.
fn with_notes() -> Files {
    let mut files = with_kit(light("lamp"));
    files.push((NOTES.to_string(), "my notes\n".to_string()));
    files
}

// `files` with `path`'s text taken to `to`, or taken away with none.
fn without(files: &Files, path: &str, to: Option<&str>) -> Files {
    let mut left: Files = files.iter().filter(|(p, _)| p != path).cloned().collect();
    if let Some(to) = to {
        let text = files
            .iter()
            .find(|(p, _)| p == path)
            .expect("the file")
            .1
            .clone();
        left.push((to.to_string(), text));
    }
    left
}

// A picture, a file that is no text and one too large to read as text are
// deleted and moved once the agent has asked to read them, as any file is, and
// the Undo puts each back.
fn pictures_and_files_that_are_no_text() -> Scenario {
    const SKY: &str = "art/sky.png";
    const BINARY: &str = "data/blob.bin";
    const LARGE: &str = "data/large.txt";
    const KEPT: &str = "data/kept/blob.bin";
    let mut start = with_notes();
    start.push((SKY.to_string(), PICTURE.to_string()));
    start.push((PREVIEW.to_string(), PICTURE.to_string()));
    start.push((BINARY.to_string(), "a\0b\n".to_string()));
    start.push((LARGE.to_string(), "x".repeat(5 * 1024 * 1024) + "\n"));
    let steps = vec![
        Step::DeleteRefused(SKY, "you have not read it"),
        Step::Glimpse(SKY),
        Step::Removes(SKY),
        Step::Glimpse(PREVIEW),
        Step::Moves(PREVIEW, "art/old/preview.png"),
        Step::Glimpse(BINARY),
        Step::Moves(BINARY, KEPT),
        Step::Glimpse(LARGE),
        Step::Removes(LARGE),
    ];
    let left = without(&without(&start, SKY, None), LARGE, None);
    let left = without(
        &without(&left, BINARY, Some(KEPT)),
        PREVIEW,
        Some("art/old/preview.png"),
    );
    Scenario {
        fix: Some(Task::writes("files", &[SKY], steps, End::Done)),
        kill: Kill::Ended,
        left: vec![left],
        checks: false,
        start,
        ..Scenario::of("pictures_and_files_that_are_no_text")
    }
}

// A delete or a move of a link is refused, and the file it leads to stays.
fn links_are_neither_deleted_nor_moved() -> Scenario {
    let steps = vec![Step::LinkRefused("link.txt", NOTES)];
    Scenario {
        fix: Some(Task::writes("links", &[NOTES], steps, End::Done)),
        kill: Kill::Ended,
        left: vec![with_notes()],
        checks: false,
        start: with_notes(),
        ..Scenario::of("links_are_neither_deleted_nor_moved")
    }
}

const STORY: &str = "story/intro.md";
const SHADER: &str = "shaders/water.hlsl";
const PREVIEW: &str = "art/preview.png";

fn story(line: &str) -> String {
    format!(
        "---\ntitle: Intro\ncharacters:\n  guide: {{ name: Guide }}\n---\n\n# start\n\n{line}\n"
    )
}

fn shader(gray: &str) -> String {
    format!(
        "float4 shade(VertexOut v, GpuObjectData od) {{ return float4({gray}, {gray}, {gray}, 1); }}\n"
    )
}

// The kit of an application that names a story, a shader and a picture
// outside the assets folder, and those files.
fn naming() -> Files {
    let kit = format!(
        "{}{}{}{}",
        light("lamp"),
        format_args!("[\"StoryImport\",{{\"$id\":\"intro\",\"source\":\"{STORY}\"}}]\n"),
        format_args!("[\"Shader\",{{\"$id\":\"water\",\"fragment\":\"{SHADER}\"}}]\n"),
        texture(),
    );
    let mut files = with_kit(kit);
    files.push((STORY.to_string(), story("**guide:** Hello there.")));
    files.push((SHADER.to_string(), shader("1")));
    files.push((PREVIEW.to_string(), PICTURE.to_string()));
    files
}

fn texture() -> String {
    format!("[\"Texture\",{{\"$id\":\"preview\",\"source\":\"{PREVIEW}\"}}]\n")
}

// A task breaks a story or a shader the application names, outside the assets
// folder: it is checked and told what it broke, and mends it.
fn named_by_the_application(
    name: &'static str,
    path: &'static str,
    broken: String,
    said: &'static str,
    mended: String,
) -> Scenario {
    let steps = vec![
        Step::Rewrite(path.to_string(), broken),
        Step::Told(said),
        Step::Write(path.to_string(), mended.clone()),
    ];
    let mut left = without(&naming(), path, None);
    left.push((path.to_string(), mended));
    Scenario {
        start: naming(),
        fix: Some(Task::writes("named", &[path], steps, End::Done)),
        kill: Kill::Ended,
        left: vec![left],
        ..Scenario::of(name)
    }
}

// A task deletes the picture the application's texture names: the check tells
// it the cook fails, and it takes the texture out.
fn a_picture_the_application_names_is_checked_once_deleted() -> Scenario {
    let steps = vec![
        Step::Glimpse(PREVIEW),
        Step::Removes(PREVIEW),
        Step::Told("failed to open texture source"),
        Step::Drop(KIT, texture()),
    ];
    let start = naming();
    let mut left = without(&start, PREVIEW, None);
    left[1].1 = left[1].1.replace(&texture(), "");
    // The picture's folder stays, empty.
    left.push(("art/".to_string(), String::new()));
    Scenario {
        start,
        fix: Some(Task::writes("named", &[PREVIEW, KIT], steps, End::Done)),
        kill: Kill::Ended,
        left: vec![left],
        ..Scenario::of("a_picture_the_application_names_is_checked_once_deleted")
    }
}

// A code request in a folder with no application, sent to one worker, who is
// told the project's own oversized instructions and lists past what builds
// and history keep: it makes a source file and its test, no application is
// made and nothing is checked, and the Undo takes both away.
fn code_in_a_folder_with_no_application() -> Scenario {
    let own = format!(
        "{OWN_FIRST}\n{}{OWN_LAST}\n",
        "Keep functions short.\n".repeat(2_000)
    );
    let start: Files = [
        ("AGENTS.md", own.as_str()),
        ("README.md", "# lib NEEDLE\n"),
        ("src/main.rs", "fn main() {} // NEEDLE\n"),
        ("target/debug/build.rs", "// NEEDLE\n"),
        ("web/node_modules/pkg/index.rs", "// NEEDLE\n"),
        (".git/hooks/pre-commit.rs", "// NEEDLE\n"),
    ]
    .map(|(path, text)| (path.to_string(), text.to_string()))
    .to_vec();
    let mut left = start.clone();
    left.push(("src/lib.rs".to_string(), "pub fn add() {}\n".to_string()));
    left.push((
        "tests/lib_test.rs".to_string(),
        "#[test]\nfn adds() {}\n".to_string(),
    ));
    let steps = vec![
        Step::Knows(OWN_FIRST),
        Step::Lacks(OWN_LAST),
        Step::Knows("first 32768 of its"),
        Step::Finds("**/*.rs", vec!["src/main.rs"]),
        Step::Searches("NEEDLE", vec!["README.md", "src/main.rs"]),
        Step::Write(left[6].0.clone(), left[6].1.clone()),
        Step::Write(left[7].0.clone(), left[7].1.clone()),
    ];
    Scenario {
        start,
        fix: Some(Task::writes(
            "code",
            &["src/lib.rs", "tests/lib_test.rs"],
            steps,
            End::Done,
        )),
        kill: Kill::Ended,
        left: vec![left],
        checks: false,
        ..Scenario::of("code_in_a_folder_with_no_application")
    }
}

// A code change beside an application with an error of its own: no check
// runs for it, so the prompt shows nothing of that error.
fn code_beside_an_application_is_not_checked() -> Scenario {
    let start = with_kit(BROKEN.to_string());
    let mut left = start.clone();
    left.push(("src/lib.rs".to_string(), "pub fn add() {}\n".to_string()));
    Scenario {
        fix: Some(Task::writes(
            "code",
            &["src/lib.rs"],
            vec![Step::Write(left[2].0.clone(), left[2].1.clone())],
            End::Done,
        )),
        kill: Kill::Ended,
        left: vec![left],
        checks: false,
        start,
        ..Scenario::of("code_beside_an_application_is_not_checked")
    }
}

// A change one worker makes to what an application builds from is checked,
// and its worker told of what it broke.
fn a_change_for_one_worker_to_an_application_is_checked() -> Scenario {
    let steps = vec![
        Step::Rewrite(KIT.to_string(), BROKEN.to_string()),
        Step::Told("NotARealAssetType"),
        Step::Write(KIT.to_string(), light("mended")),
    ];
    Scenario {
        start: with_kit(light("lamp")),
        fix: Some(Task::writes("kit", &[KIT], steps, End::Done)),
        kill: Kill::Ended,
        left: vec![with_kit(light("mended"))],
        ..Scenario::of("a_change_for_one_worker_to_an_application_is_checked")
    }
}

// Hidden files, files outside the assets and new folders are written,
// deleted and moved, and the Undo puts every one back as it was.
fn any_file_of_the_project() -> Scenario {
    let mut start = with_notes();
    start.push((".env".to_string(), "KEY=1\n".to_string()));
    start.push(("old/name.txt".to_string(), "named\n".to_string()));
    let mut left = without(&start, ".env", None);
    left = without(&left, "old/name.txt", Some("new/place/name.txt"));
    left = without(&left, NOTES, Some(".hidden/notes.txt"));
    left.push(("old/".to_string(), String::new()));
    left.push((".env.local".to_string(), "KEY=2\n".to_string()));
    left.push(("docs/guide/intro.md".to_string(), "# Intro\n".to_string()));
    let steps = vec![
        Step::Write(".env.local".to_string(), "KEY=2\n".to_string()),
        Step::Write("docs/guide/intro.md".to_string(), "# Intro\n".to_string()),
        Step::Delete(".env"),
        Step::Move("old/name.txt", "new/place/name.txt"),
        Step::Move(NOTES, ".hidden/notes.txt"),
    ];
    Scenario {
        fix: Some(Task::writes("files", &[".env"], steps, End::Done)),
        kill: Kill::Ended,
        left: vec![left],
        checks: false,
        start,
        ..Scenario::of("any_file_of_the_project")
    }
}

// Nothing in the history is written, nothing outside the project, through a
// link or `..`, and no move replaces a file.
fn what_no_agent_may_write() -> Scenario {
    let mut start = with_notes();
    start.push((".git/config".to_string(), "[core]\n".to_string()));
    let steps = vec![
        Step::Read(".git/config"),
        Step::Refused(".git/config", "x".to_string(), ".git"),
        Step::DeleteRefused(".git/config", ".git"),
        Step::Read(NOTES),
        Step::MoveRefused(NOTES, ".git/notes.txt", ".git"),
        Step::Refused("../outside.txt", "x".to_string(), "outside the project"),
        Step::RefusedThrough("away", "..", "outside the project"),
        Step::MoveRefused(NOTES, KIT, "is there already"),
        Step::DeleteRefused("assets", "is not a file"),
    ];
    Scenario {
        fix: Some(Task::writes("refused", &[NOTES], steps, End::Done)),
        kill: Kill::Ended,
        left: vec![start.clone()],
        checks: false,
        start,
        ..Scenario::of("what_no_agent_may_write")
    }
}

// The user edits `NOTES` after the agent read it: its `change` is refused, and
// made once it reads the file again. The Undo puts back what the user wrote.
fn changed_after_an_edit(name: &'static str, change: Step, to: Option<&'static str>) -> Scenario {
    let mine = "mine\n".to_string();
    let refused = match &change {
        Step::Move(path, to) => Step::MoveRefused(path, to, "read it again"),
        _ => Step::DeleteRefused(NOTES, "read it again"),
    };
    let steps = vec![
        Step::Read(NOTES),
        Step::Mark(Event::Wrote("one")),
        Step::Await(Event::Edited),
        refused,
        change,
    ];
    fn edited() -> Files {
        let mut files = with_notes();
        files[2].1.push_str("mine\n");
        files
    }
    let left = without(&edited(), NOTES, to);
    Scenario {
        start: with_notes(),
        tasks: vec![Task::writes("one", &[NOTES], steps, End::Done)],
        edit: Some(Edit {
            once: Event::Wrote("one"),
            file: NOTES,
            line: mine,
        }),
        kill: Kill::Ended,
        left: vec![left],
        checks: false,
        undo: Undo::RestoresTo(edited),
        ..Scenario::of(name)
    }
}

// The user edits a file after an agent moved it: the Undo is refused, naming
// it, and moves nothing back.
fn moved_then_edited() -> Scenario {
    let mut left = without(&with_notes(), NOTES, Some(MOVED));
    left[2].1.push_str("mine\n");
    Scenario {
        start: with_notes(),
        tasks: vec![Task::writes(
            "one",
            &[NOTES],
            vec![Step::Move(NOTES, MOVED)],
            End::Cut,
        )],
        edit: Some(Edit {
            once: Event::Holding("one"),
            file: MOVED,
            line: "mine\n".to_string(),
        }),
        left: vec![left],
        undo: Undo::Refused(MOVED),
        ..Scenario::of("moved_then_edited")
    }
}

// The server is killed at each point of a delete.
fn deletes_cut_short() -> Vec<Scenario> {
    let at = |name, sight| Scenario {
        start: with_notes(),
        tasks: vec![Task::writes(
            "one",
            &[NOTES],
            vec![Step::Delete(NOTES)],
            End::Cut,
        )],
        kill: Kill::Seen(sight),
        left: vec![with_notes(), without(&with_notes(), NOTES, None)],
        ..Scenario::of(name)
    };
    vec![
        at("delete_kept", Sight::Kept),
        at("delete_noted", Sight::Noted),
        at("delete_made", Sight::Gone(NOTES)),
    ]
}

// The server is killed at each point of a move into folders it makes.
fn moves_cut_short() -> Vec<Scenario> {
    let at = |name, sight| {
        let mut made = with_notes();
        made.push(("docs/new/".to_string(), String::new()));
        Scenario {
            start: with_notes(),
            tasks: vec![Task::writes(
                "one",
                &[NOTES],
                vec![Step::Move(NOTES, MOVED)],
                End::Cut,
            )],
            kill: Kill::Seen(sight),
            left: vec![
                with_notes(),
                made,
                without(&with_notes(), NOTES, Some(MOVED)),
            ],
            ..Scenario::of(name)
        }
    };
    vec![
        at("move_kept", Sight::Kept),
        at("move_noted", Sight::Noted),
        at("move_made", Sight::Written(MOVED)),
    ]
}
