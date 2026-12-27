//! The scenarios. A new one is a function here, listed in `all`.

use super::scenario::{
    APP, Edit, End, Event, Files, Kill, Raced, Scenario, Sight, Step, Task, Undo, app, area,
    include, joined, light,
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
    all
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
