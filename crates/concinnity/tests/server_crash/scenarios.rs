//! The scenarios. A new one is a function here, listed in `all`.

use serde_json::json;

use super::scenario::{
    APP, Edit, End, Event, Files, Kill, Scenario, Sight, Step, Task, Undo, app, area, include,
    index, joined, light,
};

const KIT: &str = "assets/kit.jsonl";
/// A line no project may have.
pub(crate) const BROKEN: &str = "[\"NotARealAssetType\",{}]\n";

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
            Task::makes_area("one", vec![], End::Cut),
            Task::makes_area("two", vec![], End::Cut),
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
            vec![
                Step::Claim(json!({ "areas": ["first"] })),
                Step::Append(first, extra.clone()),
            ],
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
        tasks: vec![Task::makes_area("first", vec![], End::Done), gate, last],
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

// The project had an error before the prompt. A task that writes the file and
// leaves it there is told of it.
fn an_old_problem_is_mended() -> Scenario {
    let steps = vec![
        Step::Rewrite(KIT.to_string(), format!("{BROKEN}{}", light("lamp"))),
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
    let paths: Vec<String> = files("lamp").into_iter().skip(1).map(|f| f.0).collect();
    let mut steps = vec![Step::Claim(json!({ "files": paths }))];
    let texts = files("lantern").into_iter().skip(1);
    steps.extend(texts.map(|(path, text)| Step::Rewrite(path, text)));
    Scenario {
        start: files("lamp"),
        tasks: vec![Task::writes("one", &[FIRST], steps, End::Cut)],
        left: vec![files("lantern")],
        undo: Undo::Overtaken(FIRST, LAST),
        ..Scenario::of("edited_during_the_undo")
    }
}

// Two tasks run at once, and one fails: the other is done all the same.
fn one_of_two_fails() -> Scenario {
    let one = Task::makes_area("one", vec![Step::Await(Event::Began("break"))], End::Done);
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

// The project in each state of making the area `one` of the application in
// `file`, whose text is `text`.
fn making_an_area(before: &Files, file: &str, text: &str) -> Vec<Files> {
    let mut made = before.clone();
    made.push((index("one"), String::new()));
    let mut joins = made.clone();
    for (path, held) in &mut joins {
        if path == file {
            *held = format!("{text}{}", joined("one"));
        }
    }
    vec![before.clone(), made, joins]
}

// A task whose agent does nothing in the area made for it.
fn idles() -> Task {
    Task {
        new_areas: vec!["one"],
        ..Task::writes("one", &[], vec![], End::Cut)
    }
}

fn areas_cut_short() -> Vec<Scenario> {
    let at = |name, sight| {
        let of = Scenario::of(name);
        Scenario {
            tasks: vec![idles()],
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
            tasks: vec![idles()],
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
