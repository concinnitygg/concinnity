//! The scenarios. A new one is a function here, listed in `all`.

use serde_json::json;

use super::scenario::{
    APP, Edit, End, Event, Scenario, Step, Task, Undo, app, area, index, joined, light, start,
};

pub(crate) fn all() -> Vec<Scenario> {
    vec![
        one_task(),
        two_tasks(),
        edited_between_tasks(),
        app_file_laid_out_again(),
        app_file_written_after_another_task(),
    ]
}

fn one_task() -> Scenario {
    Scenario {
        name: "one_task",
        tasks: vec![Task::makes_area("one", vec![], End::PutBack)],
        edit: None,
        recovered: start(),
        undo: Undo::Nothing,
    }
}

fn two_tasks() -> Scenario {
    Scenario {
        name: "two_tasks",
        tasks: vec![
            Task::makes_area("one", vec![], End::PutBack),
            Task::makes_area("two", vec![], End::PutBack),
        ],
        edit: None,
        recovered: start(),
        undo: Undo::Nothing,
    }
}

// The user edits a file of a finished task's, and then an interrupted task
// writes it too. The edit outlives the recovery, and the Undo, which would take
// it away, is refused.
fn edited_between_tasks() -> Scenario {
    let mine = light("first.mine");
    let gate = Task {
        title: "gate",
        new_areas: vec![],
        files: vec!["assets/gate.jsonl"],
        after: vec![],
        // Holds the last task back until the edit is made.
        steps: vec![
            Step::Write("assets/gate.jsonl".to_string(), light("gate_lamp")),
            Step::Await(Event::Edited),
        ],
        end: End::Done,
    };
    let last = Task {
        title: "last",
        new_areas: vec![],
        files: vec!["assets/last.jsonl"],
        after: vec![1, 2],
        steps: vec![
            Step::Claim(json!({ "areas": ["first"] })),
            Step::Append("assets/areas/first/first.jsonl", light("first.extra")),
        ],
        end: End::PutBack,
    };
    let mut recovered = vec![
        (APP.to_string(), app(&[joined("first")])),
        ("assets/gate.jsonl".to_string(), light("gate_lamp")),
    ];
    recovered.extend(area("first"));
    for (path, text) in &mut recovered {
        if *path == index("first") {
            text.push_str(&mine);
        }
    }
    Scenario {
        name: "edited_between_tasks",
        tasks: vec![Task::makes_area("first", vec![], End::Done), gate, last],
        edit: Some(Edit {
            once: Event::Over("first"),
            file: "assets/areas/first/first.jsonl",
            line: mine,
        }),
        recovered,
        undo: Undo::Refused("assets/areas/first/first.jsonl"),
    }
}

// A finished task set the application's file out with other spacing while the
// interrupted one's area was joined to it. The line that joins it must go with
// the area all the same, or the application no longer loads.
fn app_file_laid_out_again() -> Scenario {
    let spaced = |text: &str| text.replace("\",{", "\", {").replace("\":", "\": ");
    let both = app(&[joined("one"), joined("two")]);
    let relays = vec![
        Step::Await(Event::Began("two")),
        Step::Claim(json!({ "files": [APP] })),
        Step::Write(APP.to_string(), spaced(&both)),
    ];
    let mut recovered = vec![(APP.to_string(), spaced(&app(&[joined("one")])))];
    recovered.extend(area("one"));
    Scenario {
        name: "app_file_laid_out_again",
        tasks: vec![
            Task::makes_area("one", relays, End::Done),
            Task::makes_area("two", vec![Step::Await(Event::Over("one"))], End::PutBack),
        ],
        edit: None,
        recovered,
        undo: Undo::Restores,
    }
}

// The interrupted task began before a finished one joined its area to the
// application's file, then wrote that file itself. Putting it back as the task
// found it would drop the finished task's area, so all of the task stays.
fn app_file_written_after_another_task() -> Scenario {
    let writes = vec![
        Step::Await(Event::Over("one")),
        Step::Claim(json!({ "files": [APP] })),
        Step::Append(APP, light("sky")),
    ];
    let mut recovered = vec![(
        APP.to_string(),
        app(&[joined("one"), joined("two"), light("sky")]),
    )];
    recovered.extend(area("one"));
    recovered.extend(area("two"));
    Scenario {
        name: "app_file_written_after_another_task",
        tasks: vec![
            Task::makes_area("one", vec![Step::Await(Event::Began("two"))], End::Done),
            Task::makes_area(
                "two",
                writes,
                End::Stays("another task changed these while it ran: app.jsonl"),
            ),
        ],
        edit: None,
        recovered,
        undo: Undo::Refused(APP),
    }
}
