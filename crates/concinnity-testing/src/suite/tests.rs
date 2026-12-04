use std::sync::Barrier;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::args::Invocation;
use super::*;

fn strings(args: &[&str]) -> Vec<String> {
    args.iter().map(|&a| a.to_owned()).collect()
}

fn access_runs(suite: &Suite<'_, ()>) -> Vec<Vec<Access>> {
    batches(&suite.cases)
        .iter()
        .map(|batch| batch.iter().map(|case| case.access).collect())
        .collect()
}

#[test]
fn neighboring_reads_share_a_batch_and_each_write_runs_alone() {
    let mut suite = Suite::new();
    suite
        .read("a", |()| Ok(()))
        .read("b", |()| Ok(()))
        .write("c", |()| Ok(()))
        .write("d", |()| Ok(()))
        .read("e", |()| Ok(()));

    use Access::{Read, Write};
    assert_eq!(
        access_runs(&suite),
        [vec![Read, Read], vec![Write], vec![Write], vec![Read]]
    );
}

#[test]
fn read_cases_run_at_the_same_time() {
    // Both reads wait on each other, so they finish only if they overlap.
    let met = Barrier::new(2);
    let mut suite = Suite::new();
    suite
        .read("first", |barrier: &Barrier| {
            barrier.wait();
            Ok(())
        })
        .read("second", |barrier: &Barrier| {
            barrier.wait();
            Ok(())
        });

    assert!(suite.run(&met).failed().is_empty());
}

#[test]
fn a_write_case_runs_after_the_reads_before_it_and_before_those_after() {
    let order = std::sync::Mutex::new(Vec::new());
    let mut suite = Suite::new();
    let mark = |name: &'static str| {
        move |order: &std::sync::Mutex<Vec<&str>>| {
            order.lock().expect("order").push(name);
            Ok(())
        }
    };
    suite
        .read("read", mark("read"))
        .write("write", mark("write"))
        .read("after", mark("after"));
    suite.run(&order);

    assert_eq!(*order.lock().expect("order"), ["read", "write", "after"]);
}

#[test]
fn a_failed_or_panicking_case_is_reported_and_the_rest_still_run() {
    let ran = AtomicUsize::new(0);
    let mut suite = Suite::new();
    suite
        .write("fails", |_: &AtomicUsize| Err("it broke".into()))
        .write("panics", |_: &AtomicUsize| panic!("it blew up"))
        .write("passes", |ran: &AtomicUsize| {
            ran.fetch_add(1, Ordering::Relaxed);
            Ok(())
        });
    let report = suite.run(&ran);

    assert_eq!(ran.load(Ordering::Relaxed), 1);
    assert_eq!(report.failed(), ["fails", "panics"]);
    assert_eq!(report.outcomes()[1].result, Err("it blew up".into()));
}

#[test]
fn a_check_after_the_cases_joins_the_verdict() {
    let mut report = Suite::new().read("fine", |()| Ok(())).run(&());
    report.check("logged_no_errors", Err("1x boom".into()));

    assert_eq!(report.failed(), ["logged_no_errors"]);
    assert_eq!(report.finish(), ExitCode::FAILURE);
}

#[test]
fn a_suite_that_ran_no_case_fails() {
    assert_eq!(Report::default().finish(), ExitCode::FAILURE);
}

#[test]
fn a_skipped_suite_passes() {
    assert_eq!(Report::skipped("no GPU").finish(), ExitCode::SUCCESS);
}

#[test]
fn nextest_lists_the_suite_as_one_test_and_runs_it_by_exact_name() {
    let parse = |args: &[&str]| Invocation::from_args(strings(args));

    assert_eq!(parse(&["--list", "--format", "terse"]), Invocation::List);
    assert_eq!(
        parse(&["--list", "--format", "terse", "--ignored"]),
        Invocation::ListNothing
    );
    assert_eq!(
        parse(&["--exact", SUITE_TEST, "--nocapture"]),
        Invocation::Run
    );
}

#[test]
fn cargo_test_runs_it_unless_a_filter_or_ignored_leaves_it_out() {
    let parse = |args: &[&str]| Invocation::from_args(strings(args));

    assert_eq!(parse(&[]), Invocation::Run);
    assert_eq!(parse(&["sui"]), Invocation::Run);
    assert_eq!(parse(&["--exact", "sui"]), Invocation::RunNothing);
    assert_eq!(parse(&["other"]), Invocation::RunNothing);
    assert_eq!(parse(&["--ignored"]), Invocation::RunNothing);
    assert_eq!(
        parse(&["--test-threads", "1", "--skip", "x"]),
        Invocation::Run
    );
    assert_eq!(parse(&["--skip", "suite"]), Invocation::RunNothing);
    assert_eq!(parse(&["--skip", "sui"]), Invocation::RunNothing);
    assert_eq!(
        parse(&["--exact", "--skip", "sui"]),
        Invocation::Run,
        "an exact skip names whole tests"
    );
    assert_eq!(
        parse(&["--list", "--skip", "suite"]),
        Invocation::ListNothing
    );
}

#[test]
fn an_option_may_carry_its_value_after_an_equals_sign() {
    let parse = |args: &[&str]| Invocation::from_args(strings(args));

    assert_eq!(parse(&["--skip=suite"]), Invocation::RunNothing);
    assert_eq!(
        parse(&["-Z", "unstable-options", "--shuffle-seed", "7"]),
        Invocation::Run,
        "a shuffle seed is not a filter"
    );
    assert_eq!(parse(&["--list", "--format=terse"]), Invocation::List);
    assert_eq!(
        parse(&["--test-threads=1", "suite"]),
        Invocation::Run,
        "a joined value does not take the next argument"
    );
}

#[test]
fn a_failure_prints_as_one_block_under_its_header() {
    let failed = Outcome {
        name: "reloads".into(),
        result: Err("first\nsecond".into()),
        seconds: 1.5,
    };
    assert_eq!(
        failed.text(),
        "    FAIL [  1.500s] reloads\n      first\n      second\n"
    );
}
