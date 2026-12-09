//! The suite test mode: one process that sets a fixture up once and runs named
//! cases against it.
//!
//! A suite is a `harness = false` test target whose `main` hands
//! [`harness`] the work. Nextest lists the target as one test named
//! [`SUITE_TEST`], which `.config/nextest.toml` places in the `suite` group and
//! keeps out of the default lane. The fixture is built on the main thread, so a
//! suite can stand up a window where the platform insists on that thread.
//!
//! Cases run in the order they are added. A [`Access::Read`] case runs at once
//! beside the read cases next to it; a [`Access::Write`] case waits for those
//! and runs alone. Each case is reported by name as it ends, and a failed or
//! panicking case does not stop the ones after it.
//!
//! ```no_run
//! use concinnity_testing::suite::{self, Report, Suite};
//!
//! fn main() -> std::process::ExitCode {
//!     suite::harness(|| {
//!         let fixture = vec![1, 2, 3];
//!         let mut cases = Suite::new();
//!         cases.read("holds_three", |f: &Vec<i32>| {
//!             (f.len() == 3).then_some(()).ok_or_else(|| "not three".to_string())
//!         });
//!         cases.run(&fixture)
//!     })
//! }
//! ```

mod args;
mod report;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;
use std::time::Instant;

pub use report::{Outcome, Report};

use args::Invocation;

/// The one test a suite target lists, by which nextest's filters find suites.
pub const SUITE_TEST: &str = "suite";

/// The nextest test group suites run in.
pub const SUITE_TEST_GROUP: &str = "suite";

/// What a case may do to the fixture while other cases run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// It only reads, so it runs beside the read cases next to it.
    Read,
    /// It changes the fixture, so it runs alone.
    Write,
}

/// What a case answers: nothing, or why it failed.
pub type CaseResult = Result<(), String>;

type CaseFn<'f, F> = Box<dyn Fn(&F) -> CaseResult + Send + Sync + 'f>;

struct Case<'f, F> {
    name: String,
    access: Access,
    run: CaseFn<'f, F>,
}

/// The named cases one suite runs against its fixture `F`.
pub struct Suite<'f, F> {
    cases: Vec<Case<'f, F>>,
}

impl<F> Default for Suite<'_, F> {
    fn default() -> Self {
        Self { cases: Vec::new() }
    }
}

impl<'f, F: Sync> Suite<'f, F> {
    /// A suite with no cases yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a case that only reads the fixture.
    pub fn read(
        &mut self,
        name: impl Into<String>,
        run: impl Fn(&F) -> CaseResult + Send + Sync + 'f,
    ) -> &mut Self {
        self.add(name, Access::Read, run)
    }

    /// Add a case that changes the fixture, and so runs alone.
    pub fn write(
        &mut self,
        name: impl Into<String>,
        run: impl Fn(&F) -> CaseResult + Send + Sync + 'f,
    ) -> &mut Self {
        self.add(name, Access::Write, run)
    }

    /// Add a case with the given access.
    pub fn add(
        &mut self,
        name: impl Into<String>,
        access: Access,
        run: impl Fn(&F) -> CaseResult + Send + Sync + 'f,
    ) -> &mut Self {
        self.cases.push(Case {
            name: name.into(),
            access,
            run: Box::new(run),
        });
        self
    }

    /// Run every case against `fixture`, in order, and report each one.
    pub fn run(&self, fixture: &F) -> Report {
        let mut report = Report::default();
        for batch in batches(&self.cases) {
            if let [case] = batch {
                report.push(run_case(case, fixture));
                continue;
            }
            std::thread::scope(|scope| {
                let running: Vec<_> = batch
                    .iter()
                    .map(|case| scope.spawn(|| run_case(case, fixture)))
                    .collect();
                for (case, handle) in batch.iter().zip(running) {
                    report.push(handle.join().unwrap_or_else(|_| Outcome {
                        name: case.name.clone(),
                        result: Err("the case's thread panicked".into()),
                        seconds: 0.0,
                    }));
                }
            });
        }
        report
    }
}

// The cases in runs that may share the fixture: each write case alone, and
// each stretch of read cases together.
fn batches<'c, 'f, F>(cases: &'c [Case<'f, F>]) -> Vec<&'c [Case<'f, F>]> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < cases.len() {
        let end = if cases[start].access == Access::Write {
            start + 1
        } else {
            start
                + cases[start..]
                    .iter()
                    .take_while(|case| case.access == Access::Read)
                    .count()
        };
        out.push(&cases[start..end]);
        start = end;
    }
    out
}

fn run_case<F>(case: &Case<'_, F>, fixture: &F) -> Outcome {
    let started = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(|| (case.run)(fixture)))
        .unwrap_or_else(|panic| Err(report::panic_message(panic.as_ref())));
    let outcome = Outcome {
        name: case.name.clone(),
        result,
        seconds: started.elapsed().as_secs_f64(),
    };
    outcome.print();
    outcome
}

/// A suite target's `main`: answer nextest's listing, and when the suite is
/// asked for, run `suite` and exit with its verdict.
///
/// `suite` runs on the main thread. It returns the [`Report`] of its cases,
/// with any check made after them pushed on, or [`Report::skipped`] when this
/// host cannot run it.
pub fn harness(suite: impl FnOnce() -> Report) -> ExitCode {
    match Invocation::from_args(std::env::args().skip(1)) {
        Invocation::List => {
            println!("{SUITE_TEST}: test");
            ExitCode::SUCCESS
        }
        Invocation::ListNothing | Invocation::RunNothing => ExitCode::SUCCESS,
        Invocation::Run => suite().finish(),
    }
}

#[cfg(test)]
mod tests;
