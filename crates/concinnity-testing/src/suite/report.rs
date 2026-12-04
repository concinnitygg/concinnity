//! What a suite's cases answered, case by case.

use std::any::Any;
use std::process::ExitCode;

use super::CaseResult;

/// How one case ended.
#[derive(Debug)]
pub struct Outcome {
    /// The case's name.
    pub name: String,
    /// Nothing, or why it failed.
    pub result: CaseResult,
    /// How long it ran.
    pub seconds: f64,
}

impl Outcome {
    // Printed in one write, so outcomes of cases ending together do not
    // interleave.
    pub(super) fn print(&self) {
        print!("{}", self.text());
    }

    pub(super) fn text(&self) -> String {
        let (verdict, why) = match &self.result {
            Ok(()) => ("PASS", ""),
            Err(why) => ("FAIL", why.as_str()),
        };
        let mut text = format!("    {verdict} [{:>7.3}s] {}\n", self.seconds, self.name);
        for line in why.lines() {
            text.push_str("      ");
            text.push_str(line);
            text.push('\n');
        }
        text
    }
}

/// Every case a suite ran, in the order they ran, or why it ran none.
#[derive(Debug, Default)]
pub struct Report {
    outcomes: Vec<Outcome>,
    skipped: Option<String>,
}

impl Report {
    /// A suite this host cannot run, and why.
    pub fn skipped(why: impl Into<String>) -> Self {
        Self {
            outcomes: Vec::new(),
            skipped: Some(why.into()),
        }
    }

    /// Record a check made outside any case, such as one over what the
    /// fixture logged once every case had run.
    pub fn check(&mut self, name: impl Into<String>, result: CaseResult) {
        let outcome = Outcome {
            name: name.into(),
            result,
            seconds: 0.0,
        };
        outcome.print();
        self.push(outcome);
    }

    pub(super) fn push(&mut self, outcome: Outcome) {
        self.outcomes.push(outcome);
    }

    /// Every outcome, in the order the cases ran.
    pub fn outcomes(&self) -> &[Outcome] {
        &self.outcomes
    }

    /// The names of the cases that failed.
    pub fn failed(&self) -> Vec<&str> {
        self.outcomes
            .iter()
            .filter(|o| o.result.is_err())
            .map(|o| o.name.as_str())
            .collect()
    }

    /// Print the verdict and turn it into the process's exit code. A suite that
    /// ran no case fails, unless it was skipped.
    pub fn finish(&self) -> ExitCode {
        if let Some(why) = &self.skipped {
            println!("[skip] {why}");
            return ExitCode::SUCCESS;
        }
        if self.outcomes.is_empty() {
            println!("suite: no cases ran");
            return ExitCode::FAILURE;
        }
        let failed = self.failed();
        println!(
            "suite: {} passed, {} failed",
            self.outcomes.len() - failed.len(),
            failed.len()
        );
        if failed.is_empty() {
            ExitCode::SUCCESS
        } else {
            println!("failed cases:\n    {}", failed.join("\n    "));
            ExitCode::FAILURE
        }
    }
}

/// The text a panic carried, for reporting a case that panicked.
pub(super) fn panic_message(panic: &(dyn Any + Send)) -> String {
    panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_else(|| "the case panicked".to_owned())
}
