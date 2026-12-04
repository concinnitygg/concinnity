//! The slice of libtest's command line a suite target answers, which is what
//! nextest and `cargo test` call a test binary with.

/// What a suite target was asked to do.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Invocation {
    /// List the suite as the target's one test.
    List,
    /// List the target's ignored tests, of which it has none.
    ListNothing,
    /// Run the suite.
    Run,
    /// Run only tests the suite is not: ignored ones, or ones a filter names.
    RunNothing,
}

// libtest options that take a value as the next argument, apart from `--skip`.
const VALUED: [&str; 6] = [
    "--format",
    "--logfile",
    "--test-threads",
    "--color",
    "--shuffle-seed",
    "-Z",
];

impl Invocation {
    pub(super) fn from_args(args: impl IntoIterator<Item = String>) -> Self {
        let mut list = false;
        let mut ignored = false;
        let mut exact = false;
        let mut filters = Vec::new();
        let mut skips = Vec::new();
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            // An option's value follows it, or `=` joins the two.
            let (name, joined) = match arg.split_once('=') {
                Some((name, value)) if name.starts_with('-') => (name, Some(value.to_owned())),
                _ => (arg.as_str(), None),
            };
            match name {
                "--list" => list = true,
                "--ignored" => ignored = true,
                "--exact" => exact = true,
                "--skip" => skips.extend(joined.or_else(|| args.next())),
                valued if VALUED.contains(&valued) => {
                    if joined.is_none() {
                        args.next();
                    }
                }
                flag if flag.starts_with('-') => {}
                _ => filters.push(arg),
            }
        }
        let matches = |pattern: &String| {
            if exact {
                pattern == super::SUITE_TEST
            } else {
                super::SUITE_TEST.contains(pattern.as_str())
            }
        };
        let named = filters.is_empty() || filters.iter().any(matches);
        let skipped = skips.iter().any(matches);
        match (list, ignored || !named || skipped) {
            (true, false) => Self::List,
            (true, true) => Self::ListNothing,
            (false, false) => Self::Run,
            (false, true) => Self::RunNothing,
        }
    }
}
