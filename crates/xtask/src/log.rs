// Reading what a run logged for signs that something went wrong.

/// What a run's log says.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Findings {
    /// Each different problem, with how often it was logged.
    pub(crate) problems: Vec<(String, usize)>,
    /// Whether the graphics API's validation layer was checking the run.
    pub(crate) validated: bool,
}

// What the log prints once a validation layer is on.
const VALIDATING: [&str; 3] = [
    "Metal API Validation Enabled",
    "vulkan validation layer: enabled",
    "d3d12 debug layer: enabled",
];

// What a problem written past the log reads as: a panic, or Metal's
// validation, which prints to stderr itself.
const UNLOGGED: [&str; 4] = [
    "panicked at",
    "failed assertion",
    "Assertion failed",
    "Metal API Validation",
];

impl Findings {
    pub(crate) fn of(log: &str) -> Self {
        let mut found = Self::default();
        for line in log.lines() {
            if VALIDATING.iter().any(|on| line.contains(on)) {
                found.validated = true;
            } else if let Some(problem) = problem(line) {
                let problem = masked(problem);
                match found.problems.iter_mut().find(|(seen, _)| *seen == problem) {
                    Some((_, count)) => *count += 1,
                    None => found.problems.push((problem, 1)),
                }
            }
        }
        found
    }
}

// What `line` says went wrong, without its time, if it says so.
fn problem(line: &str) -> Option<&str> {
    let Some((level, said)) = logged(line) else {
        return UNLOGGED
            .iter()
            .any(|sign| line.contains(sign))
            .then_some(line);
    };
    // The validation layers' warnings are findings too.
    let validation = said.starts_with("d3d12: ") || said.contains(": [Vulkan] ");
    match level {
        "ERROR" => Some(said),
        "WARN" if validation => Some(said),
        _ => None,
    }
}

// A line of the log as its level and what follows, `<target>: <message>`.
// `None` for one the log did not write.
fn logged(line: &str) -> Option<(&str, &str)> {
    let (time, rest) = line.split_once(' ')?;
    let (level, said) = rest.trim_start().split_once(' ')?;
    let leveled = ["ERROR", "WARN", "INFO", "DEBUG", "TRACE"].contains(&level);
    (time.ends_with('Z') && leveled).then_some((level, said))
}

// `text` with each hexadecimal address the same, so that one problem met at
// many addresses counts as one.
fn masked(text: &str) -> String {
    let mut parts = text.split("0x");
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        out.push_str("0x_");
        out.push_str(part.trim_start_matches(|c: char| c.is_ascii_hexdigit()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_panics_and_validation_messages_are_problems_and_counted() {
        let found = Findings::of(
            "2026-12-22T21:34:50.9Z  INFO engine::ecs: vulkan validation layer: enabled\n\
             2026-12-22T21:34:51.0Z ERROR engine::device: lost\n\
             2026-12-22T21:34:51.1Z  WARN engine::window: resized twice, no ERROR\n\
             2026-12-22T21:34:51.2Z  WARN device::vulkan: [Vulkan] buffer 0x1f2 unbound\n\
             2026-12-22T21:34:51.3Z  WARN device::vulkan: [Vulkan] buffer 0x9 unbound\n\
             2026-12-22T21:34:51.4Z  WARN d3d12: state mismatch\n\
             thread 'main' panicked at src/a.rs:1:2:\n\
             frame report: 37 measured frame(s)\n",
        );
        let problems: Vec<(&str, usize)> = found
            .problems
            .iter()
            .map(|(text, count)| (text.as_str(), *count))
            .collect();
        assert_eq!(
            problems,
            [
                ("engine::device: lost", 1),
                ("device::vulkan: [Vulkan] buffer 0x_ unbound", 2),
                ("d3d12: state mismatch", 1),
                ("thread 'main' panicked at src/a.rs:1:2:", 1),
            ]
        );
        assert!(found.validated);
    }

    #[test]
    fn metals_banner_says_it_validates_and_its_findings_are_problems() {
        let banner = "2026-12-22 16:34:50.988 cn[6:6] Metal API Validation Enabled\n";
        let clean = Findings::of(banner);
        assert!(clean.validated && clean.problems.is_empty());
        let failed = "-[MTLDebugDevice newBufferWithLength:]:1: failed assertion `x'\n";
        let found = Findings::of(&format!("{banner}{failed}"));
        assert_eq!(found.problems, [(failed.trim_end().to_string(), 1)]);
        assert!(!Findings::of("").validated);
    }
}
