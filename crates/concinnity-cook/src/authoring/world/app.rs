use std::io::{self, BufRead, Read as _};

use super::line::parse_entry;
use crate::authoring::registry::RegisteredType;
use concinnity_engine::components::cook::AppConfig;

/// The application a file declares: what its own `AppConfig` line says of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredApp {
    /// The line's `name`, or the default name when the line leaves it unset.
    pub name: String,
    /// The `preview` image the line names, as written, when it names one.
    pub preview: Option<String>,
}

/// What a file says of the application it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Declared {
    /// Its first `AppConfig` line that reads declares this application.
    App(DeclaredApp),
    /// It has an `AppConfig` line, and none that reads.
    Broken,
    /// It has no `AppConfig` line, so it is no application's file.
    Nothing,
}

// The most of a line read into memory. An `AppConfig` line is far shorter, and
// a file that is no application's may be one line of any length.
const LINE_LIMIT: u64 = 1 << 20;

/// What `file` declares, on whichever of its lines: only its own count, not
/// what it includes, so a file that includes another application's file is not
/// an application itself.
///
/// Only a line that starts as an `AppConfig` does is parsed, and no more than
/// one line is held at a time, so any file at all can be asked.
///
/// # Errors
///
/// When `file` cannot be read.
pub fn declared_app<R: BufRead>(mut file: R) -> io::Result<Declared> {
    let mut line = Vec::new();
    let mut declared = Declared::Nothing;
    loop {
        line.clear();
        let read = (&mut file).take(LINE_LIMIT).read_until(b'\n', &mut line)?;
        if read == 0 {
            return Ok(declared);
        }
        let ended = line.ends_with(b"\n");
        if is_app_line(&line) {
            let parsed = std::str::from_utf8(&line).ok().and_then(app_of);
            match parsed {
                Some(app) => return Ok(Declared::App(app)),
                None => declared = Declared::Broken,
            }
        }
        if !ended {
            file.skip_until(b'\n')?;
        }
    }
}

// Whether `line` starts as an `AppConfig` line does, whether or not it reads.
fn is_app_line(line: &[u8]) -> bool {
    fn after<'a>(line: &'a [u8], start: &[u8]) -> Option<&'a [u8]> {
        line.trim_ascii_start().strip_prefix(start)
    }
    after(line, b"[")
        .and_then(|rest| after(rest, b"\""))
        .is_some_and(|rest| rest.starts_with(RegisteredType::AppConfig.as_str().as_bytes()))
}

// The application the `AppConfig` line `line` declares. Args that do not parse
// are the defaults; validating them is `check`'s job.
fn app_of(line: &str) -> Option<DeclaredApp> {
    let entry = parse_entry(line.trim()).ok()?;
    let args: AppConfig = entry
        .get("args")
        .and_then(|args| serde_json::from_value(args.clone()).ok())
        .unwrap_or_default();
    let preview = args.preview.trim();
    Some(DeclaredApp {
        preview: (!preview.is_empty()).then(|| preview.to_string()),
        name: if args.name.is_empty() {
            AppConfig::default().name
        } else {
            args.name
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Declared {
        declared_app(text.as_bytes()).unwrap()
    }

    fn app(text: &str) -> Option<DeclaredApp> {
        match read(text) {
            Declared::App(app) => Some(app),
            Declared::Broken | Declared::Nothing => None,
        }
    }

    fn declared_app_name(text: &str) -> Option<String> {
        app(text).map(|app| app.name)
    }

    fn declared_app_preview(text: &str) -> Option<String> {
        app(text)?.preview
    }

    #[test]
    fn a_file_with_an_app_config_line_is_named_by_it() {
        let text = "// Arena\n[\"Window\",{}]\n[\"AppConfig\",{\"name\":\"Arena\"}]\n";
        assert_eq!(declared_app_name(text).as_deref(), Some("Arena"));
    }

    #[test]
    fn an_unnamed_app_config_takes_the_default_name() {
        let default = AppConfig::default().name;
        assert_eq!(
            declared_app_name("[\"AppConfig\"]\n"),
            Some(default.clone())
        );
        assert_eq!(
            declared_app_name("[\"AppConfig\",{\"name\":\"\"}]\n"),
            Some(default)
        );
    }

    #[test]
    fn a_file_without_an_app_config_line_is_not_an_application() {
        assert_eq!(declared_app_name(""), None);
        assert_eq!(
            declared_app_name("[\"Include\",{\"path\":\"app.jsonl\"}]\n"),
            None
        );
    }

    // A malformed line elsewhere does not hide the application, and a file whose
    // only AppConfig line is malformed is known for one that would declare it.
    #[test]
    fn lines_that_do_not_parse_are_skipped() {
        let text = "{ not json\n[\"AppConfig\",{\"name\":\"Kept\"}]\n";
        assert_eq!(declared_app_name(text).as_deref(), Some("Kept"));
        for broken in [
            "[\"AppConfig\",{\"name\":\n",
            " [ \"AppConfig,{}]",
            "[\"AppConfig\",1]",
        ] {
            assert_eq!(read(broken), Declared::Broken, "{broken}");
        }
        let text = "[\"AppConfig\",{\n[\"AppConfig\",{\"name\":\"Kept\"}]\n";
        assert_eq!(declared_app_name(text).as_deref(), Some("Kept"));
    }

    // Another entry that spells the type's name in a string, or a line that
    // spells it and does not parse, is not the application's line.
    #[test]
    fn a_line_that_only_mentions_the_type_is_passed_over() {
        let text = "[\"Note\",{\"text\":\"see the AppConfig below\",\"name\":\"No\"}]\n\
                    // AppConfig goes here\n\
                    [\"AppConfig\",{\"name\":\"Arena\",\"preview\":\"p.png\"}]\n";
        assert_eq!(
            app(text),
            Some(DeclaredApp {
                name: "Arena".to_string(),
                preview: Some("p.png".to_string()),
            })
        );
        let mentioned = "[\"Note\",{\"text\":\"AppConfig\"}]\n{ AppConfig\n";
        assert_eq!(read(mentioned), Declared::Nothing);
    }

    // A line longer than any AppConfig is passed over without being held, and
    // the ones after it still count.
    #[test]
    fn a_long_line_hides_nothing_after_it() {
        let limit = usize::try_from(LINE_LIMIT).unwrap();
        for extra in [0, 1, 2 * limit] {
            let long = "x".repeat(limit + extra);
            let text = format!("{long}\n[\"AppConfig\",{{\"name\":\"Arena\"}}]\n");
            assert_eq!(declared_app_name(&text).as_deref(), Some("Arena"));
        }
    }

    #[test]
    fn the_preview_is_the_app_config_lines_own() {
        let text = "[\"AppConfig\",{\"name\":\"Arena\",\"preview\":\"art/preview.png\"}]\n";
        assert_eq!(
            declared_app_preview(text).as_deref(),
            Some("art/preview.png")
        );
        assert_eq!(
            declared_app_preview("[\"AppConfig\",{\"name\":\"Arena\"}]\n"),
            None
        );
        assert_eq!(
            declared_app_preview("[\"AppConfig\",{\"preview\":\" \"}]\n"),
            None
        );
        assert_eq!(
            declared_app_preview("[\"Include\",{\"path\":\"app.jsonl\"}]\n"),
            None
        );
    }
}
