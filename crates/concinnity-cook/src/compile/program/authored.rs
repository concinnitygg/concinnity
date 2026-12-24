//! What an authored file's text may not hold, whatever it compiles to.

use concinnity_engine::render::shader::source::SourceFile;

use super::includes::includes;
use super::{CompileFailure, Diagnostic, ProgramError, Severity};

/// A file's characters, each with its byte offset.
pub(super) type Chars = Vec<(usize, char)>;

/// Fails naming `owner` and every place in `files` that would have the compiler
/// look at another file. The rest an authored file may not hold is for
/// [`compile_all`](super::compile_all) to find, from what the compiler reads.
pub(crate) fn check_authored<'a>(
    owner: &str,
    files: impl IntoIterator<Item = SourceFile<'a>>,
) -> Result<(), ProgramError> {
    let mut diagnostics = Vec::new();
    for file in files {
        diagnostics.extend(includes(file, &unspliced(file.text)));
    }
    if diagnostics.is_empty() {
        return Ok(());
    }
    Err(CompileFailure::refused(owner, diagnostics).into())
}

/// An error at the byte `at` of `file`.
pub(super) fn error(file: SourceFile<'_>, at: usize, message: String) -> Diagnostic {
    let (line, column) = position(file.text, at);
    Diagnostic {
        path: file.path.to_string(),
        line,
        column,
        severity: Severity::Error,
        message,
        context: String::new(),
    }
}

/// Each character of `text` with its byte offset, less every backslash that
/// joins a line to the next and the line end after it, as the compiler reads it.
pub(super) fn unspliced(text: &str) -> Chars {
    let mut kept = Vec::with_capacity(text.len());
    let mut at = 0;
    while let Some(c) = text[at..].chars().next() {
        let end = at + c.len_utf8();
        if let Some(joined) = (c == '\\').then(|| line_end(&text[end..])).flatten() {
            at = end + joined;
        } else {
            kept.push((at, c));
            at = end;
        }
    }
    kept
}

// How long the line end `text` starts with is, with any spaces before it.
fn line_end(text: &str) -> Option<usize> {
    let rest = text.trim_start_matches([' ', '\t', '\u{b}', '\u{c}']);
    let end = match rest.as_bytes() {
        [b'\r', b'\n', ..] | [b'\n', b'\r', ..] => 2,
        [b'\r' | b'\n', ..] => 1,
        _ => return None,
    };
    Some(text.len() - rest.len() + end)
}

/// Whether the compiler may pass `c` by as space. More than it does counts, as
/// a character it refuses there fails the compile anyway.
pub(super) fn is_blank(c: char) -> bool {
    !c.is_ascii_graphic()
}

// The 1-based line and column of the byte at `at` in `text`.
fn position(text: &str, at: usize) -> (u32, u32) {
    let before = text[..at].replace("\r\n", "\n").replace('\r', "\n");
    let line = before.matches('\n').count() + 1;
    let column = before.rsplit('\n').next().unwrap_or_default().len() + 1;
    let number = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    (number(line), number(column))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_failure_names_the_asset_and_each_place_in_order() {
        let file = |path| SourceFile {
            path,
            text: "\n#include \"/etc/hosts\"\n",
        };
        let failed = check_authored("Shader 'neon'", [file("v.hlsl"), file("f.hlsl")])
            .unwrap_err()
            .to_string();
        let lines: Vec<&str> = failed.lines().collect();
        assert_eq!(lines.len(), 3, "{failed}");
        assert_eq!(lines[0], "Shader 'neon':");
        assert!(lines[1].starts_with("v.hlsl:2:1: error: a shader file cannot"));
        assert!(lines[2].starts_with("f.hlsl:2:1: error: a shader file cannot"));
    }
}
