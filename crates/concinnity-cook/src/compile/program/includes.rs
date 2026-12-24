//! Keeping an authored file to its own text.
//!
//! The compiler would open whatever an `#include` names, a file outside the
//! project among them, and the payload cache would not see that file change.
//! So a file that has one is refused before it is compiled.

use concinnity_engine::render::shader::source::SourceFile;

use super::Diagnostic;
use super::authored::{Chars, error, is_blank};

/// An error at each `#include` in `file`, whose text is `text`, and at each
/// `__has_include`, which asks whether another file exists.
pub(super) fn includes(file: SourceFile<'_>, text: &Chars) -> Vec<Diagnostic> {
    (0..text.len())
        .filter_map(|at| {
            let rest = &text[at..];
            let message = if rest[0].1 == '#' && leads_its_line(&text[..at]) && includes_at(rest) {
                "a shader file cannot `#include` another file; put what it needs in the file itself"
            } else if starts_with(rest, "__has_include") {
                "a shader file cannot ask for another file with `__has_include`"
            } else {
                return None;
            };
            Some(error(file, rest[0].0, message.to_string()))
        })
        .collect()
}

fn starts_with(text: &[(usize, char)], word: &str) -> bool {
    text.iter()
        .map(|&(_, c)| c)
        .take(word.len())
        .eq(word.chars())
}

// Whether a `#` after `before` may start a directive: nothing but blanks lies
// between it and the start of its line, or the last comment closed on it. A
// block comment is not followed from its start, so a directive on a line of
// its own inside one counts too.
fn leads_its_line(before: &[(usize, char)]) -> bool {
    let mut after = None;
    for &(_, c) in before.iter().rev() {
        match (c, after) {
            ('\n' | '\r', None) | ('*', Some('/')) => return true,
            // The `/` of a `*/`, unless the next character says otherwise.
            ('/', None) => after = Some('/'),
            _ if after.is_none() && is_blank(c) => {}
            _ => return false,
        }
    }
    after.is_none()
}

// Whether the directive `text` starts with is an `#include`, past any blanks
// and comments after its `#`.
fn includes_at(text: &[(usize, char)]) -> bool {
    let mut rest = &text[1..];
    loop {
        rest = match rest {
            [(_, '/'), (_, '*'), comment @ ..] => {
                let Some(close) = comment
                    .windows(2)
                    .position(|pair| (pair[0].1, pair[1].1) == ('*', '/'))
                else {
                    // It could close in the other file, with the word after it.
                    return true;
                };
                &comment[close + 2..]
            }
            [(_, c), more @ ..] if is_blank(*c) && !matches!(c, '\n' | '\r') => more,
            _ => break,
        };
    }
    starts_with(rest, "include")
}

#[cfg(test)]
mod tests {
    use super::super::authored::unspliced;
    use super::*;

    fn found(text: &str) -> Vec<(u32, u32)> {
        let file = SourceFile {
            path: "neon.hlsl",
            text,
        };
        includes(file, &unspliced(text))
            .iter()
            .map(|d| (d.line, d.column))
            .collect()
    }

    // Every spelling here is one dxc follows.
    #[test]
    fn an_include_is_found_however_it_is_spelled() {
        for (text, at) in [
            ("#include \"a\"", (1, 1)),
            ("float a;\n  #  include <a>\n", (2, 3)),
            ("# /* x\n y */ include \"a\"", (1, 1)),
            ("/* x */ #include \"a\"", (1, 9)),
            ("/* x\n// */ #include \"a\"", (2, 7)),
            ("#incl\\\nude \"a\"", (1, 1)),
            ("#incl\\\rude \"a\"", (1, 1)),
            ("#\\ \t\r\ninclude \"a\"", (1, 1)),
            ("\\\n#include \"a\"", (2, 1)),
            ("float a;\r#include \"a\"", (2, 1)),
            ("float a;\r\n\u{c}#\u{b}include \"a\"", (2, 2)),
            ("#define F \"a\"\n#include F", (2, 1)),
            ("# /* never closed", (1, 1)),
            ("float a; // \"/*\"\n#include \"a\"", (2, 1)),
            ("#if __has_include(\"a\")\n#endif", (1, 5)),
            ("#define HAS __has_\\\ninclude\n", (1, 13)),
        ] {
            assert_eq!(found(text), [at], "{text:?}");
        }
    }

    #[test]
    fn what_includes_nothing_is_left_alone() {
        for text in [
            "",
            "#",
            "#define INCLUDE 1\n#if INCLUDE\n#endif\n",
            "// #include \"a\"\n",
            "float a; // see #include\n",
            "// a \\\n#include \"a\"\n",
            "float a = b / #include",
            "float include;\n",
            "/ #include",
        ] {
            assert_eq!(found(text), [], "{text:?}");
        }
    }
}
