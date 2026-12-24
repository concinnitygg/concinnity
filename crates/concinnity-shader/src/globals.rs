//! What a source declares outside every function and type, as dxc reads it.
//!
//! Read off the compiler's own syntax tree (`-ast-dump`) rather than the text,
//! so macros, `#if`s and unusual declarators are already resolved, and a
//! declaration nothing uses, which leaves no trace in an artifact, is listed.

use std::path::Path;

use crate::declarations::strip_engine_attributes;
use crate::{HlslJob, Warnings, dxc, stage_of, with_scratch};

/// One variable or constant buffer declared outside every function and type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Global {
    /// Its name; a constant buffer's is empty when it has none.
    pub name: String,
    /// Its type, or an array's element type, less any `const` and with aliases
    /// resolved, such as `float` or `Texture2D<float>`; `cbuffer` or `tbuffer`
    /// for a constant buffer.
    pub ty: String,
    /// Whether it is `static`, which needs no binding.
    pub is_static: bool,
    /// The file it is in, by the name the nearest `#line` gave.
    pub path: String,
    /// The 1-based line, by the same `#line`.
    pub line: u32,
    /// The 1-based column.
    pub column: u32,
}

/// Every global `job`'s source declares, in source order, read under the flags
/// its target compiles with.
///
/// # Errors
///
/// Returns an error if dxc cannot be found, the scratch directory cannot be
/// created, the source does not parse, or dxc's tree does not read as expected.
pub fn globals(job: &HlslJob<'_>, work_dir: &Path) -> Result<Vec<Global>, String> {
    let name = job.file_name;
    let source = strip_engine_attributes(job.source).map_err(|e| format!("hlsl: {name}: {e}"))?;
    let stage = stage_of(job.source, job.entry)?;
    let args = dxc::command_args(
        stage,
        &job.target.profile(stage),
        job.entry,
        job.target.emit(),
        Warnings::Report,
    );
    with_scratch(work_dir, |dxc, scratch| {
        std::fs::write(scratch.join(name), source.as_bytes())
            .map_err(|e| format!("hlsl: write {name}: {e}"))?;
        dxc::ast_dump(dxc, scratch, name, &args)
    })
    .and_then(|tree| {
        read(&tree).map_err(|line| {
            format!("hlsl: {name}: cannot tell what it declares from dxc's syntax tree: {line:?}")
        })
    })
}

// The globals of a dumped tree, or the first line that does not read as one of
// its nodes. Each line is a node, indented two columns a level, and one whose
// parent is the file or a namespace is a global.
fn read(tree: &str) -> Result<Vec<Global>, String> {
    let mut lines = tree.lines();
    let first = lines.next().unwrap_or_default();
    if !first.starts_with("TranslationUnitDecl ") {
        return Err(first.to_string());
    }
    let mut out = Vec::new();
    let mut aliases = Aliases::default();
    let mut at = Place::default();
    // The namespaces around the node, whose indents are 2, 4 and so on.
    let mut scope: Vec<&str> = Vec::new();
    for line in lines {
        let node = line.trim_start_matches([' ', '|', '`', '-']);
        let indent = line.len() - node.len();
        let kind = node.split(' ').next().unwrap_or_default();
        let unread = || line.to_string();
        // A name printed over two lines leaves one that starts at no node.
        if indent == 0 && !line.is_empty() {
            return Err(unread());
        }
        let rest = at.follow(node, kind).ok_or_else(unread)?;
        if indent == 0 || indent > 2 * (scope.len() + 1) {
            continue;
        }
        scope.truncate(indent / 2 - 1);
        match kind {
            "NamespaceDecl" => scope.push(rest.split_whitespace().next_back().unwrap_or_default()),
            "TypedefDecl" | "TypeAliasDecl" => {
                let (name, ty, _) = named(rest).ok_or_else(unread)?;
                aliases.add(&scope, name, ty);
            }
            "VarDecl" => {
                let (name, ty, storage) = named(rest).ok_or_else(unread)?;
                // The compiler's own, such as the scopes of its `vk` namespace.
                if !rest.starts_with("implicit ") {
                    out.push(Global {
                        is_static: storage.split(' ').any(|word| word == "static"),
                        ..at.global(name, aliases.resolve(ty))
                    });
                }
            }
            "HLSLBufferDecl" => {
                let mut words = rest
                    .split_whitespace()
                    .skip_while(|word| !matches!(*word, "cbuffer" | "tbuffer"));
                let ty = words.next().ok_or_else(unread)?;
                out.push(at.global(words.next().unwrap_or_default(), ty));
            }
            _ => {}
        }
    }
    Ok(out)
}

// The name, type and storage of a declaration past its place, such as
// `used glow 'const F':'const float' static cinit`. The type is the second
// where there are two, which is the first with its own alias resolved.
fn named(rest: &str) -> Option<(&str, &str, &str)> {
    let (names, types) = rest.split_once('\'')?;
    let (types, storage) = types.rsplit_once('\'')?;
    let ty = types.rsplit_once("':'").map_or(types, |(_, ty)| ty);
    Some((names.split_whitespace().next_back()?, ty, storage))
}

// The file's names for types. dxc resolves the alias a type is, but not the one
// an array holds.
#[derive(Default)]
struct Aliases<'a>(Vec<(String, &'a str)>);

impl<'a> Aliases<'a> {
    fn add(&mut self, scope: &[&str], name: &str, ty: &'a str) {
        let path = [scope, &[name]]
            .concat()
            .iter()
            .fold(String::new(), |path, part| path + "::" + part);
        self.0.push((path, element(ty)));
    }

    // The element type of `ty`, through every alias. One may name only those
    // before it, so each is looked for ahead of the last.
    fn resolve(&self, ty: &'a str) -> &'a str {
        let mut ty = element(ty);
        let mut known = self.0.as_slice();
        while let Some(at) = known.iter().rposition(|(path, _)| {
            path.strip_suffix(ty)
                .is_some_and(|scope| scope.ends_with("::"))
        }) {
            ty = known[at].1;
            known = &known[..at];
        }
        ty
    }
}

// `ty` less any `const` and array bounds.
fn element(ty: &str) -> &str {
    let ty = ty.trim_start_matches("const ");
    if ty.ends_with(']') {
        ty.split_once(" [").map_or(ty, |(element, _)| element)
    } else {
        ty
    }
}

// Where the tree last said it was. A node states only what differs from the
// place printed before it, so every node's has to be read.
#[derive(Default)]
struct Place {
    path: String,
    line: u32,
    column: u32,
}

impl Place {
    fn global(&self, name: &str, ty: &str) -> Global {
        Global {
            name: name.to_string(),
            ty: ty.to_string(),
            is_static: false,
            path: self.path.clone(),
            line: self.line,
            column: self.column,
        }
    }

    // Move over the places of a node: `Kind 0x1 <begin, end>`, then its own
    // for a declaration. Returns what follows them, or `None` when one does not
    // read as a place.
    fn follow<'a>(&mut self, node: &'a str, kind: &str) -> Option<&'a str> {
        let declares = kind.ends_with("Decl");
        let rest = match node.split_once(" <") {
            // A `<` inside a quoted type is no place.
            Some((before, rest)) if !before.contains('\'') => rest,
            _ => return (!declares).then_some(""),
        };
        let mut rest = self.step(rest)?;
        if let Some(end) = rest.strip_prefix(", ") {
            rest = self.step(end)?;
        }
        rest = rest.strip_prefix('>')?.trim_start();
        // A `SemanticDecl` has no place of its own, only its text.
        if declares && !rest.starts_with('"') {
            rest = self.step(rest)?.trim_start();
        }
        Some(rest)
    }

    // Move to the place `text` starts with, spelled `col:3`, `line:2:3` or
    // `path:1:2:3`, and return the rest.
    fn step<'a>(&mut self, text: &'a str) -> Option<&'a str> {
        if let Some(rest) = text.strip_prefix("<invalid sloc>") {
            return Some(rest);
        }
        if let Some(rest) = text.strip_prefix("col:") {
            let (column, rest) = number(rest)?;
            self.column = column;
            return Some(rest);
        }
        // A path may hold a colon itself, so it ends at the first one with a
        // line and a column after it.
        let (path, line, column, rest) = text.match_indices(':').find_map(|(colon, _)| {
            let (line, rest) = number(&text[colon + 1..])?;
            let (column, rest) = number(rest.strip_prefix(':')?)?;
            let ends = rest.is_empty() || rest.starts_with([',', '>', ' ']);
            ends.then_some((&text[..colon], line, column, rest))
        })?;
        if path != "line" {
            self.path = path.to_string();
        }
        (self.line, self.column) = (line, column);
        Some(rest)
    }
}

// The number `text` starts with, and the rest.
fn number(text: &str) -> Option<(u32, &str)> {
    let end = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    Some((text[..end].parse().ok()?, &text[end..]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HlslTarget;
    use concinnity_core::platform::Platform;

    const ENTRY: &str = "[shader(\"pixel\")] float4 main_ps() : SV_Target { return 1.0; }\n";

    fn globals_of(text: &str, target: HlslTarget) -> Result<Vec<Global>, String> {
        let work = concinnity_testing::TempTree::new();
        let source = format!("{text}\n{ENTRY}");
        let job = HlslJob {
            source: &source,
            file_name: "t.hlsl",
            entry: "main_ps",
            target,
        };
        globals(&job, work.path())
    }

    // Whatever spells a global, and nothing a function or type holds, for
    // every target.
    #[test]
    fn every_global_is_listed_and_nothing_else_is() {
        crate::require_dxc!();
        let text = "#define DECL(t, n) t n\n\
                    DECL(float, macro_);\n\
                    float (paren);\n\
                    float f(), comma;\n\
                    uint quote() { return '{'; } Texture2D<float4> pool[4];\n\
                    cbuffer Tint : register(b9) { float field; }\n\
                    struct S { float a; static const float k = 1.0; float m(); };\n\
                    float S::m() { static float held; float local = a; return local; }\n\
                    namespace N { namespace M { float inner; } static const float s = 1.0; }\n\
                    template<typename T> T same(T x) { T kept = x; return kept; }\n\
                    #ifdef NEVER\n\
                    float unseen;\n\
                    #endif\n\
                    groupshared float shared_[4];";
        for platform in Platform::ALL {
            let found = globals_of(text, HlslTarget::cooked(platform)).unwrap();
            let names: Vec<(&str, u32)> = found.iter().map(|g| (g.name.as_str(), g.line)).collect();
            assert_eq!(
                names,
                [
                    ("macro_", 2),
                    ("paren", 3),
                    ("comma", 4),
                    ("pool", 5),
                    ("Tint", 6),
                    ("inner", 9),
                    ("s", 9),
                    ("shared_", 14),
                ],
                "{platform:?}"
            );
            let held: Vec<&str> = found
                .iter()
                .filter(|g| g.is_static)
                .map(|g| g.name.as_str())
                .collect();
            assert_eq!(held, ["s"]);
            assert_eq!(found[4].ty, "cbuffer");
            assert_eq!(found[3].ty, "Texture2D<float4>");
        }
    }

    // An alias is resolved however it is reached, and a type of the file's own
    // keeps its name.
    #[test]
    fn a_type_is_the_one_its_aliases_stand_for() {
        crate::require_dxc!();
        let text = "typedef Texture2D Tex;\n\
                    typedef Tex Pair[2];\n\
                    namespace N { using T = Buffer<float>; struct Texture2D { float a; };\n\
                    static T inside[2]; static Texture2D own; }\n\
                    struct TextureInfo { float a; };\n\
                    static Tex one; static const Tex fixed; static Tex many[4];\n\
                    static Pair pair; static Pair pairs[3]; static N::T outside[2];\n\
                    static TextureInfo info[2]; static const float ramp[2] = { 0.0, 1.0 };";
        let found = globals_of(text, HlslTarget::Spirv).unwrap();
        let types: Vec<(&str, &str)> = found
            .iter()
            .map(|g| (g.name.as_str(), g.ty.split('<').next().unwrap()))
            .collect();
        assert_eq!(
            types,
            [
                ("inside", "Buffer"),
                ("own", "N::Texture2D"),
                ("one", "Texture2D"),
                ("fixed", "Texture2D"),
                ("many", "Texture2D"),
                ("pair", "Texture2D"),
                ("pairs", "Texture2D"),
                ("outside", "Buffer"),
                ("info", "TextureInfo"),
                ("ramp", "float"),
            ]
        );
    }

    // A tree that is missing, colored or broken is never read as one that
    // declares nothing.
    #[test]
    fn a_tree_that_does_not_read_is_an_error() {
        const TOP: &str = "TranslationUnitDecl 0x1 <<invalid sloc>> <invalid sloc>\n";
        let good = format!("{TOP}|-VarDecl 0x1 <t.hlsl:1:1, col:7> col:7 glow 'const float'\n");
        assert_eq!(read(&good).unwrap().len(), 1);
        assert_eq!(read(TOP), Ok(Vec::new()));
        for tree in [
            String::new(),
            "\u{1b}[0;1;32mTranslationUnitDecl\u{1b}[0m 0x1\n".to_string(),
            format!("{TOP}|-VarDecl 0x1 <x\ny:1:1, col:7> col:7 glow 'const float'\n"),
            format!("{TOP}|-FunctionDecl 0x1 <x\n|-y:1:1, col:7> col:7 f 'float ()'\n"),
            format!("{TOP}|-VarDecl 0x1 <t.hlsl:1:1, col:7> col:7 glow\n"),
            format!("{TOP}|-VarDecl 0x1 glow 'const float'\n"),
        ] {
            assert!(read(&tree).is_err(), "{tree:?}");
        }
    }

    #[test]
    fn a_line_directive_cannot_hide_a_global() {
        crate::require_dxc!();
        let text = "#line 1 \"x\\ny\"\nfloat glow;";
        let err = globals_of(text, HlslTarget::Spirv).unwrap_err();
        assert!(err.contains("cannot tell what it declares"), "{err}");
    }

    // A path keeps whatever characters it has.
    #[test]
    fn a_global_is_placed_by_the_nearest_line_directive() {
        crate::require_dxc!();
        let text = "float a;\n#line 7 \"C:/my, files:1/it's <n>.hlsl\"\nfloat b; float c;\n\
                    #line 3 \"t.hlsl\"\n  float d;";
        let found = globals_of(text, HlslTarget::Spirv).unwrap();
        let places: Vec<(&str, u32, u32)> = found
            .iter()
            .map(|g| (g.path.as_str(), g.line, g.column))
            .collect();
        let odd = "C:/my, files:1/it's <n>.hlsl";
        assert_eq!(
            places,
            [
                ("t.hlsl", 1, 7),
                (odd, 7, 7),
                (odd, 7, 16),
                ("t.hlsl", 3, 9)
            ]
        );
    }

    #[test]
    fn a_source_that_does_not_parse_is_an_error() {
        crate::require_dxc!();
        let err = globals_of("float a", HlslTarget::Spirv).unwrap_err();
        assert!(err.contains("t.hlsl:2:"), "{err}");
    }
}
