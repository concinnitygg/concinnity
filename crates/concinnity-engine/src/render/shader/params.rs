//! The numbers a world Shader takes from each material by name: which names it
//! may list, and the HLSL that gives them to its files as `params.name`.

use alloc::format;
use alloc::string::String;
use core::fmt::Write as _;

use crate::gfx::render_types::MATERIAL_PARAM_COUNT;

/// The words HLSL keeps for itself that a name could otherwise be.
const RESERVED: &[&str] = &[
    "asm",
    "auto",
    "bool",
    "break",
    "case",
    "catch",
    "cbuffer",
    "centroid",
    "char",
    "class",
    "column_major",
    "const",
    "const_cast",
    "continue",
    "default",
    "delete",
    "discard",
    "do",
    "double",
    "dynamic_cast",
    "else",
    "enum",
    "explicit",
    "export",
    "extern",
    "false",
    "float",
    "for",
    "friend",
    "goto",
    "groupshared",
    "if",
    "in",
    "inline",
    "inout",
    "int",
    "interface",
    "line",
    "lineadj",
    "linear",
    "long",
    "mutable",
    "namespace",
    "new",
    "nointerpolation",
    "noperspective",
    "operator",
    "out",
    "packoffset",
    "point",
    "private",
    "protected",
    "public",
    "register",
    "reinterpret_cast",
    "return",
    "row_major",
    "shared",
    "short",
    "signed",
    "sizeof",
    "snorm",
    "static",
    "static_cast",
    "struct",
    "switch",
    "tbuffer",
    "technique",
    "template",
    "this",
    "throw",
    "triangle",
    "triangleadj",
    "true",
    "try",
    "typedef",
    "typeid",
    "typename",
    "uint",
    "uniform",
    "union",
    "unorm",
    "unsigned",
    "using",
    "virtual",
    "void",
    "volatile",
    "wchar_t",
    "while",
];

/// Why a Shader cannot list `name` among its parameters, or `None` when it can.
///
/// A name starts in lowercase because the engine's own macros are uppercase,
/// and would replace one that matched.
pub fn refusal(name: &str) -> Option<&'static str> {
    let spelled = name.starts_with(|c: char| c.is_ascii_lowercase())
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !spelled {
        Some("a name starts with a lowercase letter and holds only letters, digits and `_`")
    } else if RESERVED.contains(&name) {
        Some("HLSL keeps that word for itself")
    } else {
        None
    }
}

/// The HLSL declaring `names` as the fields of `params`, each read from its
/// slot in a material's row, or `None` when there are none. On one line, so
/// the template it is spliced into keeps its numbering.
pub(super) fn declaration(names: &[String]) -> Option<String> {
    if names.is_empty() {
        return None;
    }
    let mut fields = String::new();
    let mut loads = String::new();
    for (slot, name) in names.iter().take(MATERIAL_PARAM_COUNT).enumerate() {
        let (vector, lane) = (slot / 4, slot % 4);
        #[expect(
            clippy::let_underscore_must_use,
            reason = "writing to a String cannot fail"
        )]
        let _ = (
            write!(fields, "float {name}; "),
            write!(
                loads,
                "params.{name} = MATERIAL_PARAMS[row].values[{vector}][{lane}]; "
            ),
        );
    }
    Some(format!(
        "struct ShaderParams {{ {fields}}}; static ShaderParams params; \
         void load_shader_params(uint row) {{ {loads}}}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_is_a_lowercase_identifier_hlsl_does_not_keep() {
        for name in ["glow", "a", "wave_height2", "pulseRate", "sample"] {
            assert_eq!(refusal(name), None, "{name}");
        }
        for name in [
            "",
            "Glow",
            "VIEW",
            "_glow",
            "2glow",
            "wave height",
            "a.b",
            "a;",
            "\u{e9}t",
        ] {
            assert!(
                refusal(name).is_some_and(|r| r.contains("lowercase")),
                "{name}"
            );
        }
        for name in ["float", "point", "line"] {
            assert!(refusal(name).is_some_and(|r| r.contains("HLSL")), "{name}");
        }
    }

    #[test]
    fn each_name_reads_its_own_slot() {
        let names = ["a", "b", "c", "d", "e"].map(String::from);
        assert_eq!(
            declaration(&names).as_deref(),
            Some(
                "struct ShaderParams { float a; float b; float c; float d; float e; }; static \
                 ShaderParams params; void load_shader_params(uint row) { params.a = \
                 MATERIAL_PARAMS[row].values[0][0]; params.b = MATERIAL_PARAMS[row].values[0][1]; \
                 params.c = MATERIAL_PARAMS[row].values[0][2]; params.d = \
                 MATERIAL_PARAMS[row].values[0][3]; params.e = MATERIAL_PARAMS[row].values[1][0]; }"
            )
        );
        assert_eq!(declaration(&[]), None);
    }
}
