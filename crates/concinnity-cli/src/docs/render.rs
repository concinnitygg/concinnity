// Renders an asset type's doc body: field type phrases, parameter bullets, enum
// value lists, and link rewriting.

use concinnity_engine::ecs::asset_fields::{ApplyClass, ParamMeta};
use std::collections::HashMap;

// A JSON-shaped description of a field's type. `Enum` carries the accepted
// string values; `Named`/`NamedEnum` carry a documented type's name, which is
// also its relative `Name.md` link target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum FieldType {
    Bool,
    Float,
    Integer,
    Str,
    // A string restricted to a closed set of values (a Rust enum that
    // serializes to a string) with no per-value documentation. Holds the
    // serialized variant strings in order, rendered inline.
    Enum(Vec<String>),
    // A free-form JSON object: `serde_json::Value`, a map, or an unrecognized
    // type with no documented shape.
    Object,
    // A documented value-type struct that has its own page, by name (also its
    // route). Rendered as a JSON object.
    Named(String),
    // A documented string enum that has its own page (its values carry their
    // own docs there), by name. Rendered as a string that links to its page,
    // not as an object.
    NamedEnum(String),
    // A documented tagged union with its own page: each value is a bare name,
    // or an object with the name as its only key.
    Tagged(String),
    // `Some(n)` for a fixed-size `[T; n]` array, `None` for a variable `Vec<T>`.
    Array { elem: Box<Self>, len: Option<usize> },
}

// A single documented field of an asset or value type.
pub(super) struct FieldEntry {
    pub key: String,
    pub ty: FieldType,
    // True for `Option<T>` fields.
    pub optional: bool,
    // Rendered default value (e.g. `2048`, `true`, `[0.0, 0.0]`, `"metal"`),
    // or `None` when the key is required or its default does not serialize.
    pub default: Option<String>,
    pub doc: String,
    // The field's range and apply class, for a field declaring either.
    pub param: ParamMeta,
}

// One value of a documented enum: its serialized string and its own doc line.
pub(super) struct EnumValue {
    pub value: String,
    pub doc: String,
    // The fields of the object under the name, for a variant that holds one.
    pub fields: Vec<FieldEntry>,
}

// In-page-safe slug for a type name (lowercase, alphanumerics and hyphens).
// Used to resolve hand-written `](#slug)` cross-references back to a type name.
pub(super) fn slug(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .collect::<String>()
        .to_lowercase()
}

// The link target for a documented type: a sibling `.md` file. Keeping the
// links relative and self-contained means the generated docs cross-link
// correctly when browsed as plain markdown (e.g. on GitHub); a docs viewer is
// free to rewrite the `.md` suffix to its own routes at render time.
fn doc_link(name: &str) -> String {
    format!("{name}.md")
}

// `a` / `a` or `b` / `a`, `b`, or `c` (each value in code ticks).
fn one_of(values: &[String]) -> String {
    let ticked: Vec<String> = values.iter().map(|v| format!("`{v}`")).collect();
    match ticked.as_slice() {
        [] => String::new(),
        [a] => a.clone(),
        [a, b] => format!("{a} or {b}"),
        [rest @ .., last] => format!("{}, or {}", rest.join(", "), last),
    }
}

// The pluralized noun phrase for an array element, e.g. `floats`, `strings`,
// `[WaterWave](WaterWave.md) objects`.
fn elem_plural(t: &FieldType) -> String {
    match t {
        FieldType::Bool => "booleans".to_string(),
        FieldType::Float => "floats".to_string(),
        FieldType::Integer => "integers".to_string(),
        FieldType::Str => "strings".to_string(),
        FieldType::Enum(values) => format!("strings (each one of {})", one_of(values)),
        FieldType::Object => "objects".to_string(),
        FieldType::Named(name) => format!("[{name}]({}) objects", doc_link(name)),
        FieldType::NamedEnum(name) => format!("strings (see [{name}]({}))", doc_link(name)),
        FieldType::Tagged(name) => format!(
            "strings or single-key objects (see [{name}]({}))",
            doc_link(name)
        ),
        FieldType::Array { elem, len } => match len {
            Some(n) => format!("arrays of {n} {}", elem_plural(elem)),
            None => format!("arrays of {}", elem_plural(elem)),
        },
    }
}

// The capitalized, sentence-leading phrase for a field type, e.g. `A string`,
// `An array of 4 floats`, `A [PropCollider](PropCollider.md) object`.
pub(super) fn type_phrase(t: &FieldType) -> String {
    match t {
        FieldType::Bool => "A boolean".to_string(),
        FieldType::Float => "A float".to_string(),
        FieldType::Integer => "An integer".to_string(),
        FieldType::Str => "A string".to_string(),
        FieldType::Enum(values) => format!("A string (one of {})", one_of(values)),
        FieldType::Object => "An object".to_string(),
        FieldType::Named(name) => format!("A [{name}]({}) object", doc_link(name)),
        FieldType::NamedEnum(name) => format!("A string (see [{name}]({}))", doc_link(name)),
        FieldType::Tagged(name) => format!(
            "A string or single-key object (see [{name}]({}))",
            doc_link(name)
        ),
        FieldType::Array { elem, len } => match len {
            Some(n) => format!("An array of {n} {}", elem_plural(elem)),
            None => format!("An array of {}", elem_plural(elem)),
        },
    }
}

// True when the prose already states a concrete default, so appending one would
// be redundant. Kept narrow ("default") to avoid suppressing real defaults whose
// docs merely contain a stray "when no …" / "leave …".
fn doc_states_default(doc_lower: &str) -> bool {
    doc_lower.contains("default")
}

// True when the prose already conveys that the field is optional / omittable, so
// a trailing "Optional." would be redundant.
fn doc_states_optional(doc_lower: &str) -> bool {
    [
        "default",
        "if omitted",
        "when absent",
        "when no",
        "when unset",
        "optional",
        "unset",
        "or null",
        "leave",
        "omit",
    ]
    .iter()
    .any(|needle| doc_lower.contains(needle))
}

// Render one field as a markdown bullet: type phrase, the field's own doc, and
// a default/optional clause unless the doc already states it.
pub(super) fn render_field_bullet(f: &FieldEntry) -> String {
    let mut s = format!("- `{}`: {}.", f.key, type_phrase(&f.ty));
    let doc = f.doc.trim();
    if !doc.is_empty() {
        s.push(' ');
        s.push_str(doc);
        if !doc.ends_with(['.', '!', '?', ':']) {
            s.push('.');
        }
    }
    let lower = doc.to_lowercase();
    match &f.default {
        Some(def) if def != "null" && !doc_states_default(&lower) => {
            s.push_str(" Defaults to `");
            s.push_str(def);
            s.push_str("`.");
        }
        _ if f.optional && !doc_states_optional(&lower) => {
            s.push_str(" Optional.");
        }
        _ => {}
    }
    s.push_str(&param_sentences(&f.param));
    s
}

// The sentences a parameter's range and apply class add to its bullet, each
// with a leading space; empty for a field declaring neither.
fn param_sentences(param: &ParamMeta) -> String {
    let range = match (param.range.min, param.range.max) {
        (Some(min), Some(max)) => format!(" Clamped to `[{min}, {max}]`."),
        (Some(min), None) => format!(" At least `{min}`."),
        (None, Some(max)) => format!(" At most `{max}`."),
        (None, None) => String::new(),
    };
    let apply = match param.apply {
        Some(ApplyClass::Live) => " Applies live.",
        Some(ApplyClass::Rebuild) => " Applies live, rebuilding the passes it gates.",
        Some(ApplyClass::Variant) => " Applies by switching shader variants.",
        Some(ApplyClass::Restart) => " Applies at the next launch.",
        None => "",
    };
    format!("{range}{apply}")
}

// Render the `## Parameters` section for a set of fields, or an empty string
// when the type has no documented fields.
pub(super) fn render_parameters(fields: &[FieldEntry]) -> String {
    if fields.is_empty() {
        return String::new();
    }
    let mut s = String::from("## Parameters\n\n");
    for f in fields {
        s.push_str(&render_field_bullet(f));
        s.push('\n');
    }
    s
}

// Render the `## Values` section for a documented enum, one bullet per
// serialized value with its own doc line. Empty when the enum has no values.
pub(super) fn render_values(values: &[EnumValue]) -> String {
    if values.is_empty() {
        return String::new();
    }
    let mut s = String::from("## Values\n\n");
    for v in values {
        s.push_str("- `");
        s.push_str(&v.value);
        s.push('`');
        let doc = v.doc.trim();
        if !doc.is_empty() {
            s.push_str(": ");
            s.push_str(doc);
            if !doc.ends_with(['.', '!', '?', ':']) {
                s.push('.');
            }
        }
        s.push('\n');
        for f in &v.fields {
            s.push_str("  ");
            s.push_str(&render_field_bullet(f));
            s.push('\n');
        }
    }
    s
}

// Rewrite `[Text](#slug)` and bare `[Type]` links to documented types into the
// relative `](Name.md)` form. Anything unresolved is left alone.
pub(super) fn rewrite_doc_links(doc: &str, name_for_slug: &HashMap<String, String>) -> String {
    let names: std::collections::HashSet<&str> =
        name_for_slug.values().map(String::as_str).collect();
    rewrite_shortcut_links(&rewrite_anchor_links(doc, name_for_slug), &names)
}

// `[Text](#slug)` -> `[Text](Name.md)` for a known slug.
fn rewrite_anchor_links(doc: &str, name_for_slug: &HashMap<String, String>) -> String {
    const NEEDLE: &str = "](#";
    let mut out = String::with_capacity(doc.len());
    let mut rest = doc;
    while let Some(pos) = rest.find(NEEDLE) {
        let after = &rest[pos + NEEDLE.len()..];
        if let Some(end) = after.find(')') {
            let anchor = &after[..end];
            if let Some(name) = name_for_slug.get(anchor) {
                out.push_str(&rest[..pos]);
                out.push_str("](");
                out.push_str(&doc_link(name));
                out.push(')');
                rest = &after[end + 1..];
                continue;
            }
        }
        // No closing paren or unknown anchor: emit through the needle and move on.
        out.push_str(&rest[..pos + NEEDLE.len()]);
        rest = &rest[pos + NEEDLE.len()..];
    }
    out.push_str(rest);
    out
}

// `[Type]` -> `[Type](Type.md)` when `Type` is a documented name and the
// brackets are a bare shortcut link: not already a link (`[Type](...)`), not a
// reference label (`[text][Type]` or `[Type]: …`).
fn rewrite_shortcut_links(doc: &str, names: &std::collections::HashSet<&str>) -> String {
    let mut out = String::with_capacity(doc.len());
    let mut rest = doc;
    let mut prev = '\0';
    while let Some(pos) = rest.find('[') {
        out.push_str(&rest[..pos]);
        if let Some(last) = rest[..pos].chars().next_back() {
            prev = last;
        }
        let after_open = &rest[pos + 1..];
        let handled = match after_open.find(']') {
            Some(end) => {
                let inner = &after_open[..end];
                let next = after_open[end + 1..].chars().next().unwrap_or(' ');
                if names.contains(inner) && prev != ']' && next != '(' && next != '[' && next != ':'
                {
                    out.push('[');
                    out.push_str(inner);
                    out.push_str("](");
                    out.push_str(&doc_link(inner));
                    out.push(')');
                    prev = ')';
                    rest = &after_open[end + 1..];
                    true
                } else {
                    false
                }
            }
            None => false,
        };
        if !handled {
            out.push('[');
            prev = '[';
            rest = after_open;
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(
        key: &str,
        ty: FieldType,
        optional: bool,
        default: Option<&str>,
        doc: &str,
    ) -> FieldEntry {
        FieldEntry {
            key: key.to_string(),
            ty,
            optional,
            default: default.map(str::to_string),
            doc: doc.to_string(),
            param: ParamMeta::NONE,
        }
    }

    #[test]
    fn a_parameter_states_its_range_and_when_it_applies() {
        use concinnity_engine::ecs::asset_fields::ParamRange;
        let mut f = field("blend", FieldType::Float, false, Some("0.5"), "How much.");
        f.param = ParamMeta {
            range: ParamRange {
                min: Some(0.0),
                max: Some(1.5),
            },
            apply: Some(ApplyClass::Live),
        };
        assert_eq!(
            render_field_bullet(&f),
            "- `blend`: A float. How much. Defaults to `0.5`. Clamped to `[0, 1.5]`. Applies live."
        );
        f.param.range.max = None;
        f.param.apply = Some(ApplyClass::Restart);
        assert!(
            render_field_bullet(&f).ends_with("At least `0`. Applies at the next launch."),
            "{}",
            render_field_bullet(&f)
        );
        f.param.range = ParamRange {
            min: None,
            max: Some(24.0),
        };
        f.param.apply = Some(ApplyClass::Rebuild);
        assert!(
            render_field_bullet(&f)
                .ends_with("At most `24`. Applies live, rebuilding the passes it gates.")
        );
        f.param = ParamMeta::NONE;
        assert!(render_field_bullet(&f).ends_with("Defaults to `0.5`."));
    }

    #[test]
    fn type_phrase_covers_scalars_and_enums() {
        assert_eq!(type_phrase(&FieldType::Bool), "A boolean");
        assert_eq!(type_phrase(&FieldType::Float), "A float");
        assert_eq!(type_phrase(&FieldType::Integer), "An integer");
        assert_eq!(type_phrase(&FieldType::Str), "A string");
        assert_eq!(type_phrase(&FieldType::Object), "An object");
        assert_eq!(
            type_phrase(&FieldType::Array {
                elem: Box::new(FieldType::Object),
                len: None,
            }),
            "An array of objects"
        );
        assert_eq!(
            type_phrase(&FieldType::Enum(vec!["vertex".into(), "fragment".into()])),
            "A string (one of `vertex` or `fragment`)"
        );
        assert_eq!(
            type_phrase(&FieldType::Enum(vec![
                "quality".into(),
                "balanced".into(),
                "performance".into()
            ])),
            "A string (one of `quality`, `balanced`, or `performance`)"
        );
    }

    #[test]
    fn type_phrase_covers_arrays_and_named() {
        let arr4 = FieldType::Array {
            elem: Box::new(FieldType::Float),
            len: Some(4),
        };
        assert_eq!(type_phrase(&arr4), "An array of 4 floats");
        let vec_str = FieldType::Array {
            elem: Box::new(FieldType::Str),
            len: None,
        };
        assert_eq!(type_phrase(&vec_str), "An array of strings");
        let vec_named = FieldType::Array {
            elem: Box::new(FieldType::Named("WaterWave".into())),
            len: None,
        };
        assert_eq!(
            type_phrase(&vec_named),
            "An array of [WaterWave](WaterWave.md) objects"
        );
        assert_eq!(
            type_phrase(&FieldType::Named("PropCollider".into())),
            "A [PropCollider](PropCollider.md) object"
        );
        assert_eq!(
            type_phrase(&FieldType::NamedEnum("ShaderKind".into())),
            "A string (see [ShaderKind](ShaderKind.md))"
        );
        let nested = FieldType::Array {
            elem: Box::new(FieldType::Array {
                elem: Box::new(FieldType::Float),
                len: Some(2),
            }),
            len: None,
        };
        assert_eq!(type_phrase(&nested), "An array of arrays of 2 floats");
    }

    #[test]
    fn slug_matches_lowercase_anchor() {
        assert_eq!(slug("PropCollider"), "propcollider");
        assert_eq!(slug("Camera3D"), "camera3d");
    }

    #[test]
    fn bullet_appends_default_when_doc_silent() {
        let b = render_field_bullet(&field(
            "frames_in_flight",
            FieldType::Integer,
            false,
            Some("2"),
            "Preferred number of frames in flight",
        ));
        assert_eq!(
            b,
            "- `frames_in_flight`: An integer. Preferred number of frames in flight. Defaults to `2`."
        );
    }

    #[test]
    fn bullet_skips_default_when_doc_mentions_it() {
        let b = render_field_bullet(&field(
            "validation",
            FieldType::Bool,
            true,
            Some("null"),
            "Enable validation. Defaults to true in debug builds.",
        ));
        // No appended "Defaults to" / "Optional." (the doc already covers it).
        assert_eq!(
            b,
            "- `validation`: A boolean. Enable validation. Defaults to true in debug builds."
        );
    }

    #[test]
    fn bullet_marks_optional_when_null_default() {
        let b = render_field_bullet(&field(
            "collider",
            FieldType::Named("PropCollider".into()),
            true,
            Some("null"),
            "Collision volume",
        ));
        assert_eq!(
            b,
            "- `collider`: A [PropCollider](PropCollider.md) object. Collision volume. Optional."
        );
    }

    #[test]
    fn parameters_section_empty_for_no_fields() {
        assert_eq!(render_parameters(&[]), "");
    }

    #[test]
    fn values_section_renders_each_value() {
        let vals = vec![
            EnumValue {
                value: "left".into(),
                doc: "Pack against the left edge".into(),
                fields: Vec::new(),
            },
            EnumValue {
                value: "center".into(),
                doc: String::new(),
                fields: Vec::new(),
            },
        ];
        let s = render_values(&vals);
        assert!(s.starts_with("## Values\n\n"));
        assert!(s.contains("- `left`: Pack against the left edge."));
        assert!(s.contains("- `center`\n"));
    }

    // A variant holding an object lists that object's fields beneath it.
    #[test]
    fn a_variant_lists_its_fields_beneath_it() {
        let vals = vec![EnumValue {
            value: "{\"wait\": {...}}".into(),
            doc: "Wait".into(),
            fields: vec![field(
                "seconds",
                FieldType::Float,
                false,
                Some("1.0"),
                "How long",
            )],
        }];
        let s = render_values(&vals);
        assert!(
            s.contains("- `{\"wait\": {...}}`: Wait.\n  - `seconds`: A float. How long. Defaults to `1.0`.\n"),
            "{s}"
        );
    }

    #[test]
    fn values_section_empty_for_no_values() {
        assert_eq!(render_values(&[]), "");
    }

    #[test]
    fn rewrite_doc_links_resolves_known_anchors_only() {
        let mut map = HashMap::new();
        map.insert("audioemitter".to_string(), "AudioEmitter".to_string());
        map.insert("camera3d".to_string(), "Camera3D".to_string());
        let doc = "Played by an [AudioEmitter](#audioemitter); see [Camera3D](#camera3d) \
                   and an [Unknown](#unknown) anchor.";
        let out = rewrite_doc_links(doc, &map);
        assert!(out.contains("[AudioEmitter](AudioEmitter.md)"));
        assert!(out.contains("[Camera3D](Camera3D.md)"));
        // Unknown anchors are left untouched.
        assert!(out.contains("[Unknown](#unknown)"));
    }

    #[test]
    fn rewrite_doc_links_leaves_relative_links_alone() {
        let map = HashMap::new();
        let doc = "A [PropCollider](PropCollider.md) object.";
        assert_eq!(rewrite_doc_links(doc, &map), doc);
    }

    #[test]
    fn rewrite_doc_links_rewrites_shortcut_type_links() {
        let mut map = HashMap::new();
        map.insert("shadowupdate".to_string(), "ShadowUpdate".to_string());
        let doc = "How often. See [ShadowUpdate]. Also [ShadowUpdate](ShadowUpdate.md) stays.";
        let out = rewrite_doc_links(doc, &map);
        assert!(out.contains("See [ShadowUpdate](ShadowUpdate.md)."));
        // The already-linked occurrence is not double-wrapped.
        assert!(!out.contains(".md.md"));
        assert!(!out.contains(".md)](ShadowUpdate.md)"));
    }

    #[test]
    fn rewrite_doc_links_skips_non_type_brackets() {
        let mut map = HashMap::new();
        map.insert("prop".to_string(), "Prop".to_string());
        let doc = "An array [0, 1] and a [Prop] and a label [text][Prop].";
        let out = rewrite_doc_links(doc, &map);
        assert!(out.contains("and a [Prop](Prop.md) and"));
        assert!(out.contains("[0, 1]")); // not a documented type
        assert!(out.contains("[text][Prop]")); // collapsed-reference label left alone
    }
}
