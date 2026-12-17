//! Unknown keys in an entry's args. serde skips a key no field reads, so a
//! misspelled one would otherwise pass as the field's default; this walks the
//! args against the type's authored schema and reports every key it does not
//! name, with the closest one it does when that is near.
//!
//! The walk needs the schema, so without the `schema` feature it finds nothing.

use crate::world_builder::Diagnostic;
use serde_json::Value;

/// A diagnostic for every key in the authored `entries`' args that the type's
/// schema does not name. The `$` keys are left to the structural check.
#[cfg(feature = "schema")]
pub(crate) fn unknown_fields(entries: &[Value]) -> Vec<Diagnostic> {
    use crate::authoring::world::{entry_id, entry_type};
    let mut out = Vec::new();
    for entry in entries {
        // `load_world` gives every entry a handle, so an entry without one
        // never reaches here.
        let (Some(ty), Some(args), Some(name)) =
            (entry_type(entry), entry.get("args"), entry_id(entry))
        else {
            continue;
        };
        let mut found = Vec::new();
        walk::body(&ty.schema().body, args, "", &mut found);
        out.extend(
            found
                .into_iter()
                .map(|message| Diagnostic::asset(ty.as_str(), name, message)),
        );
    }
    out
}

/// Without the schema there is nothing to walk the args against.
#[cfg(not(feature = "schema"))]
pub(crate) fn unknown_fields(_entries: &[Value]) -> Vec<Diagnostic> {
    Vec::new()
}

#[cfg(feature = "schema")]
mod walk {
    use concinnity_engine::ecs::schema::{Body, FieldSchema, FieldType, VariantPayload};
    use serde_json::{Map, Value};

    /// Check `value` as the type whose body is `body`, at `path`.
    pub(super) fn body(body: &Body, value: &Value, path: &str, out: &mut Vec<String>) {
        match body {
            Body::Fields(fields) => {
                if let Some(object) = value.as_object() {
                    self::fields(fields, object, path, out);
                }
            }
            Body::Variants(variants) => {
                let Some((tag, payload)) = value
                    .as_object()
                    .filter(|o| o.len() == 1)
                    .and_then(|o| o.iter().next())
                else {
                    return;
                };
                let Some(variant) = variants.iter().find(|v| v.name == tag) else {
                    return;
                };
                let path = join(path, tag);
                match variant.payload {
                    VariantPayload::Bare => {}
                    VariantPayload::Value(ty) => field(&ty(), payload, &path, out),
                    VariantPayload::Fields(fields) => {
                        if let Some(object) = payload.as_object() {
                            self::fields(fields, object, &path, out);
                        }
                    }
                }
            }
            Body::Values(_) => {}
        }
    }

    // Check the keys of `object` against `fields`, then each value against
    // its field's type. An object with a flattened field the schema cannot see
    // into is open: its keys go unchecked, though known values still recurse.
    fn fields(
        fields: &[FieldSchema],
        object: &Map<String, Value>,
        path: &str,
        out: &mut Vec<String>,
    ) {
        let mut known = Vec::new();
        let open = !collect(fields, &mut known);
        for (key, value) in object {
            if path.is_empty() && key.starts_with('$') {
                continue;
            }
            match known.iter().find(|(k, _)| *k == key) {
                Some((_, ty)) => field(ty, value, &join(path, key), out),
                None if open => {}
                None => out.push(unknown(
                    &join(path, key),
                    key,
                    known.iter().map(|(k, _)| *k),
                )),
            }
        }
    }

    // Gather the keys `fields` reads, lifting flattened fields' own. False when
    // a flattened field is not a struct of described fields.
    fn collect(fields: &[FieldSchema], known: &mut Vec<(&'static str, FieldType)>) -> bool {
        let mut closed = true;
        for f in fields {
            if !f.is_flattened() {
                known.push((f.key, (f.ty)()));
                continue;
            }
            match (f.ty)() {
                FieldType::Nested(schema) => match schema.body {
                    Body::Fields(inner) => closed &= collect(inner, known),
                    Body::Values(_) | Body::Variants(_) => closed = false,
                },
                _ => closed = false,
            }
        }
        closed
    }

    // Check `value` as a field of type `ty`.
    fn field(ty: &FieldType, value: &Value, path: &str, out: &mut Vec<String>) {
        match ty {
            FieldType::Nested(schema) | FieldType::Enum(schema) => {
                body(&schema.body, value, path, out);
            }
            FieldType::Optional(inner) => field(&inner(), value, path, out),
            FieldType::Array { elem, .. } => {
                if let Some(items) = value.as_array() {
                    let elem = elem();
                    for (i, item) in items.iter().enumerate() {
                        field(&elem, item, &format!("{path}[{i}]"), out);
                    }
                }
            }
            FieldType::Bool
            | FieldType::Float
            | FieldType::Integer
            | FieldType::Str
            | FieldType::Reference(_)
            | FieldType::Object => {}
        }
    }

    fn join(path: &str, key: &str) -> String {
        if path.is_empty() {
            key.to_string()
        } else {
            format!("{path}.{key}")
        }
    }

    // The message for the unknown `key` at `path`, naming the closest of
    // `known` when it is within a few edits.
    fn unknown<'a>(path: &str, key: &str, known: impl Iterator<Item = &'a str>) -> String {
        let message = format!("unknown field `{path}` in `args`");
        match super::closest(key, known) {
            Some(near) => format!("{message}; did you mean `{near}`?"),
            None => message,
        }
    }
}

// The candidate closest to `key` by edit distance, when it is within a third
// of the key's length (at least one edit). The first wins a tie.
#[cfg_attr(
    all(not(feature = "schema"), not(test)),
    expect(dead_code, reason = "only the schema walk suggests a name")
)]
fn closest<'a>(key: &str, candidates: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let limit = (key.chars().count() / 3).max(1);
    candidates
        .map(|c| (levenshtein(key, c), c))
        .filter(|(d, _)| *d <= limit)
        .min_by_key(|(d, _)| *d)
        .map(|(_, c)| c)
}

// The edits (insert, delete, substitute) that turn `a` into `b`.
#[cfg_attr(
    all(not(feature = "schema"), not(test)),
    expect(dead_code, reason = "only the schema walk suggests a name")
)]
fn levenshtein(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = (above + 1)
                .min(row[j] + 1)
                .min(diagonal + usize::from(ca != *cb));
            diagonal = above;
        }
    }
    row[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levenshtein_counts_edits() {
        assert_eq!(levenshtein("intensty", "intensity"), 1);
        assert_eq!(levenshtein("", "abc"), 3);
        assert_eq!(levenshtein("kitten", "sitting"), 3);
        assert_eq!(levenshtein("same", "same"), 0);
    }

    #[test]
    fn closest_suggests_only_near_names() {
        let names = ["color", "intensity", "range"];
        assert_eq!(closest("intensty", names.into_iter()), Some("intensity"));
        assert_eq!(closest("colour", names.into_iter()), Some("color"));
        assert_eq!(closest("brightness", names.into_iter()), None);
    }

    #[cfg(feature = "schema")]
    fn messages(line: Value) -> Vec<String> {
        unknown_fields(&[line])
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    #[cfg(feature = "schema")]
    #[test]
    fn a_misspelled_key_names_the_closest_field() {
        let line =
            serde_json::json!({"type": "PointLight", "args": {"$id": "lamp", "intensty": 2.0}});
        assert_eq!(
            messages(line),
            ["PointLight 'lamp': unknown field `intensty` in `args`; did you mean `intensity`?"]
        );
    }

    #[cfg(feature = "schema")]
    #[test]
    fn a_key_with_no_near_field_gets_no_suggestion() {
        let line =
            serde_json::json!({"type": "PointLight", "args": {"$id": "lamp", "wattage": 60}});
        assert_eq!(
            messages(line),
            ["PointLight 'lamp': unknown field `wattage` in `args`"]
        );
    }

    // A hand-built schema with each shape the walk reads: a nested struct, a
    // flattened one, an array of structs, a tagged union, and an open object.
    #[cfg(feature = "schema")]
    mod shapes {
        use concinnity_engine::ecs::param_meta::ParamMeta;
        use concinnity_engine::ecs::schema::{
            Body, FieldDefault, FieldSchema, FieldType, TypeSchema, VariantPayload, VariantSchema,
        };

        const fn field(key: &'static str, ty: fn() -> FieldType) -> FieldSchema {
            FieldSchema {
                key,
                doc: "",
                ty,
                default: FieldDefault::Null,
                param: ParamMeta::NONE,
            }
        }

        const fn fields(name: &'static str, body: &'static [FieldSchema]) -> TypeSchema {
            TypeSchema {
                name,
                doc: "",
                body: Body::Fields(body),
                default: None,
            }
        }

        static SHADOWS: TypeSchema = fields("Shadows", &[field("map_size", || FieldType::Integer)]);
        static PLACEMENT: TypeSchema =
            fields("Placement", &[field("position", || FieldType::Float)]);
        static SHAPE: TypeSchema = TypeSchema {
            name: "Shape",
            doc: "",
            body: Body::Variants(&[
                VariantSchema {
                    name: "Box",
                    doc: "",
                    payload: VariantPayload::Fields(&[field("size", || FieldType::Float)]),
                },
                VariantSchema {
                    name: "Lit",
                    doc: "",
                    payload: VariantPayload::Value(|| FieldType::Nested(&SHADOWS)),
                },
                VariantSchema {
                    name: "Empty",
                    doc: "",
                    payload: VariantPayload::Bare,
                },
            ]),
            default: None,
        };
        pub(super) static TOP: TypeSchema = fields(
            "Top",
            &[
                field("shadows", || FieldType::Nested(&SHADOWS)),
                field("", || FieldType::Nested(&PLACEMENT)),
                field("shape", || FieldType::Enum(&SHAPE)),
                field("cascades", || FieldType::Array {
                    elem: || FieldType::Optional(|| FieldType::Nested(&SHADOWS)),
                    len: None,
                }),
                field("table", || FieldType::Object),
            ],
        );
        // A flattened field the schema cannot see into leaves its object open.
        pub(super) static OPEN: TypeSchema = fields(
            "Open",
            &[
                field("shadows", || FieldType::Nested(&SHADOWS)),
                field("", || FieldType::Object),
            ],
        );
    }

    #[cfg(feature = "schema")]
    fn walked(schema: &concinnity_engine::ecs::schema::TypeSchema, args: &Value) -> Vec<String> {
        let mut out = Vec::new();
        walk::body(&schema.body, args, "", &mut out);
        out
    }

    #[cfg(feature = "schema")]
    #[test]
    fn a_nested_key_is_named_by_its_path() {
        let args = serde_json::json!({
            "shadows": {"map_sze": 2048},
            "cascades": [null, {"map_size": 1, "mapsize": 2}]
        });
        assert_eq!(
            walked(&shapes::TOP, &args),
            [
                "unknown field `shadows.map_sze` in `args`; did you mean `map_size`?",
                "unknown field `cascades[1].mapsize` in `args`; did you mean `map_size`?",
            ]
        );
    }

    // The keys of a flattened field sit at its parent's level and are known
    // there, and an object of no described shape is not looked into.
    #[cfg(feature = "schema")]
    #[test]
    fn flattened_keys_are_known_and_open_objects_unchecked() {
        let args = serde_json::json!({"position": 1.0, "table": {"anything": 1}, "shadows": {}});
        assert!(walked(&shapes::TOP, &args).is_empty());
        let args = serde_json::json!({"whatever": 2, "shadows": {"map_sze": 1}});
        assert_eq!(
            walked(&shapes::OPEN, &args),
            ["unknown field `shadows.map_sze` in `args`; did you mean `map_size`?"]
        );
    }

    #[cfg(feature = "schema")]
    #[test]
    fn a_variant_payloads_keys_are_checked() {
        let fields = serde_json::json!({"shape": {"Box": {"sise": 1.0}}});
        assert_eq!(
            walked(&shapes::TOP, &fields),
            ["unknown field `shape.Box.sise` in `args`; did you mean `size`?"]
        );
        let value = serde_json::json!({"shape": {"Lit": {"map_size": 1, "bias": 0.1}}});
        assert_eq!(
            walked(&shapes::TOP, &value),
            ["unknown field `shape.Lit.bias` in `args`"]
        );
        for fine in [
            serde_json::json!({"shape": "Empty"}),
            serde_json::json!({"shape": {"Box": {"size": 1.0}}}),
        ] {
            assert!(walked(&shapes::TOP, &fine).is_empty());
        }
    }

    #[cfg(feature = "schema")]
    #[test]
    fn the_id_and_known_keys_pass() {
        let line = serde_json::json!({
            "type": "PointLight",
            "args": {"$id": "lamp", "intensity": 2.0, "color": [1.0, 1.0, 1.0]}
        });
        assert!(messages(line).is_empty());
    }
}
