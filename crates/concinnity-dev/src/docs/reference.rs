// Assembles the asset reference: one entry per authorable asset and per reference
// type its fields reach, from the derived schema.
//
// Each entry has a `summary` (the first rustdoc paragraph) and a `full_doc` (the
// rustdoc plus a `## Parameters` list). Cross-references become relative
// `Name.md` links.

use std::collections::{BTreeMap, HashMap, HashSet};

use concinnity_engine::ecs::schema::{
    self, Body, FieldSchema, TypeSchema, ValueSchema, VariantPayload, VariantSchema,
};

use super::defaults::{Defaults, default_text};
use super::prose::{
    collapse_doc, entry_examples_as_lines, first_paragraph, strip_rust_blocks, strip_table_lines,
};
use super::render::{
    EnumValue, FieldEntry, FieldType, render_field_bullet, render_parameters, render_values,
    rewrite_doc_links, slug,
};

/// One documented type: an authorable asset, or a reference type (a nested
/// value type or documented enum) an asset embeds.
pub(super) struct AssetDoc {
    /// The type's registry name.
    pub(super) type_name: String,
    /// First paragraph of the type's rustdoc.
    pub(super) summary: String,
    /// The type's full rustdoc body.
    pub(super) full_doc: String,
    /// Each field's key and its description: the text of its parameter bullet
    /// after the key.
    pub(super) fields: Vec<(String, String)>,
    /// True for a nested value type or enum rather than an asset.
    pub(super) is_reference_type: bool,
}

/// An authorable asset: its registry name and the schema a world line is read
/// through.
pub(super) struct AssetEntry {
    pub(super) name: &'static str,
    pub(super) schema: &'static TypeSchema,
}

/// Every authorable asset in the authoring registry. A `RuntimeOnly` component
/// is engine-internal, never declared in a world, so it gets no page.
pub(super) fn registry_assets() -> Vec<AssetEntry> {
    use concinnity_cook::authoring::registry::{AssetOrigin, RegisteredType};

    RegisteredType::all()
        .iter()
        .filter(|ty| ty.registration().origin != AssetOrigin::RuntimeOnly)
        .map(|ty| AssetEntry {
            name: ty.as_str(),
            schema: ty.schema(),
        })
        .collect()
}

/// Every documented type, assets first, each group sorted by name.
pub(super) fn build(assets: &[AssetEntry]) -> Vec<AssetDoc> {
    let mut ctx = Ctx {
        asset_by_schema: assets.iter().map(|a| (a.schema.name, a.name)).collect(),
        value_types: BTreeMap::new(),
        enums: BTreeMap::new(),
    };

    let mut asset_docs: Vec<Entry> = assets
        .iter()
        .map(|a| {
            let (summary, full_doc, fields) = render_struct(a.schema, &mut ctx);
            Entry {
                name: a.name.to_string(),
                summary,
                full_doc,
                fields,
            }
        })
        .collect();

    // Reference types, to a fixpoint: rendering a struct or a union reaches the
    // types its fields and payloads hold, and each of those is owed a page.
    let mut ref_types: Vec<Entry> = Vec::new();
    let mut done: HashSet<&str> = HashSet::new();
    loop {
        let structs: Vec<&'static TypeSchema> = ctx
            .value_types
            .values()
            .filter(|s| !done.contains(s.name))
            .copied()
            .collect();
        let enums: Vec<&'static TypeSchema> = ctx
            .enums
            .values()
            .filter(|s| !done.contains(s.name))
            .copied()
            .collect();
        if structs.is_empty() && enums.is_empty() {
            break;
        }
        for s in structs {
            done.insert(s.name);
            let (summary, full_doc, fields) = render_struct(s, &mut ctx);
            ref_types.push(Entry {
                name: s.name.to_string(),
                summary: or_fallback(summary, "Nested object embedded by other assets."),
                full_doc,
                fields,
            });
        }
        for s in enums {
            done.insert(s.name);
            let (summary, full_doc) = render_enum(s, &mut ctx);
            ref_types.push(Entry {
                name: s.name.to_string(),
                summary: or_fallback(summary, "A set of named string values."),
                full_doc,
                fields: Vec::new(),
            });
        }
    }

    // Rewrite hand-written `](#anchor)` cross-references in every doc body to
    // the relative `.md` form, resolving anchors through the set of all
    // documented names.
    let name_for_slug: HashMap<String, String> = asset_docs
        .iter()
        .chain(ref_types.iter())
        .map(|e| (slug(&e.name), e.name.clone()))
        .collect();
    for e in asset_docs.iter_mut().chain(ref_types.iter_mut()) {
        e.summary = rewrite_doc_links(&e.summary, &name_for_slug);
        e.full_doc = rewrite_doc_links(&e.full_doc, &name_for_slug);
        for (_, text) in &mut e.fields {
            *text = rewrite_doc_links(text, &name_for_slug);
        }
    }

    asset_docs.sort_by(|a, b| a.name.cmp(&b.name));
    ref_types.sort_by(|a, b| a.name.cmp(&b.name));
    let docs = |entries: Vec<Entry>, is_reference_type| {
        entries.into_iter().map(move |e| AssetDoc {
            type_name: e.name,
            summary: e.summary,
            full_doc: e.full_doc,
            fields: e.fields,
            is_reference_type,
        })
    };
    docs(asset_docs, false)
        .chain(docs(ref_types, true))
        .collect()
}

// The types a render pass has reached so far.
struct Ctx {
    // An asset's args schema name -> the asset's registry name, so a field
    // embedding another asset links to that asset's own page.
    asset_by_schema: HashMap<&'static str, &'static str>,
    // Value-type structs reached from a field, each owed a page.
    value_types: BTreeMap<&'static str, &'static TypeSchema>,
    // Documented enums reached from a field, each owed a page.
    enums: BTreeMap<&'static str, &'static TypeSchema>,
}

// One rendered type: its name, one-line summary, full doc body (the
// description followed by the generated Parameters/Values section), and its
// fields' descriptions.
struct Entry {
    name: String,
    summary: String,
    full_doc: String,
    fields: Vec<(String, String)>,
}

fn or_fallback(summary: String, fallback: &str) -> String {
    if summary.is_empty() {
        fallback.to_string()
    } else {
        summary
    }
}

// A struct's page body: its rustdoc, then its fields as parameter bullets.
// Also each field's bullet text after its key.
fn render_struct(s: &'static TypeSchema, ctx: &mut Ctx) -> (String, String, Vec<(String, String)>) {
    let doc = entry_examples_as_lines(&strip_rust_blocks(s.doc));
    let mut fields = Vec::new();
    collect_fields(s, ctx, &mut fields);
    let full_doc = combine(&strip_table_lines(&doc), &render_parameters(&fields));
    let described = fields
        .iter()
        .map(|f| {
            let bullet = render_field_bullet(f);
            let prefix = format!("- `{}`: ", f.key);
            let text = bullet.strip_prefix(&prefix).unwrap_or(&bullet).to_string();
            (f.key.clone(), text)
        })
        .collect();
    (first_paragraph(&doc), full_doc, described)
}

// Render a documented enum's page body: its enum-level rustdoc followed by a
// `## Values` list, one bullet per authored name with its own doc.
fn render_enum(s: &'static TypeSchema, ctx: &mut Ctx) -> (String, String) {
    let values: Vec<EnumValue> = match s.body {
        Body::Variants(variants) => variants.iter().map(|v| variant_value(v, s, ctx)).collect(),
        _ => enum_values(s)
            .iter()
            .map(|v| EnumValue {
                value: v.name.to_string(),
                doc: collapse_doc(v.doc),
                fields: Vec::new(),
            })
            .collect(),
    };
    let cleaned = strip_table_lines(&strip_rust_blocks(s.doc));
    (
        first_paragraph(s.doc),
        combine(&cleaned, &render_values(&values)),
    )
}

// Join a cleaned description with a generated section, dropping whichever is
// empty.
fn combine(description: &str, section: &str) -> String {
    match (description.is_empty(), section.is_empty()) {
        (_, true) => description.to_string(),
        (true, false) => section.to_string(),
        (false, false) => format!("{}\n\n{}", description, section.trim_end()),
    }
}

// The parameter bullets for `s`'s fields. A flattened field contributes its
// own type's fields in its place, with that type's defaults, since serde reads
// them from the same object.
fn collect_fields(s: &'static TypeSchema, ctx: &mut Ctx, out: &mut Vec<FieldEntry>) {
    let Body::Fields(fields) = s.body else {
        return;
    };
    let defaults = Defaults::of(s);
    for field in fields {
        if field.is_flattened() {
            if let schema::FieldType::Nested(inner) = (field.ty)() {
                collect_fields(inner, ctx, out);
            }
            continue;
        }
        out.push(field_entry(field, &defaults, ctx));
    }
}

fn field_entry(field: &FieldSchema, defaults: &Defaults, ctx: &mut Ctx) -> FieldEntry {
    let ty = (field.ty)();
    FieldEntry {
        key: field.key.to_string(),
        optional: matches!(ty, schema::FieldType::Optional(_)),
        default: defaults
            .field(field)
            .filter(|value| states_something(unwrap_optional(ty), value))
            .map(|value| default_text(&value)),
        ty: resolve_type(ty, ctx),
        doc: collapse_doc(field.doc),
        param: field.param,
    }
}

// Whether a default says more than the page already does. A reference naming
// no asset says nothing, and neither does a nested object that is exactly its
// own type's default, which that type's page states field by field.
fn states_something(ty: schema::FieldType, value: &serde_json::Value) -> bool {
    match ty {
        schema::FieldType::Reference(_) => value.as_str() != Some(""),
        schema::FieldType::Nested(inner) => Defaults::of(inner).container() != Some(value),
        _ => true,
    }
}

fn unwrap_optional(ty: schema::FieldType) -> schema::FieldType {
    match ty {
        schema::FieldType::Optional(inner) => unwrap_optional(inner()),
        other => other,
    }
}

// The phrase-level type of a field, recording each nested struct and
// documented enum it reaches so that type gets its own page.
fn resolve_type(ty: schema::FieldType, ctx: &mut Ctx) -> FieldType {
    match ty {
        schema::FieldType::Bool => FieldType::Bool,
        schema::FieldType::Float => FieldType::Float,
        schema::FieldType::Integer => FieldType::Integer,
        schema::FieldType::Str | schema::FieldType::Reference(_) => FieldType::Str,
        schema::FieldType::Object => FieldType::Object,
        schema::FieldType::Optional(inner) => resolve_type(inner(), ctx),
        schema::FieldType::Array { elem, len } => FieldType::Array {
            elem: Box::new(resolve_type(elem(), ctx)),
            len,
        },
        schema::FieldType::Nested(s) => {
            if let Some(asset) = ctx.asset_by_schema.get(s.name) {
                FieldType::Named(asset.to_string())
            } else {
                ctx.value_types.entry(s.name).or_insert(s);
                FieldType::Named(s.name.to_string())
            }
        }
        schema::FieldType::Enum(s) if matches!(s.body, Body::Variants(_)) => {
            ctx.enums.entry(s.name).or_insert(s);
            FieldType::Tagged(s.name.to_string())
        }
        schema::FieldType::Enum(s) => {
            if enum_is_documented(s) {
                ctx.enums.entry(s.name).or_insert(s);
                FieldType::NamedEnum(s.name.to_string())
            } else {
                FieldType::Enum(enum_values(s).iter().map(|v| v.name.to_string()).collect())
            }
        }
    }
}

fn enum_values(s: &TypeSchema) -> &'static [ValueSchema] {
    match s.body {
        Body::Values(values) => values,
        Body::Fields(_) | Body::Variants(_) => &[],
    }
}

// A documented enum gets its own page (its values carry their docs there); an
// undocumented one is rendered inline as a closed set of string values.
fn enum_is_documented(s: &TypeSchema) -> bool {
    !s.doc.trim().is_empty() || enum_values(s).iter().any(|v| !v.doc.trim().is_empty())
}

// A tagged-union variant as its written form: the bare name, or the one-key
// object with a placeholder for what goes under it, and a struct variant's
// fields beneath it. A payload with a page of its own, other than `owner`'s,
// is linked from the doc line.
fn variant_value(v: &VariantSchema, owner: &TypeSchema, ctx: &mut Ctx) -> EnumValue {
    let mut doc = collapse_doc(v.doc);
    let (under, fields) = match v.payload {
        VariantPayload::Bare => {
            return EnumValue {
                value: format!("\"{}\"", v.name),
                doc,
                fields: Vec::new(),
            };
        }
        VariantPayload::Value(payload) => {
            let ty = payload();
            let linked =
                |page: &str| page == owner.name || doc.contains(&format!("(#{})", slug(page)));
            if let Some(page) = page_of(&resolve_type(ty, ctx)).filter(|p| !linked(p)) {
                doc = format!("{doc} See [{page}]({page}.md).");
            }
            (placeholder(ty), Vec::new())
        }
        VariantPayload::Fields(fields) => {
            let defaults = Defaults::none();
            let fields = fields
                .iter()
                .map(|f| field_entry(f, &defaults, ctx))
                .collect();
            ("{...}".to_string(), fields)
        }
    };
    EnumValue {
        value: format!("{{\"{}\": {under}}}", v.name),
        doc,
        fields,
    }
}

// The documented type a resolved payload names, through any arrays around it.
fn page_of(ty: &FieldType) -> Option<&str> {
    match ty {
        FieldType::Named(name) | FieldType::NamedEnum(name) | FieldType::Tagged(name) => Some(name),
        FieldType::Array { elem, .. } => page_of(elem),
        _ => None,
    }
}

// What an example writes in place of a payload of type `ty`.
fn placeholder(ty: schema::FieldType) -> String {
    match ty {
        schema::FieldType::Reference(targets) if !targets.is_empty() => {
            format!("\"<{} name>\"", targets.join(" or "))
        }
        schema::FieldType::Reference(_) | schema::FieldType::Str => "\"<name>\"".to_string(),
        schema::FieldType::Integer => "<integer>".to_string(),
        schema::FieldType::Float => "<number>".to_string(),
        schema::FieldType::Bool => "<true or false>".to_string(),
        schema::FieldType::Optional(inner) => placeholder(inner()),
        schema::FieldType::Enum(inner) if matches!(inner.body, Body::Values(_)) => {
            format!("\"<{}>\"", inner.name)
        }
        schema::FieldType::Enum(inner) => format!("<{}>", inner.name),
        schema::FieldType::Array {
            elem,
            len: Some(n @ 1..=4),
        } => format!("[{}]", vec![placeholder(elem()); n].join(", ")),
        schema::FieldType::Array { elem, .. } => format!("[{}, ...]", placeholder(elem())),
        schema::FieldType::Nested(_) | schema::FieldType::Object => "{...}".to_string(),
    }
}
