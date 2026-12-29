// The asset, API and settings references, all generated from what this build
// compiled in: the pages `cn docs` prints and the tree under `docs/user/` the
// checkout carries. A program with a command line adds that one's page.

mod api;
mod defaults;
mod listing;
mod page;
mod prose;
mod reference;
mod render;
mod search;
mod settings;
mod summary;
mod tool_settings;

pub use page::AUTOGEN_MARKER;
pub(crate) use prose::{collapse_doc, sentence};

use page::{IndexEntry, render_index, render_page};
use reference::AssetDoc;
use std::collections::BTreeMap;
use std::io;
use std::sync::OnceLock;

// Where the asset pages sit, relative to the root of the reference tree.
const PAGES_DIR: &str = "docs/user/assets";

// What renders the reference page of the program's command line.
type CommandLine = fn() -> String;

static COMMAND_LINE: OnceLock<CommandLine> = OnceLock::new();

/// Have the topic `cli` be the page `render` gives, for a program that has a
/// command line. Without one there is no such topic. The first call wins.
pub(crate) fn add_command_line(render: CommandLine) {
    let _first = COMMAND_LINE.set(render);
}

fn command_line() -> Option<CommandLine> {
    COMMAND_LINE.get().copied()
}

// The asset reference as markdown, keyed by page file name (`Prop.md`,
// `index.md`).
fn asset_pages(docs: &[AssetDoc]) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for d in docs {
        let body = if d.type_name == settings::TYPE_NAME {
            settings::render(docs)
        } else {
            d.full_doc.clone()
        };
        out.insert(
            format!("{}.md", d.type_name),
            render_page(&d.type_name, &body),
        );
    }

    let index = |reference_types: bool| -> Vec<IndexEntry> {
        docs.iter()
            .filter(|d| d.is_reference_type == reference_types)
            .map(|d| IndexEntry {
                name: d.type_name.clone(),
                summary: d.summary.clone(),
            })
            .collect()
    };
    out.insert(
        "index.md".to_string(),
        render_index(&index(false), &index(true)),
    );
    out
}

/// Every reference page but the command line's, keyed by its `/`-separated path
/// relative to the root of the reference tree: the asset pages under
/// `docs/user/assets/`, the API and settings references, and the JSON schema of
/// a settings file.
///
/// Each markdown page opens with [`AUTOGEN_MARKER`].
pub(crate) fn reference_pages() -> BTreeMap<String, String> {
    let docs = reference::build(&reference::registry_assets());
    let mut pages: BTreeMap<String, String> = asset_pages(&docs)
        .into_iter()
        .map(|(file, page)| (format!("{PAGES_DIR}/{file}"), page))
        .collect();
    pages.insert(api::PAGE.to_string(), api::render(&docs));
    pages.insert(tool_settings::PAGE.to_string(), tool_settings::render());
    pages.insert(
        tool_settings::SCHEMA.to_string(),
        crate::settings::render_schema(),
    );
    pages
}

/// Every topic grouped by kind, each with a one-line summary.
pub(crate) fn topic_list() -> String {
    let docs = reference::build(&reference::registry_assets());
    listing::render(&docs, command_line().is_some())
}

/// The topics whose page mentions `word`, best match first, each with the
/// first line that mentions it.
///
/// # Errors
///
/// Returns `InvalidInput` for a blank word and `NotFound` when no page
/// mentions it.
pub(crate) fn search(word: &str) -> io::Result<String> {
    let docs = reference::build(&reference::registry_assets());
    search::render(&searchable_pages(&docs, command_line()), word)
}

// Every page a topic other than the index names, keyed by that topic.
fn searchable_pages(docs: &[AssetDoc], command_line: Option<CommandLine>) -> Vec<(String, String)> {
    let mut pages: Vec<(String, String)> = asset_pages(docs)
        .into_iter()
        .filter_map(|(file, page)| {
            let topic = file.strip_suffix(".md")?;
            (topic != "index").then(|| (topic.to_string(), page))
        })
        .collect();
    pages.extend(command_line.map(|render| ("cli".to_string(), render())));
    pages.push(("api".to_string(), api::render(docs)));
    pages.push(("settings".to_string(), tool_settings::render()));
    pages
}

/// The reference page `topic` names: an asset type such as `PointLight`,
/// `assets` (or `index`) for the index of every type, `cli`, `api` or `settings`. Case is
/// ignored, and a `.md` suffix and leading directories are dropped, so a link
/// read off a page names its target.
///
/// # Errors
///
/// Returns `NotFound` when no page has that name.
pub(crate) fn topic_page(topic: &str) -> io::Result<String> {
    let docs = reference::build(&reference::registry_assets());
    find_topic(&docs, command_line(), topic)
}

const INDEX_TOPIC: &str = "assets";

fn find_topic(
    docs: &[AssetDoc],
    command_line: Option<CommandLine>,
    topic: &str,
) -> io::Result<String> {
    let name = topic_name(topic);
    if name.eq_ignore_ascii_case("cli")
        && let Some(render) = command_line
    {
        return Ok(render());
    }
    if name.eq_ignore_ascii_case("api") {
        return Ok(api::render(docs));
    }
    if name.eq_ignore_ascii_case("settings") {
        return Ok(tool_settings::render());
    }
    let name = if name.eq_ignore_ascii_case(INDEX_TOPIC) {
        "index"
    } else {
        name
    };
    let mut pages = asset_pages(docs);
    let file = pages
        .keys()
        .find(|file| {
            file.strip_suffix(".md")
                .is_some_and(|n| n.eq_ignore_ascii_case(name))
        })
        .cloned();
    file.and_then(|file| pages.remove(&file))
        .ok_or_else(|| unknown_topic(docs, name))
}

// `topic` without its directories or `.md` suffix.
fn topic_name(topic: &str) -> &str {
    let file = topic.rsplit(['/', '\\']).next().unwrap_or(topic);
    file.strip_suffix(".md").unwrap_or(file)
}

// The most edits a misspelled topic can be from a type name and still be
// suggested.
const MAX_TYPO_EDITS: usize = 2;

// The error for a topic no page has, naming the asset types it is part of or a
// few edits away from, nearest first.
fn unknown_topic(docs: &[AssetDoc], name: &str) -> io::Error {
    let needle = name.to_ascii_lowercase();
    let mut near: Vec<(usize, &str)> = docs
        .iter()
        .map(|d| d.type_name.as_str())
        .filter(|_| !needle.is_empty())
        .filter_map(|n| {
            let lower = n.to_ascii_lowercase();
            if lower.contains(&needle) {
                return Some((0, n));
            }
            let edits = edit_distance(&lower, &needle);
            (edits <= MAX_TYPO_EDITS).then_some((edits, n))
        })
        .collect();
    near.sort_unstable();
    near.truncate(8);
    let hint = if near.is_empty() {
        String::new()
    } else {
        let names: Vec<&str> = near.iter().map(|&(_, n)| n).collect();
        format!(" Close matches: {}.", names.join(", "))
    };
    io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "no reference page is named '{name}'.{hint} `cn docs` lists every topic, \
             and `cn docs --search WORD` finds the pages that mention a word"
        ),
    )
}

// The Levenshtein distance between `a` and `b`: the fewest single-character
// insertions, deletions and substitutions that turn one into the other.
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let substitute = diagonal + usize::from(ca != cb);
            diagonal = row[j + 1];
            row[j + 1] = substitute.min(row[j] + 1).min(diagonal + 1);
        }
    }
    row[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::ecs::asset_fields::{ApplyClass, ParamMeta, ParamRange};
    use concinnity_engine::ecs::schema::{
        Body, FieldDefault, FieldSchema, FieldType, TypeSchema, ValueSchema, VariantPayload,
        VariantSchema,
    };
    use std::collections::BTreeMap as Map;

    // A test vocabulary in the shape the derives emit. It carries an anchor link, so
    // the link check below asserts something.
    static WIDGET: TypeSchema = TypeSchema {
        name: "Widget",
        doc: "A widget in the world.\n\nThe shape it embeds is a [collider](#widgetcollider).",
        body: Body::Fields(&[
            FieldSchema {
                key: "mesh",
                doc: "The mesh\nto draw.",
                ty: || FieldType::Str,
                default: FieldDefault::Value(|| Some(Box::new("cube"))),
                param: ParamMeta::NONE,
            },
            FieldSchema {
                key: "collider",
                doc: "The shape it collides with.",
                ty: || FieldType::Optional(|| FieldType::Nested(&WIDGET_COLLIDER)),
                default: FieldDefault::Null,
                param: ParamMeta::NONE,
            },
            FieldSchema {
                key: "target",
                doc: "What it points at.",
                ty: || FieldType::Reference(&[]),
                default: FieldDefault::Value(|| Some(Box::new(""))),
                param: ParamMeta::NONE,
            },
        ]),
        default: None,
    };

    static WIDGET_COLLIDER: TypeSchema = TypeSchema {
        name: "WidgetCollider",
        doc: "A collider shape a widget embeds.",
        body: Body::Fields(&[FieldSchema {
            key: "half_extents",
            doc: "Half the box's size on each axis.",
            ty: || FieldType::Array {
                elem: || FieldType::Float,
                len: Some(3),
            },
            default: FieldDefault::Container,
            param: ParamMeta::NONE,
        }]),
        default: Some(|| Some(Box::new(Map::from([("half_extents", [0.5_f32; 3])])))),
    };

    static GADGET: TypeSchema = TypeSchema {
        name: "GadgetArgs",
        doc: "A gadget that makes noise.",
        body: Body::Fields(&[
            FieldSchema {
                key: "volume",
                doc: "How loud, from silent to full.",
                ty: || FieldType::Float,
                default: FieldDefault::Value(|| Some(Box::new(1.0_f32))),
                param: ParamMeta {
                    range: ParamRange {
                        min: Some(0.0),
                        max: Some(1.0),
                    },
                    apply: Some(ApplyClass::Live),
                },
            },
            FieldSchema {
                key: "mode",
                doc: "How it plays.",
                ty: || FieldType::Enum(&MODE),
                default: FieldDefault::Required,
                param: ParamMeta::NONE,
            },
            FieldSchema {
                key: "widget",
                doc: "The widget it sits on.",
                ty: || FieldType::Nested(&WIDGET),
                default: FieldDefault::Required,
                param: ParamMeta::NONE,
            },
        ]),
        default: None,
    };

    static MODE: TypeSchema = TypeSchema {
        name: "Mode",
        doc: "",
        body: Body::Values(&[
            ValueSchema {
                name: "once",
                doc: "Plays once",
            },
            ValueSchema {
                name: "loop",
                doc: "",
            },
        ]),
        default: None,
    };

    fn synthetic_reference() -> Vec<AssetDoc> {
        reference::build(&[
            reference::AssetEntry {
                name: "Widget",
                schema: &WIDGET,
            },
            reference::AssetEntry {
                name: "Gadget",
                schema: &GADGET,
            },
        ])
    }

    fn describe<'a>(docs: &'a [AssetDoc], type_name: &str) -> &'a AssetDoc {
        docs.iter()
            .find(|d| d.type_name == type_name)
            .unwrap_or_else(|| panic!("{type_name} is documented"))
    }

    // Assets are named by registry name, not by their args schema's; a nested
    // struct and a documented enum a field reaches get pages of their own; and
    // a field embedding another asset links to that asset rather than to a
    // second page for its schema.
    #[test]
    fn assets_and_the_types_their_fields_reach_are_documented() {
        let docs = synthetic_reference();
        let names: Vec<(&str, bool)> = docs
            .iter()
            .map(|d| (d.type_name.as_str(), d.is_reference_type))
            .collect();
        assert_eq!(
            names,
            [
                ("Gadget", false),
                ("Widget", false),
                ("Mode", true),
                ("WidgetCollider", true),
            ]
        );
        let gadget = describe(&docs, "Gadget");
        assert!(
            gadget
                .full_doc
                .contains("- `widget`: A [Widget](Widget.md) object. The widget it sits on."),
            "{}",
            gadget.full_doc
        );
        assert!(
            gadget
                .full_doc
                .contains("- `mode`: A string (see [Mode](Mode.md)). How it plays."),
            "{}",
            gadget.full_doc
        );
        assert!(
            gadget.full_doc.contains(
                "- `volume`: A float. How loud, from silent to full. Defaults to `1.0`. \
                 Clamped to `[0, 1]`. Applies live."
            ),
            "{}",
            gadget.full_doc
        );
        let mode = describe(&docs, "Mode");
        assert_eq!(mode.summary, "A set of named string values.");
        assert!(
            mode.full_doc.contains("- `once`: Plays once.\n- `loop`"),
            "{}",
            mode.full_doc
        );
    }

    static SWITCH: TypeSchema = TypeSchema {
        name: "Switch",
        doc: "Sends a signal when flipped.",
        body: Body::Fields(&[FieldSchema {
            key: "on_flip",
            doc: "What a flip sends.",
            ty: || FieldType::Optional(|| FieldType::Enum(&SIGNAL)),
            default: FieldDefault::Null,
            param: ParamMeta::NONE,
        }]),
        default: None,
    };

    static SIGNAL: TypeSchema = TypeSchema {
        name: "Signal",
        doc: "What a switch sends.",
        body: Body::Variants(&[
            VariantSchema {
                name: "off",
                doc: "Nothing",
                payload: VariantPayload::Bare,
            },
            VariantSchema {
                name: "route",
                doc: "Send it down a track.",
                payload: VariantPayload::Value(|| FieldType::Reference(&["Track"])),
            },
            VariantSchema {
                name: "phase",
                doc: "Change phase.",
                payload: VariantPayload::Value(|| FieldType::Enum(&PHASE)),
            },
            VariantSchema {
                name: "pulse",
                doc: "Pulse at a level.",
                payload: VariantPayload::Fields(&[FieldSchema {
                    key: "level",
                    doc: "How strong.",
                    ty: || FieldType::Enum(&LEVEL),
                    default: FieldDefault::Required,
                    param: ParamMeta::NONE,
                }]),
            },
        ]),
        default: None,
    };

    static LEVEL: TypeSchema = TypeSchema {
        name: "Level",
        doc: "How strong a pulse is.",
        body: Body::Values(&[ValueSchema {
            name: "high",
            doc: "",
        }]),
        default: None,
    };

    static PHASE: TypeSchema = TypeSchema {
        name: "Phase",
        doc: "A phase to change to.",
        body: Body::Variants(&[VariantSchema {
            name: "step",
            doc: "Step by a count.",
            payload: VariantPayload::Value(|| FieldType::Integer),
        }]),
        default: None,
    };

    // A tagged union a field holds gets a page listing each variant in its
    // written form, and so does a type reached only through a payload.
    #[test]
    fn a_tagged_union_and_the_unions_its_payloads_reach_are_documented() {
        let docs = reference::build(&[reference::AssetEntry {
            name: "Switch",
            schema: &SWITCH,
        }]);
        let switch = describe(&docs, "Switch");
        assert!(
            switch.full_doc.contains(
                "- `on_flip`: A string or single-key object (see [Signal](Signal.md)). What a flip sends."
            ),
            "{}",
            switch.full_doc
        );
        let signal = describe(&docs, "Signal");
        for line in [
            "- `\"off\"`: Nothing.",
            "- `{\"route\": \"<Track name>\"}`: Send it down a track.",
            "- `{\"phase\": <Phase>}`: Change phase. See [Phase](Phase.md).",
            "- `{\"pulse\": {...}}`: Pulse at a level.\n  - `level`: A string (see [Level](Level.md)). How strong.",
        ] {
            assert!(
                signal.full_doc.contains(line),
                "{line} in:\n{}",
                signal.full_doc
            );
        }
        let phase = describe(&docs, "Phase");
        assert!(
            phase
                .full_doc
                .contains("- `{\"step\": <integer>}`: Step by a count.")
        );
        // A type reached only through a variant's fields gets its page too.
        assert!(docs.iter().any(|d| d.type_name == "Level"));
    }

    // A field's prose, type and default reach its bullet: a literal default, a
    // default read off the containing type's `Default`, and an optional with
    // none. A reference defaulting to no name states no default.
    #[test]
    fn each_field_states_its_type_doc_and_default() {
        let docs = synthetic_reference();
        let widget = describe(&docs, "Widget");
        assert_eq!(widget.summary, "A widget in the world.");
        for line in [
            "- `mesh`: A string. The mesh to draw. Defaults to `\"cube\"`.",
            "- `collider`: A [WidgetCollider](WidgetCollider.md) object. The shape it collides with. Optional.",
        ] {
            assert!(
                widget.full_doc.contains(line),
                "{line}\n{}",
                widget.full_doc
            );
        }
        let collider = describe(&docs, "WidgetCollider");
        assert!(
            collider.full_doc.contains(
                "- `half_extents`: An array of 3 floats. Half the box's size on each axis. Defaults to `[0.5, 0.5, 0.5]`."
            ),
            "{}",
            collider.full_doc
        );
        assert!(
            describe(&docs, "Gadget")
                .full_doc
                .contains("Defaults to `1.0`.")
        );
    }

    // A topic finds its page whatever its case, with or without the `.md` and
    // directories a link carries, and prints exactly the page the tree holds.
    #[test]
    fn a_topic_names_one_page() {
        let docs = synthetic_reference();
        let pages = asset_pages(&docs);
        for topic in ["Widget", "widget", "Widget.md", "assets/Widget.md"] {
            assert_eq!(
                find_topic(&docs, None, topic).unwrap(),
                pages["Widget.md"],
                "{topic}"
            );
        }
        for topic in ["assets", "Assets", "index", "index.md"] {
            assert_eq!(
                find_topic(&docs, None, topic).unwrap(),
                pages["index.md"],
                "{topic}"
            );
        }
        let commands: CommandLine = || "# Commands".to_string();
        for topic in ["cli", "cli.md"] {
            assert_eq!(
                find_topic(&docs, Some(commands), topic).unwrap(),
                "# Commands"
            );
            assert!(find_topic(&docs, None, topic).is_err());
        }
        assert_eq!(find_topic(&docs, None, "API").unwrap(), api::render(&docs));
        assert_eq!(
            find_topic(&docs, None, "settings.md").unwrap(),
            tool_settings::render()
        );
    }

    #[test]
    fn an_unknown_topic_is_not_found_and_suggests_near_names() {
        let docs = synthetic_reference();
        let err = find_topic(&docs, None, "gadg").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert!(err.to_string().contains("Gadget"), "{err}");
        let err = find_topic(&docs, None, "Wigdet").unwrap_err();
        assert!(err.to_string().contains("Close matches: Widget."), "{err}");
        let err = find_topic(&docs, None, "nothing").unwrap_err();
        assert!(!err.to_string().contains("Close matches"), "{err}");
        assert!(err.to_string().contains("--search"), "{err}");
    }

    #[test]
    fn edit_distance_counts_single_character_edits() {
        assert_eq!(edit_distance("pointlight", "pointlight"), 0);
        assert_eq!(edit_distance("pointlight", "pointligt"), 1);
        assert_eq!(edit_distance("widget", "wigdet"), 2);
        assert_eq!(edit_distance("", "abc"), 3);
        assert_eq!(edit_distance("kitten", "sitting"), 3);
    }

    // The named topics would hide an asset type's page of the same name.
    #[test]
    fn no_asset_type_shares_a_named_topic() {
        let docs = reference::build(&reference::registry_assets());
        for d in &docs {
            for topic in ["cli", "api", "settings", INDEX_TOPIC, "index"] {
                assert!(!d.type_name.eq_ignore_ascii_case(topic), "{}", d.type_name);
            }
        }
    }

    #[test]
    fn pages_cover_every_type_plus_the_index() {
        let docs = synthetic_reference();
        let pages = asset_pages(&docs);

        assert_eq!(pages.len(), docs.len() + 1);
        assert!(pages.contains_key("index.md"));
        for d in &docs {
            let page = &pages[&format!("{}.md", d.type_name)];
            assert!(page.starts_with(AUTOGEN_MARKER));
            assert!(page.contains(&format!("# {}", d.type_name)));
        }
    }

    #[test]
    fn the_setting_key_page_holds_the_settings_body() {
        let docs = reference::build(&reference::registry_assets());
        let pages = asset_pages(&docs);
        let page = &pages["SettingKey.md"];
        assert!(page.contains("\n## Quality presets\n"), "{page}");
        assert!(page.contains("\n### `vsync`\n"), "{page}");
        assert!(!page.contains("\n## Values\n"), "{page}");
    }

    // Every `](#anchor)` in prose is rewritten to a relative `Name.md` link. Code
    // spans and fences are exempt.
    #[test]
    fn no_in_page_anchor_links_remain() {
        let docs = synthetic_reference();
        let widget = describe(&docs, "Widget");

        assert!(
            widget.full_doc.contains("](WidgetCollider.md)"),
            "the anchor was rewritten to a relative page link: {:?}",
            widget.full_doc
        );
        for d in &docs {
            assert!(
                !prose_only(&d.full_doc).contains("](#"),
                "{} still has an in-page anchor link outside code: {:?}",
                d.type_name,
                d.full_doc
            );
        }
    }

    // The registry documents every type a world may declare, the build-only
    // ones included, and none of the components only a running world mints.
    #[test]
    fn the_registry_lists_every_authorable_asset() {
        let assets = reference::registry_assets();
        let has = |name: &str| assets.iter().any(|a| a.name == name);
        assert!(has("Prop") && has("Prefab") && has("Texture"));
        assert!(!has("Transform"));
        let room = assets.iter().find(|a| a.name == "Room").expect("Room");
        assert_eq!(room.schema.name, "RoomArgs");
    }

    // Strip fenced code blocks and inline code spans, leaving the prose that
    // renders as markdown.
    fn prose_only(doc: &str) -> String {
        let mut out = String::new();
        let mut in_fence = false;
        for line in doc.lines() {
            if line.trim_start().starts_with("```") {
                in_fence = !in_fence;
                continue;
            }
            if in_fence {
                continue;
            }
            // Drop the content of `...` spans; an unpaired backtick keeps the
            // rest of the line, which errs toward checking more, not less.
            let mut parts = line.split('`');
            out.push_str(parts.next().unwrap_or(""));
            while let (Some(_code), Some(prose)) = (parts.next(), parts.next()) {
                out.push_str(prose);
            }
            out.push('\n');
        }
        out
    }
}
