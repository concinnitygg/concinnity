// `concinnity docs`: write the asset reference pages under docs/assets/, the
// command line reference and the API reference.
//
// The prose, keys, types and defaults all come from the schema the derives
// compile into the engine (`concinnity_engine::ecs::schema`, behind the
// `schema` feature): `reference` walks it from the authoring registry and
// renders each body, `defaults` serializes what an omitted key reads as, and
// `page` assembles the pages. The `SettingKey` page's body comes from
// `settings`, which reads the rustdoc of the engine types it describes, the
// command line page reads the clap tree its derives build from rustdoc, and the
// API page reads the API verb table. Nothing is read from the engine's sources,
// so any build of `concinnity` regenerates the same pages.
//
// The pages are committed to the repository. Whether they still match the
// sources is a question about a checkout, not about this code, so it belongs to
// a repository check rather than a unit test: a test that reads the committed
// pages passes or fails on files no test wrote.

mod api;
mod cli;
mod defaults;
mod page;
mod prose;
mod reference;
mod render;
mod settings;
mod summary;

pub(crate) use summary::type_summaries;

use page::{AUTOGEN_MARKER, IndexEntry, render_index, render_page};
use reference::AssetDoc;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::{fs, io};

// Where the pages land, relative to the directory given on the command line.
const PAGES_DIR: &str = "docs/assets";

// The whole reference as markdown, keyed by page file name (`Prop.md`,
// `index.md`).
fn pages(docs: &[AssetDoc]) -> BTreeMap<String, String> {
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

/// Regenerate the asset reference pages under `docs/assets/`, the command line
/// reference and the API reference from what this build compiled in.
///
/// `root` is the directory the pages go under; `None` uses the working
/// directory. Unchanged pages are left alone, so running this on an
/// up-to-date tree touches nothing.
pub(crate) fn docs(root: Option<&str>) -> io::Result<()> {
    let docs = reference::build(&reference::registry_assets());
    let pages = pages(&docs);
    let root = PathBuf::from(root.unwrap_or("."));
    let dir = root.join(PAGES_DIR);
    let (written, removed) = write_pages(&dir, &pages)?;

    println!(
        "{} asset pages in {} ({written} written, {removed} removed)",
        pages.len(),
        dir.display()
    );

    write_page(&root.join(cli::PAGE), &cli::render())?;
    write_page(&root.join(api::PAGE), &api::render(&docs))
}

// Put one page at `path`, leaving it alone when it already reads `page`.
fn write_page(path: &Path, page: &str) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    if fs::read_to_string(path).ok().as_deref() != Some(page) {
        fs::write(path, page)?;
        println!("wrote {}", path.display());
    }
    Ok(())
}

// Put `pages` on disk in `dir`, pruning the generated pages no longer among
// them. Returns how many were written and how many pruned. Unchanged pages are
// left alone, so running this on an up-to-date tree touches nothing.
fn write_pages(dir: &Path, pages: &BTreeMap<String, String>) -> io::Result<(usize, usize)> {
    fs::create_dir_all(dir)?;

    let mut written = 0usize;
    for (file, content) in pages {
        let path = dir.join(file);
        if fs::read_to_string(&path).ok().as_deref() == Some(content.as_str()) {
            continue;
        }
        fs::write(&path, content)?;
        written += 1;
    }
    Ok((written, remove_stale_pages(dir, pages)?))
}

// Drop generated pages no longer in the reference (a renamed or deleted asset).
// Only files carrying the auto-generated marker are removed, so a hand-authored
// page dropped in the directory survives.
fn remove_stale_pages(dir: &Path, keep: &BTreeMap<String, String>) -> io::Result<usize> {
    let mut removed = 0;
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("md") {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if keep.contains_key(name) {
            continue;
        }
        if fs::read_to_string(&path).is_ok_and(|s| s.starts_with(AUTOGEN_MARKER)) {
            fs::remove_file(&path)?;
            removed += 1;
        }
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::ecs::asset_fields::{ApplyClass, ParamMeta, ParamRange};
    use concinnity_engine::ecs::schema::{
        Body, FieldDefault, FieldSchema, FieldType, TypeSchema, ValueSchema, VariantSchema,
    };
    use std::collections::BTreeMap as Map;

    // A vocabulary the test wrote, in the shape the derives emit: a doc on the
    // type and on each field, and serde's defaults for the parameter table.
    //
    // The engine's own schema instead would tie these to whichever assets it
    // happens to declare, and would assert nothing a doc edit could not
    // silently satisfy: the anchor-link check below only means something
    // because this vocabulary contains an anchor link.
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

    // Writing into a fresh directory produces the whole page set; a stale
    // generated page is pruned on the next run and a hand-authored one is not.
    #[test]
    fn writing_is_complete_and_prunes_only_generated_pages() {
        let tree = concinnity_testing::TempTree::new();
        let dir = tree.path();

        let pages: BTreeMap<String, String> = ["Prop", "Texture"]
            .iter()
            .map(|n| (format!("{n}.md"), render_page(n, "A body.")))
            .collect();
        assert_eq!(write_pages(dir, &pages).expect("first run"), (2, 0));
        for (file, content) in &pages {
            assert_eq!(
                &fs::read_to_string(dir.join(file)).expect("written"),
                content
            );
        }

        // A second run over an unchanged tree touches nothing.
        assert_eq!(write_pages(dir, &pages).expect("second run"), (0, 0));

        fs::write(dir.join("Gone.md"), format!("{AUTOGEN_MARKER}\n\n# Gone\n")).unwrap();
        fs::write(dir.join("notes.md"), "hand written\n").unwrap();
        // Non-Markdown neighbors are skipped outright, marker or not.
        fs::write(dir.join("diagram.png"), format!("{AUTOGEN_MARKER}\n")).unwrap();
        assert_eq!(write_pages(dir, &pages).expect("third run"), (0, 1));
        assert!(!dir.join("Gone.md").exists(), "stale page should be pruned");
        assert!(
            dir.join("notes.md").exists(),
            "hand-authored page should stay"
        );
        assert!(dir.join("diagram.png").exists(), "non-page should stay");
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
                payload: None,
            },
            VariantSchema {
                name: "route",
                doc: "Send it down a track.",
                payload: Some(|| FieldType::Reference(&["Track"])),
            },
            VariantSchema {
                name: "phase",
                doc: "Change phase.",
                payload: Some(|| FieldType::Enum(&PHASE)),
            },
        ]),
        default: None,
    };

    static PHASE: TypeSchema = TypeSchema {
        name: "Phase",
        doc: "A phase to change to.",
        body: Body::Variants(&[VariantSchema {
            name: "step",
            doc: "Step by a count.",
            payload: Some(|| FieldType::Integer),
        }]),
        default: None,
    };

    // A tagged union a field holds gets a page listing each variant in its
    // written form, and so does one reached only through another's payload.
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

    #[test]
    fn pages_cover_every_type_plus_the_index() {
        let docs = synthetic_reference();
        let pages = pages(&docs);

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
        let pages = pages(&docs);
        let page = &pages["SettingKey.md"];
        assert!(page.contains("\n## Quality presets\n"), "{page}");
        assert!(page.contains("\n### `vsync`\n"), "{page}");
        assert!(!page.contains("\n## Values\n"), "{page}");
    }

    // No `](#anchor)` cross-reference survives into a page's prose: every one is
    // rewritten to a relative `Name.md` link. Code spans and fenced blocks are
    // exempt, since they never render as links and a doc may legitimately show
    // anchor syntax verbatim (StoryImport documents its own Markdown dialect).
    //
    // The synthetic vocabulary contains such a link, so this fails if the
    // rewriting stops happening -- not only if some asset's prose happens to
    // carry one.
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
