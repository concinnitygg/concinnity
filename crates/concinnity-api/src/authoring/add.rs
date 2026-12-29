//! Add assets to a .jsonl file.
//!
//! `cn add` funnels through `add_to_path`, which:
//!   - creates a missing world from whatever the targets are (a `.txt` / `.md`
//!     target becomes a `TextLabel` whose content is the file body); the
//!     renderer stack itself is injected at build time from the entries'
//!     companions, so no scaffold lines are written,
//!   - appends a named content template's entries (`--template minimal-3d-world`)
//!     when one is requested for a scene landing in a renderer-less world,
//!   - resolves each target as a file path, a known asset type name, or an
//!     inline `["Type", {args}]` entry, building one or more asset entries;
//!     a `.jsonl` file joins with an `Include` line once its lines parse and
//!     it declares no `AppConfig` of its own, and a directory stands for each
//!     `.jsonl` file under it that nothing includes yet,
//!   - patches the .jsonl file atomically. Every target resolves before the
//!     file is touched, so one bad target leaves the world as it was. A world
//!     that checked clean, or is new, is checked again after an `Include`
//!     joins it, and put back if it no longer does. Only the
//!     requested entries are written; injected companions and engine defaults
//!     stay build-time only, and nothing is cooked until the next `cn run` or
//!     `cn cook`.

use concinnity_cook::asset_api::{AssetRequest, create_asset_def};
use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_core::math::SaturatingFrom;

use concinnity_cook::authoring::world::{
    args_with_id, entry_errors, entry_handle, entry_id, entry_type_name, parse_entry,
    parse_world_jsonl, patch_world_jsonl_to, set_entry_id, take_entry_id,
};
use std::path::Path;

use crate::authoring::directory::{Expanded, expand_directories, same_file};
use crate::authoring::validate;

// The type of a line that inlines another file's entries.
const INCLUDE: &str = "Include";

/// The extensions of the files an add takes, lowercase and without the dot:
/// those [`entry_from_path_in`] dispatches on.
pub(crate) const EXTENSIONS: &[&str] = &[
    "json", "jsonl", "hlsl", "ttf", "otf", "gguf", "ogg", "wav", "mp3", "flac", "hdr", "ktx2",
    "obj", "mtl", "png", "jpg", "jpeg", "bmp", "tga", "gif", "txt", "md", "glb", "gltf", "fbx",
];

/// Add the assets `targets` name to `world_path`, printing what changed. See
/// module docs.
///
/// `template` selects a named scaffold preset when scaffolding fires (a scene
/// target landing in a world with no renderer trigger). Unknown names error out
/// before touching the file. `id` declares the `$id` written into the
/// world (see `apply_id_override`) and names a single target only.
///
/// # Errors
///
/// When the target cannot be resolved, or the file cannot be read, fails
/// validation with it, or cannot be written.
pub fn add_to_path<T: AsRef<str>>(
    world_path: &Path,
    id: Option<&str>,
    targets: &[T],
    template: Option<&str>,
) -> std::io::Result<()> {
    for line in add_in(Path::new(""), world_path, id, targets, template, None)? {
        println!("{line}");
    }
    Ok(())
}

/// [`add_to_path`] with each path target read against `root` rather than the
/// working directory, returning what changed, a line each, instead of
/// printing it. `app_config` goes at the head of a file that declares no
/// `AppConfig`, in the same edit, so what joins it is checked against it.
///
/// A file or directory target is named as a command line names it, from
/// `root`, and written into the world as its lines name it, from the
/// project's folder, which holds it.
pub(crate) fn add_in<T: AsRef<str>>(
    root: &Path,
    world_path: &Path,
    id: Option<&str>,
    targets: &[T],
    template: Option<&str>,
    app_config: Option<serde_json::Value>,
) -> std::io::Result<Vec<String>> {
    if id.is_some() && targets.len() > 1 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "--id names a single asset; add the targets one at a time to give each an id",
        ));
    }
    // Where the world's paths resolve, as `cn check` finds it.
    let content_root = if root.as_os_str().is_empty() {
        crate::project::folder_or_cwd()
    } else {
        root.to_path_buf()
    };
    let targets = targets
        .iter()
        .map(|target| from_project(root, &content_root, target.as_ref()))
        .collect::<std::io::Result<Vec<_>>>()?;
    // From here every target reads against the project's folder.
    let root = content_root.as_path();
    let Expanded {
        targets,
        mut report,
    } = expand_directories(root, world_path, id, &targets)?;
    let scaffold = scaffold_to_inject(world_path, &targets, template)?;

    let mut resolved = Vec::with_capacity(targets.len());
    for target in &targets {
        refuse_self_include(root, world_path, target)?;
        let mut entries = resolve_add_target_in(root, target)?;
        if let Some(id) = id {
            apply_id_override(&mut entries, id);
        }
        resolved.push(entries);
    }

    let created = !world_path.exists();
    let content_root = crate::project::root_of(&content_root);
    let content_root = Some(&content_root);
    // A world that checked clean before an `Include` joins it must still do so,
    // and a new one must start clean.
    let includes = resolved.iter().flatten().any(is_include);
    let recheck = includes && (created || validate(world_path, content_root)?.is_ok());
    let kept = if recheck && !created {
        Some(std::fs::read_to_string(world_path)?)
    } else {
        None
    };
    ensure_world_file_exists(world_path)?;
    let patched = patch_world_jsonl_to(world_path, world_path, |assets| {
        // Append template entries first so the new assets' own systems (e.g. a
        // glTF's Camera3D) run alongside the template's setup. Any template
        // entry whose id already exists in the world is skipped to avoid
        // clobbering user-authored assets that happen to share it.
        for entry in scaffold {
            let taken =
                entry_id(&entry).is_some_and(|n| assets.iter().any(|a| entry_id(a) == Some(n)));
            if !taken {
                assets.push(entry);
            }
        }
        for entries in resolved {
            merge_target(assets, entries, &mut report)?;
        }
        if let Some(config) = app_config
            && !assets.iter().any(is_app_config)
        {
            assets.insert(0, config);
        }
        Ok(())
    });
    if let Err(e) = patched {
        if created {
            remove_new_world(world_path);
        }
        return Err(e);
    }
    if recheck && let Err(errors) = validate(world_path, content_root)? {
        match kept {
            Some(before) => std::fs::write(world_path, before)?,
            None => remove_new_world(world_path),
        }
        return Err(include_broke(&errors));
    }
    Ok(report)
}

// Take back the world a failed add created.
fn remove_new_world(world_path: &Path) {
    #[expect(
        clippy::let_underscore_must_use,
        reason = "the add's own error is what the caller needs; removing the new file is best effort"
    )]
    let _ = std::fs::remove_file(world_path);
}

// Merge one target's entries into the world's `assets`, describing each change
// in `report`. A re-added text file refreshes its TextLabel, a second `.hdr`
// repoints the existing EnvironmentMap and a file the world already includes
// is left as it is; anything else is appended, refusing an id the world
// already declares.
fn merge_target(
    assets: &mut Vec<serde_json::Value>,
    entries: Vec<serde_json::Value>,
    report: &mut Vec<String>,
) -> std::io::Result<()> {
    if let [entry] = entries.as_slice()
        && let Some(path) = included_path(entry)
        && assets.iter().any(|a| included_path(a) == Some(path))
    {
        report.push(format!("Already includes {path}"));
        return Ok(());
    }

    // Re-adding a text file (or any other single-entry TextLabel target)
    // refreshes the existing same-name TextLabel's `content` in place instead
    // of erroring, so editing the file's body and re-adding it "just works".
    // Other args (font, x/y, color, scale, centered, ...) are left alone so any
    // hand edits to the TextLabel survive the refresh.
    if let Some(refreshed) = try_refresh_text_label(assets, &entries) {
        report.push(format!("Refreshed TextLabel '{refreshed}'"));
        return Ok(());
    }

    // A world binds one lighting environment, so a second EnvironmentMap would
    // never render. Point the existing one at the new source instead.
    if let Some((retargeted, source)) = try_retarget_environment_map(assets, &entries) {
        report.push(format!(
            "Pointed existing EnvironmentMap '{retargeted}' at {source}"
        ));
        return Ok(());
    }

    for entry in &entries {
        let Some(entry_name) = entry_id(entry) else {
            continue;
        };
        if let Some(existing) = assets.iter().find(|a| entry_id(a) == Some(entry_name)) {
            let existing_type = existing.get("type").and_then(|v| v.as_str()).unwrap_or("?");
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!(
                    "an asset with `$id` '{entry_name}' (type: {existing_type}) already exists in the file; \
                     remove it first with `cn rm {entry_name}`"
                ),
            ));
        }
    }
    for entry in entries {
        let ty = entry.get("type").and_then(|v| v.as_str()).unwrap_or("?");
        report.push(match entry_id(&entry) {
            Some(name) => format!("Added {ty} '{name}'"),
            None => format!("Added {ty}"),
        });
        assets.push(entry);
    }
    Ok(())
}

// Apply a caller-supplied `$id` to freshly resolved entries: a single entry
// takes it outright; a multi-entry target (e.g. a .metal file with both vertex
// and fragment stages) uses it as a prefix, keeping each entry's existing
// `_vert` / `_frag` style suffix.
pub(crate) fn apply_id_override(entries: &mut [serde_json::Value], id: &str) {
    if let [only] = entries {
        set_entry_id(only, id);
        return;
    }
    for entry in entries {
        let suffix = entry_id(entry)
            .and_then(|existing| existing.rsplit_once('_'))
            .map_or_default(|(_, s)| format!("_{s}"));
        set_entry_id(entry, &format!("{id}{suffix}"));
    }
}

// If `entries` is a single TextLabel matching an existing TextLabel by name,
// overwrite only that entry's `content` and return the name. `None` otherwise.
fn try_refresh_text_label(
    assets: &mut [serde_json::Value],
    entries: &[serde_json::Value],
) -> Option<String> {
    if entries.len() != 1 {
        return None;
    }
    let new = &entries[0];
    if new.get("type").and_then(|v| v.as_str()) != Some("TextLabel") {
        return None;
    }
    let new_name = entry_id(new)?.to_string();
    let new_content = new.get("args").and_then(|a| a.get("content")).cloned()?;

    let existing = assets.iter_mut().find(|a| {
        entry_id(a) == Some(new_name.as_str())
            && a.get("type").and_then(|v| v.as_str()) == Some("TextLabel")
    })?;
    let args = existing.get_mut("args")?.as_object_mut()?;
    args.insert("content".to_string(), new_content);
    Some(new_name)
}

// If `entries` is a single EnvironmentMap and `assets` already declares one,
// repoint the existing one at the new source, since the runtime uses only the
// first. `None` otherwise.
pub(crate) fn try_retarget_environment_map(
    assets: &mut [serde_json::Value],
    entries: &[serde_json::Value],
) -> Option<(String, String)> {
    if entries.len() != 1 {
        return None;
    }
    let new = &entries[0];
    if new.get("type").and_then(|v| v.as_str()) != Some("EnvironmentMap") {
        return None;
    }
    let new_source = new.get("args")?.get("source")?.as_str()?.to_string();

    let index = assets
        .iter()
        .position(|a| a.get("type").and_then(|v| v.as_str()) == Some("EnvironmentMap"))?;
    let name = entry_handle(assets, index)?;
    let args = assets[index].get_mut("args")?.as_object_mut()?;
    args.insert(
        "source".to_string(),
        serde_json::Value::String(new_source.clone()),
    );
    args.insert(
        "generator".to_string(),
        serde_json::Value::String(String::new()),
    );
    Some((name, new_source))
}

// Decide which scaffold entries to inject, if any. An unknown `template`, or
// one without a scene target, is an error even when no scaffold would fire.
fn scaffold_to_inject<T: AsRef<str>>(
    world_path: &Path,
    targets: &[T],
    template: Option<&str>,
) -> std::io::Result<Vec<serde_json::Value>> {
    let template_entries = resolve_template(template)?;

    let Some(entries) = template_entries else {
        // No default scaffold: the renderer stack is injected at build time
        // from the targets' own assets.
        return Ok(Vec::new());
    };

    if !targets.iter().any(|t| is_scene_target(t.as_ref())) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "--template only applies to 3D scene targets (.glb, .fbx)",
        ));
    }
    if world_path.exists() && has_renderer_trigger(world_path)? {
        return Ok(Vec::new());
    }
    Ok(entries)
}

// Map a `--template <name>` value to its entries, looked up in the engine-owned
// `concinnity_cook::authoring::template` registry. Returns:
//   - `Ok(None)`              when no template was requested (use default scaffold)
//   - `Ok(Some(entries))`     when the named template is known
//   - `Err(InvalidInput)`     when the name is unrecognized (typo → fail fast)
fn resolve_template(template: Option<&str>) -> std::io::Result<Option<Vec<serde_json::Value>>> {
    let Some(name) = template else {
        return Ok(None);
    };
    match concinnity_cook::authoring::template::by_name(name) {
        Some(t) => Ok(Some(
            crate::authoring::template_spec::world_template_entries(t),
        )),
        None => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "unknown template '{name}'; available: {}",
                available_templates()
            ),
        )),
    }
}

// Comma-separated list of known template names, for the "unknown template" error.
fn available_templates() -> String {
    concinnity_cook::authoring::template::TEMPLATES
        .iter()
        .map(|t| t.name)
        .collect::<Vec<_>>()
        .join(", ")
}

// Whether the file at `world_path` already declares a type flagged `renders`.
// Malformed lines are skipped; the load path reports them.
fn has_renderer_trigger(world_path: &Path) -> std::io::Result<bool> {
    let content = std::fs::read_to_string(world_path)?;
    Ok(jsonl_has_renderer_trigger(&content))
}

// Pure-string variant of `has_renderer_trigger`, exposed for unit tests.
fn jsonl_has_renderer_trigger(content: &str) -> bool {
    for line in content.lines() {
        let Ok(value) = parse_entry(line.trim()) else {
            continue;
        };
        if let Some(t) = value.get("type").and_then(|v| v.as_str())
            && RegisteredType::parse(t).is_some_and(RegisteredType::renders)
        {
            return true;
        }
    }
    false
}

// Make sure `world_path` (and its parent directory) exists so
// `patch_world_jsonl_to` can read from it. Creates an empty file when missing;
// no-op when the file already exists. A link to nothing is refused rather than
// written through.
fn ensure_world_file_exists(world_path: &Path) -> std::io::Result<()> {
    if world_path.exists() {
        return Ok(());
    }
    if let Some(parent) = world_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::File::create_new(world_path)?;
    tracing::info!("created empty file at {}", world_path.display());
    Ok(())
}

// Whether a target is a 3D scene file, the kind `--template` applies to.
fn is_scene_target(target: &str) -> bool {
    Path::new(target)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| {
            ["glb", "gltf", "fbx"]
                .iter()
                .any(|scene| e.eq_ignore_ascii_case(scene))
        })
}

// The file or directory `target`, read against `root`, as the project's folder
// `content_root` names it. One that is not in the project's assets folder is
// refused, as nothing is copied there: the rest of the project's folder may be a
// repository's, which the agents and the page do not see. A target that is no
// path on disk is returned as it is, for whatever reads it next, unless it
// would then be found in the project's folder, where `root` did not hold it.
fn from_project(root: &Path, content_root: &Path, target: &str) -> std::io::Result<String> {
    use concinnity_host::store::source::normalized;

    if RegisteredType::parse(target).is_some() {
        return Ok(target.to_string());
    }
    if !root.join(target).exists() {
        let elsewhere = normalized(root) != normalized(content_root);
        if elsewhere && (is_path_like(target) || content_root.join(target).exists()) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("no such file: '{target}'"),
            ));
        }
        return Ok(target.to_string());
    }
    let layout = crate::project::Layout::of(content_root)?;
    let refused = |why: String| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "'{target}' is not in the project's {} folder{why}; a file is added from there, \
                 and nothing is copied",
                layout.assets()
            ),
        )
    };
    let on_disk = normalized(&root.join(target));
    let Ok(named) = on_disk.strip_prefix(normalized(content_root)) else {
        return Err(refused(String::new()));
    };
    concinnity_host::store::links::stay_in(content_root, named)
        .map_err(|e| refused(format!(" ({e})")))?;
    if !on_disk.canonicalize()?.starts_with(layout.assets_dir()) {
        return Err(refused(String::new()));
    }
    Ok(crate::authoring::locate::slashed(named))
}

pub(crate) fn is_path_like(s: &str) -> bool {
    // A whole entry is no path, whatever its text holds.
    if s.trim_start().starts_with('[') {
        return false;
    }
    if s.contains('/') || s.contains('\\') {
        return true;
    }
    if s.starts_with('.') || s.starts_with('~') {
        return true;
    }
    // has a dot but the full string isn't a known type name
    if s.contains('.') {
        return RegisteredType::parse(s).is_none();
    }
    false
}

fn validated_entry(
    name: &str,
    asset_type: &str,
    args: serde_json::Value,
) -> std::io::Result<serde_json::Value> {
    // A resource asset does not build a component def. Resolve its args against
    // its registration (supplied over defaults) instead of `create_asset_def`.
    if let Some(rt) = RegisteredType::parse(asset_type).filter(|t| t.is_resource()) {
        let mut resolved = rt
            .registration()
            .default_args
            .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::default()));
        if let (serde_json::Value::Object(base), serde_json::Value::Object(supplied)) =
            (&mut resolved, args)
        {
            for (k, v) in supplied {
                base.insert(k, v);
            }
        }
        return Ok(serde_json::json!({
            "type": asset_type,
            "args": args_with_id(resolved, name),
        }));
    }

    let resolved_args = normalized_args_value(asset_type, &args);
    let req = AssetRequest {
        asset_type: asset_type.to_string(),
        args: Some(args),
    };
    create_asset_def(&req)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string()))?;

    Ok(serde_json::json!({
        "type": asset_type,
        "args": args_with_id(resolved_args, name),
    }))
}

// The args JSON written into a .jsonl file for a validated add: the supplied
// args merged over the type's defaults (as `create_asset_def` resolves them)
// and normalized through the typed schema. The def's baked bytes are postcard
// and cannot round-trip to JSON.
fn normalized_args_value(asset_type: &str, args: &serde_json::Value) -> serde_json::Value {
    let empty = || serde_json::Value::Object(serde_json::Map::default());
    let Some(ct) = RegisteredType::parse(asset_type) else {
        return empty();
    };
    let mut merged = ct.registration().default_args.unwrap_or_else(empty);
    if let (serde_json::Value::Object(base), serde_json::Value::Object(supplied)) =
        (&mut merged, args)
    {
        for (k, v) in supplied {
            base.insert(k.clone(), v.clone());
        }
    }
    ct.normalized_args(&merged).unwrap_or_else(|_| empty())
}

// Build an entry for a build-time (BuildOnly) import asset that expands from
// a source file (SceneImport, StoryImport). Such an asset can't go through
// `validated_entry` / `create_asset_def` (which only build External
// components); materialize its default args from the registration and set the
// source path.
fn import_entry(asset_type: &str, name: &str, source: &str) -> std::io::Result<serde_json::Value> {
    let reg = RegisteredType::parse(asset_type)
        .ok_or_else(|| std::io::Error::other(format!("{asset_type} asset type is unavailable")))?
        .registration();
    let mut args = reg
        .default_args
        .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::default()));
    if let serde_json::Value::Object(map) = &mut args {
        map.insert(
            "source".to_string(),
            serde_json::Value::String(source.to_string()),
        );
    }
    Ok(serde_json::json!({
        "type": asset_type,
        "args": args_with_id(args, name),
    }))
}

// Resolve a file path into its asset entries by extension, reading it against
// the working directory.
#[cfg(test)]
fn entry_from_path(path_str: &str) -> std::io::Result<Vec<serde_json::Value>> {
    entry_from_path_in(Path::new(""), path_str)
}

// [`entry_from_path`] with a relative `path_str` read against `root`. The
// entries keep `path_str` as written, so they resolve against the project's
// folder the way every authored path does.
pub(crate) fn entry_from_path_in(
    root: &Path,
    path_str: &str,
) -> std::io::Result<Vec<serde_json::Value>> {
    let path = Path::new(path_str);
    // Where the file is read from; the entries name `path_str`.
    let disk = root.join(path);

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map_or_default(str::to_lowercase);

    // stem without extension, dots replaced with underscores (shared with
    // companion injection so a generated default asset is named identically)
    let stem = concinnity_cook::authoring::world::asset_name_from_path(path_str);

    // full filename with dots replaced with underscores (used for most types)
    let base_name = if ext == "json" {
        stem.clone()
    } else {
        path.file_name()
            .and_then(|s| s.to_str())
            .map_or_else(|| path_str.to_string(), |s| s.replace('.', "_"))
    };

    if ext == "json" {
        return entry_from_json_file(&disk, &base_name).map(|e| vec![e]);
    }

    match ext.as_str() {
        // A shader source: a distance field (defines `map`) becomes an
        // SdfVolume, any other file a Shader whose surface hook it defines.
        "hlsl" => {
            let source = read_source_file(&disk)?;
            shader_entry(&stem, path_str, &source)
        }

        // Fonts: stem only, no extension suffix needed, font names won't conflict with shaders
        "ttf" | "otf" => Ok(vec![validated_entry(
            &stem,
            "Font",
            serde_json::json!({ "path": path_str }),
        )?]),

        // LLM weights
        "gguf" => Ok(vec![validated_entry(
            &base_name,
            "LLM",
            serde_json::json!({ "lib_path": "", "model_path": path_str }),
        )?]),

        // Audio files: an AudioClip whose payload is compiled (and decode-
        // validated) at build. Played through an AudioEmitter (positional) or
        // an AudioCue (view-triggered). Stem only, like fonts, so emitter and
        // cue declarations read naturally.
        "ogg" | "wav" | "mp3" | "flac" => Ok(vec![validated_entry(
            &stem,
            "AudioClip",
            serde_json::json!({ "source": path_str }),
        )?]),

        // Radiance HDR: an EnvironmentMap, whose build convolves the
        // equirectangular source into the irradiance + prefiltered radiance
        // cubemaps that light the scene and the background behind it. Stem
        // only, like fonts and audio.
        "hdr" => Ok(vec![environment_map_entry(&stem, path_str)?]),

        // KTX2: a GPU-ready compressed texture. Becomes a Texture asset whose
        // source the build compiles into a block-compressed payload (BCn / Basis
        // transcode), unlike the raw File assets below.
        "ktx2" => Ok(vec![validated_entry(
            &base_name,
            "Texture",
            serde_json::json!({ "source": path_str }),
        )?]),

        // File-backed assets: path is stored as-is; build compiles the blob
        "obj" | "mtl" | "png" | "jpg" | "jpeg" | "bmp" | "tga" | "gif" => {
            Ok(vec![validated_entry(
                &base_name,
                "File",
                serde_json::json!({ "path": path_str, "kind": ext.as_str() }),
            )?])
        }

        // Another asset file joins the world where its lines are inlined.
        "jsonl" => Ok(vec![include_entry(&disk, path_str)?]),

        // Text files become a centered TextLabel, which renders on its own.
        "txt" => Ok(vec![text_label_entry(&stem, &disk)?]),

        // Markdown: a file opening with a frontmatter fence is a story and
        // becomes one StoryImport line the build expands into its UI assets;
        // plain Markdown is treated as text, same as `.txt`.
        "md" => {
            if md_has_frontmatter(&disk)? {
                Ok(vec![import_entry("StoryImport", &stem, path_str)?])
            } else {
                Ok(vec![text_label_entry(&stem, &disk)?])
            }
        }

        // 3D scene files: one SceneImport line, unless a `.glb` is a panorama sphere,
        // which becomes an environment instead.
        "glb" | "gltf" => Ok(vec![scene_or_panorama_entry(&stem, path_str, &disk)?]),
        "fbx" => Ok(vec![import_entry("SceneImport", &stem, path_str)?]),

        other => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "unknown extension '.{other}'; pass a type name instead \
                 (e.g. `cn add Logger`) or edit the file directly"
            ),
        )),
    }
}

// A `.glb` / `.gltf` becomes an EnvironmentMap when it is a panorama sphere
// (see `concinnity_cook::import::panorama`) and scene geometry otherwise. The choice
// is logged because the same extension lands two different asset types.
fn scene_or_panorama_entry(
    stem: &str,
    path_str: &str,
    disk: &Path,
) -> std::io::Result<serde_json::Value> {
    if concinnity_cook::import::panorama::file_is_panorama_sphere(disk) {
        tracing::info!(
            "'{}' is a panorama sphere: importing it as an EnvironmentMap (sky \
             and image-based lighting) rather than scene geometry",
            path_str
        );
        return environment_map_entry(stem, path_str);
    }
    import_entry("SceneImport", stem, path_str)
}

fn environment_map_entry(stem: &str, path_str: &str) -> std::io::Result<serde_json::Value> {
    validated_entry(
        stem,
        "EnvironmentMap",
        serde_json::json!({ "source": path_str }),
    )
}

// One entry from a shader source: an SdfVolume named "{stem}_volume" when the
// file defines a distance field, else a fragment-only Shader named
// "{stem}_shader". A Shader's optional vertex file is declared by hand.
fn shader_entry(
    stem: &str,
    path_str: &str,
    source: &str,
) -> std::io::Result<Vec<serde_json::Value>> {
    if defines_distance_field(source) {
        return Ok(vec![validated_entry(
            &format!("{stem}_volume"),
            "SdfVolume",
            serde_json::json!({ "fragment_shader": path_str }),
        )?]);
    }
    Ok(vec![validated_entry(
        &format!("{stem}_shader"),
        "Shader",
        serde_json::json!({ "fragment": path_str }),
    )?])
}

// Whether a shader source is an SdfVolume's distance field: it defines `map`,
// which a surface Shader never does.
pub(crate) fn defines_distance_field(source: &str) -> bool {
    source.lines().any(|l| {
        let t = l.trim_start();
        t.starts_with("float map(") || t.starts_with("float map (")
    })
}

// The error an `Include` that made a world fail `errors` returns, naming each.
fn include_broke(errors: &[concinnity_cook::Diagnostic]) -> std::io::Error {
    let named: Vec<String> = errors.iter().map(ToString::to_string).collect();
    std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        format!(
            "including it would make the application fail check, so it was taken back:\n{}",
            named.join("\n")
        ),
    )
}

// Whether `entry` is an `AppConfig`, which makes its file an application.
fn is_app_config(entry: &serde_json::Value) -> bool {
    entry_type_name(entry) == Some("AppConfig")
}

// Whether `entry` is an `Include` line.
fn is_include(entry: &serde_json::Value) -> bool {
    entry_type_name(entry) == Some(INCLUDE)
}

// The path an `Include` line names, if `entry` is one.
fn included_path(entry: &serde_json::Value) -> Option<&str> {
    is_include(entry)
        .then(|| entry.get("args")?.get("path")?.as_str())
        .flatten()
}

// Refuse `target` when it is the world file itself, which cannot include
// itself.
fn refuse_self_include(root: &Path, world_path: &Path, target: &str) -> std::io::Result<()> {
    if target.to_ascii_lowercase().ends_with(".jsonl") && same_file(&root.join(target), world_path)
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{target} is the application's own file; edit it directly"),
        ));
    }
    Ok(())
}

// A `.jsonl` file as an `Include` line, once every line of it parses and it
// declares no `AppConfig`, which would make a second application.
fn include_entry(disk: &Path, path_str: &str) -> std::io::Result<serde_json::Value> {
    let content = read_source_file(disk)?;
    let entries = parse_world_jsonl(&content).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{path_str} is not an asset file:\n{e}"),
        )
    })?;
    if entries.iter().any(is_app_config) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "{path_str} declares an AppConfig, so it is an application of its own; \
                 an application can include another file's assets, not another application"
            ),
        ));
    }
    Ok(serde_json::json!({ "type": INCLUDE, "args": { "path": path_str } }))
}

fn read_source_file(path: &Path) -> std::io::Result<String> {
    std::fs::read_to_string(path).map_err(|e| unreadable(path, &e))
}

// A read of `path` that failed with `e`, naming the file.
fn unreadable(path: &Path, e: &std::io::Error) -> std::io::Error {
    std::io::Error::new(
        e.kind(),
        format!("could not read '{}': {e}", path.display()),
    )
}

// Cap text-label contents at a size that makes sense for a HUD overlay. A
// TextLabel isn't a document viewer; multi-MB drops would silently bloat
// the .jsonl file and the per-frame layout pass.
const TEXT_LABEL_MAX_BYTES: usize = 64 * 1024;

// Read a `.txt` / `.md` file for TextLabel `content`, without its trailing
// newline. Files over `TEXT_LABEL_MAX_BYTES` are rejected, not truncated.
fn read_text_content(path: &Path) -> std::io::Result<String> {
    let metadata = std::fs::metadata(path).map_err(|e| unreadable(path, &e))?;
    if usize::saturating_from(metadata.len()) > TEXT_LABEL_MAX_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "'{}' is {} bytes; TextLabel content is capped at {} bytes: \
                 trim the file or add it as a `File` asset via an inline entry instead",
                path.display(),
                metadata.len(),
                TEXT_LABEL_MAX_BYTES
            ),
        ));
    }
    let mut content = std::fs::read_to_string(path).map_err(|e| unreadable(path, &e))?;
    if content.ends_with('\n') {
        content.pop();
        if content.ends_with('\r') {
            content.pop();
        }
    }
    Ok(content)
}

fn text_label_entry(name: &str, path: &Path) -> std::io::Result<serde_json::Value> {
    validated_entry(
        name,
        "TextLabel",
        serde_json::json!({
            "content": read_text_content(path)?,
            "centered": true,
        }),
    )
}

// A Markdown story opens with a `---` frontmatter fence on its first line.
// Detection reads only that line, so the TextLabel size cap never applies to
// a story file.
fn md_has_frontmatter(path: &Path) -> std::io::Result<bool> {
    use std::io::BufRead;
    let file = std::fs::File::open(path).map_err(|e| unreadable(path, &e))?;
    let mut first = String::new();
    std::io::BufReader::new(file).read_line(&mut first)?;
    Ok(first.trim_start_matches('\u{feff}').trim_end() == "---")
}

fn entry_from_json_file(path: &Path, stem_name: &str) -> std::io::Result<serde_json::Value> {
    let content = std::fs::read_to_string(path).map_err(|e| {
        std::io::Error::new(
            e.kind(),
            format!("could not read '{}': {}", path.display(), e),
        )
    })?;
    let json = parse_entry(content.trim()).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("could not parse '{}': {}", path.display(), e),
        )
    })?;
    let asset_type = entry_type_name(&json).unwrap_or_default();
    refuse_build_config(asset_type)?;

    let (id, args) = split_entry(&json, &path.display().to_string())?;
    validated_entry(id.as_deref().unwrap_or(stem_name), asset_type, args)
}

fn entry_from_inline_json(raw: &str) -> std::io::Result<serde_json::Value> {
    let json = parse_entry(raw.trim()).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("could not parse inline entry: {e}"),
        )
    })?;
    let asset_type = entry_type_name(&json).unwrap_or_default();
    refuse_build_config(asset_type)?;

    let (id, args) = split_entry(&json, "inline entry")?;

    let req = AssetRequest {
        asset_type: asset_type.to_string(),
        args: Some(args.clone()),
    };
    create_asset_def(&req)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string()))?;
    let mut entry = serde_json::json!({
        "type": asset_type,
        "args": normalized_args_value(asset_type, &args),
    });
    if let Some(id) = id {
        set_entry_id(&mut entry, &id);
    }
    Ok(entry)
}

fn refuse_build_config(asset_type: &str) -> std::io::Result<()> {
    if asset_type.to_lowercase().replace('_', "") == "buildconfig" {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "BuildConfig cannot be added via `cn add`; edit the file directly",
        ));
    }
    Ok(())
}

// A JSON entry's `$id` (when it declares one) and its args without it, after
// the same structural checks a world line gets. `source` names the entry in an
// error.
fn split_entry(
    json: &serde_json::Value,
    source: &str,
) -> std::io::Result<(Option<String>, serde_json::Value)> {
    let errors = entry_errors(json);
    if !errors.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{source}: {}", errors.join("; ")),
        ));
    }
    let mut entry = json.clone();
    let id = take_entry_id(&mut entry);
    let args = entry
        .get("args")
        .filter(|a| !a.is_null())
        .cloned()
        .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::default()));
    Ok((id, args))
}

// Resolve an add target -- a file path, a known asset type name, or inline
// JSON -- into its world entries.
#[cfg(test)]
fn resolve_add_target(target: &str) -> std::io::Result<Vec<serde_json::Value>> {
    resolve_add_target_in(Path::new(""), target)
}

// [`resolve_add_target`] with a file path read against `root`.
fn resolve_add_target_in(root: &Path, target: &str) -> std::io::Result<Vec<serde_json::Value>> {
    if is_path_like(target) {
        // A missing file fails here, before it is written into the world.
        if !root.join(target).is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("no such file: '{target}'"),
            ));
        }
        return entry_from_path_in(root, target);
    }

    if RegisteredType::parse(target).is_some() {
        return entry_from_type_name(target).map(|e| vec![e]);
    }

    let as_path = root.join(target);
    if as_path.is_file() {
        let name = as_path
            .file_name()
            .and_then(|s| s.to_str())
            .map_or_else(|| target.to_string(), |s| s.replace('.', "_"));
        return entry_from_json_file(&as_path, &name).map(|e| vec![e]);
    }

    if target.trim_start().starts_with('[') {
        return entry_from_inline_json(target).map(|e| vec![e]);
    }

    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!(
            "could not resolve '{target}' as any of:\n  \
             - a file path (no such file found)\n  \
             - a known asset type (use `cn list` to see available types)\n  \
             - an inline entry, a line such as '[\"Window\", {{}}]'"
        ),
    ))
}

fn entry_from_type_name(type_str: &str) -> std::io::Result<serde_json::Value> {
    refuse_build_config(type_str)?;

    let req = AssetRequest {
        asset_type: type_str.to_string(),
        args: None,
    };
    create_asset_def(&req)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string()))?;
    let args = normalized_args_value(
        type_str,
        &serde_json::Value::Object(serde_json::Map::default()),
    );

    Ok(serde_json::json!({ "type": type_str, "args": args }))
}

#[cfg(test)]
mod tests {
    use super::*;

    // shader_entry

    #[test]
    fn a_surface_file_becomes_a_fragment_only_shader() {
        let entries = shader_entry(
            "water",
            "shaders/water.hlsl",
            "float4 shade(VertexOut v, GpuObjectData od) { return 1.0; }",
        )
        .unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["args"]["$id"], "water_shader");
        assert_eq!(entries[0]["type"], "Shader");
        assert_eq!(entries[0]["args"]["fragment"], "shaders/water.hlsl");
        assert!(
            entries[0]["args"]
                .get("vertex")
                .is_none_or(serde_json::Value::is_null)
        );
    }

    // An `.hlsl` file dispatches on what it defines: a distance field becomes
    // an SdfVolume.
    #[test]
    fn an_hlsl_distance_field_resolves_to_an_sdf_volume() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("blob.hlsl");
        std::fs::write(
            &path,
            "float map(float3 p, SdfParams q, float t) { return 1.0; }",
        )
        .unwrap();
        let entries = entry_from_path(&path.to_string_lossy()).unwrap();
        assert_eq!(entries[0]["type"], "SdfVolume");
        assert_eq!(entries[0]["args"]["$id"], "blob_volume");
    }

    #[test]
    fn a_distance_field_becomes_an_sdf_volume() {
        let src = "float map(float3 p, SdfParams q, float t) { return 1.0; }";
        assert!(defines_distance_field(src));
        assert!(defines_distance_field(
            "  float map (float3 p, SdfParams q, float t)"
        ));
        assert!(!defines_distance_field(
            "float4 shade(VertexOut v, GpuObjectData od)"
        ));
        let entries = shader_entry("blob", "shaders/blob.hlsl", src).unwrap();
        assert_eq!(entries[0]["args"]["$id"], "blob_volume");
        assert_eq!(entries[0]["type"], "SdfVolume");
        assert_eq!(entries[0]["args"]["fragment_shader"], "shaders/blob.hlsl");
    }

    // font stem naming

    #[test]
    fn font_name_uses_stem_only() {
        let path = Path::new("fonts/JetBrainsMono-Regular.ttf");
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map_or_default(|s| s.replace('.', "_"));
        // stem should not include the .ttf extension
        assert_eq!(stem, "JetBrainsMono-Regular");
        assert!(!stem.contains("ttf"));
    }

    // unknown extension

    #[test]
    fn unknown_extension_errors() {
        // Use a path that won't exist on disk so it goes through entry_from_path
        let result = entry_from_path("assets/shader.xyz");
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(msg.contains(".xyz"));
    }

    // is_scene_target

    #[test]
    fn only_scene_files_are_scene_targets() {
        for target in ["models/scene.glb", "scene.GLB", "scene.gltf", "scene.fbx"] {
            assert!(is_scene_target(target), "{target}");
        }
        for target in ["notes.txt", "Logger", "font.ttf"] {
            assert!(!is_scene_target(target), "{target}");
        }
    }

    // jsonl_has_renderer_trigger

    #[test]
    fn renderer_trigger_matches_text_label() {
        let jsonl = r#"["TextLabel",{"$id":"lbl"}]"#;
        assert!(jsonl_has_renderer_trigger(jsonl));
    }

    // A Prop is something to draw, so the world renders and no scaffold is
    // needed.
    #[test]
    fn renderer_trigger_matches_prop() {
        let jsonl = r#"["Prop",{"$id":"crate"}]"#;
        assert!(jsonl_has_renderer_trigger(jsonl));
    }

    // Declaring a window is itself a statement that the world is meant to be
    // seen, so it needs no scaffold either.
    #[test]
    fn renderer_trigger_matches_window() {
        let jsonl = r#"["Window",{"$id":"win"}]"#;
        assert!(jsonl_has_renderer_trigger(jsonl));
    }

    // A simulation-only world draws nothing, so it does need the scaffold.
    #[test]
    fn renderer_trigger_ignores_a_world_that_draws_nothing() {
        let jsonl = r#"["PhysicsConfig",{"$id":"phys"}]"#;
        assert!(!jsonl_has_renderer_trigger(jsonl));
    }

    #[test]
    fn renderer_trigger_absent_for_render_data_only_world() {
        // Exactly the shape that produced the no-window bug: textures /
        // materials / meshes / models / camera but no renderer-trigger.
        let jsonl = concat!(
            r#"["Texture",{"$id":"tex"}]"#,
            "\n",
            r#"["Material",{"$id":"mat"}]"#,
            "\n",
            r#"["Mesh",{"$id":"mesh"}]"#,
            "\n",
            r#"["Model",{"$id":"model"}]"#,
            "\n",
            r#"["Camera3D",{"$id":"cam"}]"#,
            "\n",
        );
        assert!(!jsonl_has_renderer_trigger(jsonl));
    }

    #[test]
    fn renderer_trigger_skips_malformed_lines() {
        let jsonl = concat!("garbage line\n", r#"["Texture",{"$id":"tex"}]"#, "\n",);
        assert!(!jsonl_has_renderer_trigger(jsonl));
    }

    #[test]
    fn renderer_trigger_handles_empty_jsonl() {
        assert!(!jsonl_has_renderer_trigger(""));
    }

    // scaffold_to_inject

    #[test]
    fn scaffold_to_inject_writes_nothing_without_a_template() {
        // Existing world with renderer-less assets + a .glb target: the
        // renderer stack is injected at build time, so no lines are written.
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("world.jsonl");
        std::fs::write(
            &world,
            concat!(
                r#"["Texture",{"$id":"tex"}]"#,
                "\n",
                r#"["Camera3D",{"$id":"cam"}]"#,
                "\n",
            ),
        )
        .unwrap();

        let scaffold = scaffold_to_inject(&world, &["scene.glb"], None).unwrap();
        assert!(scaffold.is_empty());
    }

    #[test]
    fn scaffold_to_inject_returns_empty_when_world_has_a_window() {
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("world.jsonl");
        std::fs::write(&world, r#"["Window",{"$id":"gfx"}]"#).unwrap();

        let scaffold = scaffold_to_inject(&world, &["scene.glb"], None).unwrap();
        assert!(scaffold.is_empty());
    }

    #[test]
    fn scaffold_to_inject_allows_missing_world_with_glb() {
        // No file present, target is `.glb`: the caller is expected to create
        // the file; the renderer stack comes from build-time injection, so no
        // template entries are needed.
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("world.jsonl");

        let scaffold = scaffold_to_inject(&world, &["scene.glb"], None).unwrap();
        assert!(scaffold.is_empty());
    }

    #[test]
    fn scaffold_to_inject_returns_empty_for_non_scene_target_into_existing_world() {
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("world.jsonl");
        std::fs::write(&world, "").unwrap();

        // Non-scene target shouldn't trigger scaffolding even when the world
        // has no renderer: we don't try to guess intent for shaders/fonts.
        let scaffold = scaffold_to_inject(&world, &["Logger"], None).unwrap();
        assert!(scaffold.is_empty());
    }

    // template dispatch

    #[test]
    fn scaffold_to_inject_uses_named_template() {
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("world.jsonl");

        let name = concinnity_cook::authoring::template::TEMPLATES[0].name;
        let scaffold = scaffold_to_inject(&world, &["scene.glb"], Some(name))
            .expect("a named template should apply for a renderer-less glb add");
        let expected = concinnity_cook::authoring::template::by_name(name)
            .unwrap()
            .assets()
            .len();
        assert_eq!(scaffold.len(), expected, "expected the template's entries");
        assert!(!scaffold.is_empty());
    }

    // Every entry of every engine-owned template validates as a real, buildable
    // asset with its declared args. This is the typed round-trip the templates
    // crate (pure data) cannot do itself: it guards against a template naming a
    // type that doesn't exist or shipping args the asset rejects, and against the
    // spec builders drifting from the real asset schemas.
    #[test]
    fn every_template_entry_validates_as_a_real_asset() {
        crate::test_support::own_process();
        for t in concinnity_cook::authoring::template::TEMPLATES {
            let entries = crate::authoring::template_spec::world_template_entries(t);
            assert!(!entries.is_empty(), "template '{}' is empty", t.name);
            for entry in entries {
                let ty = entry["type"].as_str().expect("entry has a type");
                let name = entry["args"]["$id"].as_str().expect("entry has a name");
                let args = entry
                    .get("args")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                concinnity_cook::validate_asset(ty, name, &args).unwrap_or_else(|e| {
                    panic!(
                        "template '{}' entry '{name}' ({ty}) failed to validate: {e}",
                        t.name
                    )
                });
            }
        }
    }

    #[test]
    fn scaffold_to_inject_errors_on_unknown_template() {
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("world.jsonl");

        let err = scaffold_to_inject(&world, &["scene.glb"], Some("nope"))
            .expect_err("unknown template name must surface as InvalidInput");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(
            err.to_string().contains("nope"),
            "error should name the bad template: {err}"
        );
    }

    #[test]
    fn scaffold_to_inject_rejects_unknown_template_even_when_no_scaffold_would_fire() {
        // An unknown template name is a typo, full stop. We don't want the
        // user to silently get nothing when they intended to ask for a
        // template.
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("world.jsonl");
        // Existing world with a renderer trigger: scaffolding wouldn't fire.
        std::fs::write(&world, r#"["Window",{"$id":"gfx"}]"#).unwrap();

        let err = scaffold_to_inject(&world, &["scene.glb"], Some("nope"))
            .expect_err("unknown template should fail fast regardless of scaffold path");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    // text-file targets

    #[test]
    fn text_file_becomes_text_label_with_content() {
        let dir = concinnity_testing::TempTree::new();
        let path = dir.join("greeting.txt");
        std::fs::write(&path, "Hello, world!").unwrap();

        let entries = entry_from_path(path.to_str().unwrap()).unwrap();
        assert_eq!(entries.len(), 1);
        let entry = &entries[0];
        assert_eq!(entry["type"], "TextLabel");
        assert_eq!(entry["args"]["$id"], "greeting");
        assert_eq!(entry["args"]["content"], "Hello, world!");
        // Short labels render centered by default.
        assert_eq!(entry["args"]["centered"], serde_json::json!(true));
    }

    #[test]
    fn text_file_strips_single_trailing_newline() {
        let dir = concinnity_testing::TempTree::new();
        let lf = dir.join("lf.txt");
        std::fs::write(&lf, "line one\nline two\n").unwrap();
        let crlf = dir.join("crlf.md");
        std::fs::write(&crlf, "line one\r\nline two\r\n").unwrap();

        let lf_entry = &entry_from_path(lf.to_str().unwrap()).unwrap()[0];
        assert_eq!(lf_entry["args"]["content"], "line one\nline two");
        let crlf_entry = &entry_from_path(crlf.to_str().unwrap()).unwrap()[0];
        assert_eq!(crlf_entry["args"]["content"], "line one\r\nline two");
    }

    #[test]
    fn audio_file_becomes_audio_clip() {
        let dir = concinnity_testing::TempTree::new();
        let path = dir.join("door_creak.wav");
        std::fs::write(&path, b"not-really-audio").unwrap();

        let entries = entry_from_path(path.to_str().unwrap()).unwrap();
        assert_eq!(entries.len(), 1);
        let entry = &entries[0];
        assert_eq!(entry["type"], "AudioClip");
        assert_eq!(entry["args"]["$id"], "door_creak");
        assert_eq!(entry["args"]["source"], path.to_str().unwrap());
    }

    #[test]
    fn hdr_file_becomes_an_environment_map() {
        let dir = concinnity_testing::TempTree::new();
        let path = dir.join("san_giuseppe_4k.hdr");
        std::fs::write(&path, b"not-really-radiance").unwrap();

        let entries = entry_from_path(path.to_str().unwrap()).unwrap();
        assert_eq!(entries.len(), 1);
        let entry = &entries[0];
        assert_eq!(entry["type"], "EnvironmentMap");
        assert_eq!(entry["args"]["$id"], "san_giuseppe_4k");
        assert_eq!(entry["args"]["source"], path.to_str().unwrap());
        // `source` and `generator` are mutually exclusive: the file source wins,
        // so the schema default leaves `generator` blank.
        assert_eq!(entry["args"]["generator"], "");
        // Registration defaults are materialized alongside the source.
        assert_eq!(entry["args"]["prefilter_face_size"], serde_json::json!(512));
    }

    // The entry a `.hdr` add produces is one the cook accepts.
    #[test]
    fn an_hdr_entry_validates_against_the_environment_map_schema() {
        crate::test_support::own_process();
        let dir = concinnity_testing::TempTree::new();
        let path = dir.join("studio.hdr");
        std::fs::write(&path, b"radiance").unwrap();

        let entry = entry_from_path(path.to_str().unwrap()).unwrap().remove(0);
        concinnity_cook::validate_asset("EnvironmentMap", "studio", &entry["args"])
            .expect("a `.hdr` add must produce a cookable EnvironmentMap");
    }

    // try_retarget_environment_map

    // A world binds one lighting environment, so a second `.hdr` retargets the
    // existing map rather than appending one the runtime would ignore. Only the
    // source changes; the tuning the user set survives.
    #[test]
    fn try_retarget_environment_map_repoints_the_existing_map() {
        let mut assets = vec![serde_json::json!({
            "type": "EnvironmentMap",
            "args": {
                "$id": "env_sky",
                "source": "assets/hdri/old.hdr",
                "generator": "",
                "prefilter_face_size": 1024,
                "prefilter_clamp": 4.0,
            }
        })];
        let entries = vec![serde_json::json!({
            "type": "EnvironmentMap",
            "args": {"$id": "studio", "source": "assets/hdri/studio.hdr", "generator": ""}
        })];

        let out = try_retarget_environment_map(&mut assets, &entries);
        assert_eq!(
            out,
            Some(("env_sky".to_string(), "assets/hdri/studio.hdr".to_string()))
        );
        assert_eq!(assets.len(), 1, "no second map appended");
        let args = assets[0]["args"].as_object().unwrap();
        assert_eq!(args["source"], "assets/hdri/studio.hdr");
        // Hand-tuned knobs survive the retarget.
        assert_eq!(args["prefilter_face_size"], 1024);
        assert_eq!(args["prefilter_clamp"], 4.0);
        // The name is untouched, so anything referring to it still resolves.
        assert_eq!(assets[0]["args"]["$id"], "env_sky");
    }

    // Retargeting a procedural map clears its generator: the two are mutually
    // exclusive and the cook rejects an entry carrying both.
    #[test]
    fn try_retarget_environment_map_clears_a_generator() {
        let mut assets = vec![serde_json::json!({
            "type": "EnvironmentMap",
            "args": {"$id": "env", "source": "", "generator": "sky"}
        })];
        let entries = vec![serde_json::json!({
            "type": "EnvironmentMap",
            "args": {"$id": "dusk", "source": "dusk.hdr", "generator": ""}
        })];

        assert!(try_retarget_environment_map(&mut assets, &entries).is_some());
        let args = assets[0]["args"].as_object().unwrap();
        assert_eq!(args["source"], "dusk.hdr");
        assert_eq!(args["generator"], "");
    }

    // The first map is the one the runtime binds, so it is the one retargeted.
    #[test]
    fn try_retarget_environment_map_takes_the_first_of_several() {
        let mut assets = vec![
            serde_json::json!({"type": "EnvironmentMap", "args": {"$id": "a", "source": "a.hdr"}}),
            serde_json::json!({"type": "EnvironmentMap", "args": {"$id": "b", "source": "b.hdr"}}),
        ];
        let entries = vec![
            serde_json::json!({"type": "EnvironmentMap", "args": {"$id": "c", "source": "c.hdr"}}),
        ];

        let (name, _) = try_retarget_environment_map(&mut assets, &entries).unwrap();
        assert_eq!(name, "a");
        assert_eq!(assets[0]["args"]["source"], "c.hdr");
        assert_eq!(
            assets[1]["args"]["source"], "b.hdr",
            "the rest are untouched"
        );
    }

    // No existing map: the caller falls through to the normal append.
    #[test]
    fn try_retarget_environment_map_skips_a_world_without_one() {
        let mut assets = vec![serde_json::json!({
            "type": "PointLight", "args": {"$id": "lamp"}
        })];
        let entries = vec![
            serde_json::json!({"type": "EnvironmentMap", "args": {"$id": "env", "source": "e.hdr"}}),
        ];
        assert!(try_retarget_environment_map(&mut assets, &entries).is_none());
    }

    #[test]
    fn try_retarget_environment_map_skips_other_types() {
        let mut assets = vec![serde_json::json!({
            "type": "EnvironmentMap", "args": {"$id": "env", "source": "e.hdr"}
        })];
        let entries =
            vec![serde_json::json!({"type": "Font", "args": {"$id": "face", "path": "face.ttf"}})];
        assert!(try_retarget_environment_map(&mut assets, &entries).is_none());
        assert_eq!(assets[0]["args"]["source"], "e.hdr");
    }

    // A fan-out target (a scene, a multi-stage shader) must never retarget.
    #[test]
    fn try_retarget_environment_map_skips_multi_entry() {
        let mut assets = vec![serde_json::json!({
            "type": "EnvironmentMap", "args": {"$id": "env", "source": "e.hdr"}
        })];
        let entries = vec![
            serde_json::json!({"type": "EnvironmentMap", "args": {"$id": "a", "source": "a.hdr"}}),
            serde_json::json!({"type": "EnvironmentMap", "args": {"$id": "b", "source": "b.hdr"}}),
        ];
        assert!(try_retarget_environment_map(&mut assets, &entries).is_none());
    }

    #[test]
    fn markdown_with_frontmatter_becomes_story_import() {
        let dir = concinnity_testing::TempTree::new();
        let path = dir.join("crossroads.md");
        std::fs::write(&path, "---\ntitle: T\n---\n\n# a\n\nhi\n").unwrap();

        let entries = entry_from_path(path.to_str().unwrap()).unwrap();
        assert_eq!(entries.len(), 1);
        let entry = &entries[0];
        assert_eq!(entry["type"], "StoryImport");
        assert_eq!(entry["args"]["$id"], "crossroads");
        assert_eq!(entry["args"]["source"], path.to_str().unwrap());
        // Registration defaults are materialized alongside the source.
        assert_eq!(entry["args"]["title_screen"], serde_json::json!(true));
    }

    #[test]
    fn markdown_without_frontmatter_stays_a_text_label() {
        let dir = concinnity_testing::TempTree::new();
        let path = dir.join("notes.md");
        std::fs::write(&path, "# Notes\n\nplain markdown\n").unwrap();

        let entries = entry_from_path(path.to_str().unwrap()).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["type"], "TextLabel");
    }

    #[test]
    fn text_file_over_size_cap_errors() {
        let dir = concinnity_testing::TempTree::new();
        let path = dir.join("huge.txt");
        let blob = "a".repeat(TEXT_LABEL_MAX_BYTES + 1);
        std::fs::write(&path, blob).unwrap();

        let err = entry_from_path(path.to_str().unwrap())
            .expect_err("oversized text file must fail rather than silently truncate");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("capped"));
    }

    #[test]
    fn scaffold_to_inject_empty_for_renderer_less_world_with_text_target() {
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("world.jsonl");
        std::fs::write(&world, r#"["Texture",{"$id":"tex"}]"#).unwrap();

        let scaffold = scaffold_to_inject(&world, &["notes.md"], None).unwrap();
        assert!(
            scaffold.is_empty(),
            "text target never injects GLB scaffold"
        );
    }

    // try_refresh_text_label

    #[test]
    fn try_refresh_text_label_updates_content_in_place() {
        // Existing TextLabel was hand-edited: y, color, scale, centered all
        // diverged from defaults. A refresh should touch only `content`.
        let mut assets = vec![serde_json::json!({
            "type": "TextLabel",
            "args": {
                "$id": "greeting",
                "content": "Old text",
                "font": "Questrial-Regular",
                "x": 10.0,
                "y": 200.0,
                "color": [0.2, 0.8, 0.4],
                "scale": 1.5,
                "centered": false,
                "background": [0.0, 0.0, 0.0, 0.0],
                "padding": 0.0,
                "visible": true,
                "screen": null,
            }
        })];
        let entries = vec![serde_json::json!({
            "type": "TextLabel",
            "args": {
                "$id": "greeting",
                "content": "New text",
                "centered": true,
            }
        })];

        let refreshed = try_refresh_text_label(&mut assets, &entries);
        assert_eq!(refreshed.as_deref(), Some("greeting"));
        let args = assets[0]["args"].as_object().unwrap();
        assert_eq!(args["content"], "New text");
        // Hand edits survive: only `content` was copied across.
        assert_eq!(args["y"], 200.0);
        assert_eq!(args["color"], serde_json::json!([0.2, 0.8, 0.4]));
        assert_eq!(args["scale"], 1.5);
        assert_eq!(args["centered"], false);
    }

    #[test]
    fn try_refresh_text_label_skips_non_textlabel_new_entry() {
        let mut assets = vec![serde_json::json!({
            "type": "TextLabel",
            "args": {"$id": "thing", "content": "old"}
        })];
        let entries = vec![serde_json::json!({
            "type": "Font",
            "args": {"$id": "thing", "path": "x.ttf"}
        })];
        assert!(try_refresh_text_label(&mut assets, &entries).is_none());
    }

    #[test]
    fn try_refresh_text_label_skips_when_existing_is_different_type() {
        let mut assets = vec![serde_json::json!({
            "type": "Font",
            "args": {"$id": "thing", "path": "x.ttf"}
        })];
        let entries = vec![serde_json::json!({
            "type": "TextLabel",
            "args": {"$id": "thing", "content": "hi"}
        })];
        // Same name, different existing type: refresh shouldn't fire; caller
        // falls through to the duplicate-name error.
        assert!(try_refresh_text_label(&mut assets, &entries).is_none());
    }

    #[test]
    fn try_refresh_text_label_skips_when_name_misses() {
        let mut assets = vec![serde_json::json!({
            "type": "TextLabel",
            "args": {"$id": "greeting", "content": "old"}
        })];
        let entries = vec![serde_json::json!({
            "type": "TextLabel",
            "args": {"$id": "caption", "content": "new"}
        })];
        assert!(try_refresh_text_label(&mut assets, &entries).is_none());
    }

    #[test]
    fn try_refresh_text_label_skips_multi_entry() {
        // A fan-out target (e.g. a metal shader producing vert+frag) must
        // never trigger the in-place refresh path.
        let mut assets = vec![serde_json::json!({
            "type": "TextLabel",
            "args": {"$id": "label", "content": "old"}
        })];
        let entries = vec![
            serde_json::json!({"type": "TextLabel", "args": {"$id": "label", "content": "new"}}),
            serde_json::json!({"type": "TextLabel", "args": {"$id": "other", "content": "other"}}),
        ];
        assert!(try_refresh_text_label(&mut assets, &entries).is_none());
    }

    #[test]
    fn scaffold_to_inject_rejects_template_with_text_target() {
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("world.jsonl");

        let name = concinnity_cook::authoring::template::TEMPLATES[0].name;
        let err = scaffold_to_inject(&world, &["notes.txt"], Some(name))
            .expect_err("--template should only apply to scene targets");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    // entry_from_inline_json

    #[test]
    fn inline_json_must_be_an_entry_line() {
        let err = entry_from_inline_json("[1, 2]").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(
            err.to_string().contains("type name, a string"),
            "got: {err}"
        );
    }

    // The object form an entry used to take is refused with the line form named.
    #[test]
    fn inline_json_refuses_the_object_form() {
        let err = entry_from_inline_json(r#"{"type":"Window","name":"main"}"#).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("[\"Type\", {args}]"), "got: {err}");
    }

    #[test]
    fn inline_json_rejects_malformed_text() {
        let err = entry_from_inline_json("{ nope").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    #[test]
    fn inline_json_rejects_build_config() {
        let err = entry_from_inline_json(r#"["BuildConfig"]"#).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        // The underscore spelling is caught by the same normalization.
        let err = entry_from_inline_json(r#"["build_config"]"#).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn inline_json_without_an_id_is_anonymous() {
        let entry = entry_from_inline_json(r#"["Window"]"#).unwrap();
        assert_eq!(entry_id(&entry), None);
        assert_eq!(entry["type"], "Window");
        // Default args are materialized as an object.
        assert!(entry["args"].is_object());
    }

    #[test]
    fn inline_json_keeps_an_explicit_id() {
        let entry = entry_from_inline_json(r#"["Window",{"$id":"main","title":"T"}]"#).unwrap();
        assert_eq!(entry["args"]["$id"], "main");
        assert_eq!(entry["args"]["title"], "T");
    }

    // The entry gets the checks a world line does, so a misspelled `$id` is
    // refused rather than added anonymous.
    #[test]
    fn inline_json_refuses_a_misspelled_id() {
        let err = entry_from_inline_json(r#"["Window",{"$ID":"main"}]"#).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("unknown key `$ID`"), "{err}");
    }

    // entry_from_type_name

    #[test]
    fn type_name_builds_an_anonymous_default_entry() {
        let entry = entry_from_type_name("Window").unwrap();
        assert_eq!(entry_id(&entry), None);
        assert_eq!(entry["type"], "Window");
        assert!(entry["args"].is_object());
    }

    #[test]
    fn type_name_rejects_build_config() {
        let err = entry_from_type_name("BuildConfig").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn type_name_rejects_an_unknown_type() {
        assert!(entry_from_type_name("NotARealAssetType").is_err());
    }

    // entry_from_json_file

    #[test]
    fn json_file_must_hold_an_entry_line() {
        let dir = concinnity_testing::TempTree::new();
        let path = dir.join("thing.json");
        std::fs::write(&path, r#"{"type":"Window","args":{"$id":"thing"}}"#).unwrap();

        let err = entry_from_json_file(&path, "thing").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("not an object"), "got: {err}");
    }

    #[test]
    fn json_file_rejects_build_config() {
        let dir = concinnity_testing::TempTree::new();
        let path = dir.join("cfg.json");
        std::fs::write(&path, r#"["BuildConfig"]"#).unwrap();

        let err = entry_from_json_file(&path, "cfg").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn json_file_uses_the_stem_when_unnamed() {
        let dir = concinnity_testing::TempTree::new();
        let path = dir.join("main_window.json");
        std::fs::write(&path, r#"["Window",{}]"#).unwrap();

        let entry = entry_from_json_file(&path, "main_window").unwrap();
        assert_eq!(entry["args"]["$id"], "main_window");
        assert_eq!(entry["type"], "Window");
    }

    #[test]
    fn json_file_keeps_its_declared_id_over_the_stem() {
        let dir = concinnity_testing::TempTree::new();
        let path = dir.join("main_window.json");
        std::fs::write(&path, r#"["Window",{"$id":"hud"}]"#).unwrap();

        let entry = entry_from_json_file(&path, "main_window").unwrap();
        assert_eq!(entry["args"]["$id"], "hud");
    }

    #[test]
    fn json_file_read_and_parse_failures_are_reported() {
        let dir = concinnity_testing::TempTree::new();
        // Missing file.
        let missing = dir.join("missing.json");
        assert!(entry_from_json_file(&missing, "missing").is_err());
        // Unparseable content.
        let junk = dir.join("junk.json");
        std::fs::write(&junk, "{ nope").unwrap();
        let err = entry_from_json_file(&junk, "junk").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    // resolve_add_target

    #[test]
    fn resolve_add_target_dispatches_type_names_and_inline_json() {
        let entries = resolve_add_target("Window").unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["type"], "Window");

        let entries = resolve_add_target(r#"["Window",{"$id":"main"}]"#).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["args"]["$id"], "main");
    }

    #[test]
    fn resolve_add_target_reports_an_unresolvable_target() {
        let err = resolve_add_target("DefinitelyNotAnAssetOrFile").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("could not resolve"), "got: {err}");
    }

    // import_entry

    #[test]
    fn import_entry_sets_the_source_on_registration_defaults() {
        let entry = import_entry("SceneImport", "bistro", "scenes/bistro.fbx").unwrap();
        assert_eq!(entry["args"]["$id"], "bistro");
        assert_eq!(entry["type"], "SceneImport");
        assert_eq!(entry["args"]["source"], "scenes/bistro.fbx");
    }

    #[test]
    fn import_entry_rejects_an_unknown_type() {
        assert!(import_entry("NotARealAssetType", "x", "x.glb").is_err());
    }

    // scene / panorama split
    //
    // Which side of the split a file lands on is
    // `concinnity_cook::import::panorama`'s call and is covered against real panorama
    // and multi-mesh fixtures there; these pin what each answer produces here.

    #[test]
    fn a_glb_that_is_not_a_panorama_imports_as_geometry() {
        let dir = concinnity_testing::TempTree::new();
        let path = dir.join("scene.glb");
        std::fs::write(&path, b"not a panorama").unwrap();

        let entries = entry_from_path(path.to_str().unwrap()).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["type"], "SceneImport");
        assert_eq!(entries[0]["args"]["source"], path.to_str().unwrap());
    }

    #[test]
    fn a_panorama_becomes_an_environment_map_naming_its_source() {
        let entry = environment_map_entry("galaxy", "assets/hdri/galaxy.glb").unwrap();
        assert_eq!(entry["args"]["$id"], "galaxy");
        assert_eq!(entry["type"], "EnvironmentMap");
        assert_eq!(entry["args"]["source"], "assets/hdri/galaxy.glb");
    }

    #[test]
    fn an_hdr_still_becomes_an_environment_map() {
        let dir = concinnity_testing::TempTree::new();
        let path = dir.join("studio.hdr");
        std::fs::write(&path, b"#?RADIANCE\n").unwrap();

        let entries = entry_from_path(path.to_str().unwrap()).unwrap();
        assert_eq!(entries[0]["type"], "EnvironmentMap");
    }

    #[test]
    fn an_fbx_never_takes_the_panorama_branch() {
        let entries = entry_from_path("scenes/bistro.fbx").unwrap();
        assert_eq!(entries[0]["type"], "SceneImport");
    }

    // ensure_world_file_exists

    #[test]
    fn ensure_world_file_exists_creates_parents_and_is_idempotent() {
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("nested").join("deeper").join("world.jsonl");

        ensure_world_file_exists(&world).unwrap();
        assert!(world.exists());
        assert_eq!(std::fs::read_to_string(&world).unwrap(), "");

        // A second call leaves the existing file alone.
        std::fs::write(&world, "content").unwrap();
        ensure_world_file_exists(&world).unwrap();
        assert_eq!(std::fs::read_to_string(&world).unwrap(), "content");
    }

    // add_to_path

    #[test]
    fn several_targets_land_in_one_edit_without_a_cook() {
        let dir = crate::test_support::in_temp_cwd();
        let world = dir.root().join("world.jsonl");
        std::fs::create_dir("assets").unwrap();
        std::fs::write("assets/notes.txt", "hello").unwrap();

        add_to_path(
            &world,
            None,
            &["assets/notes.txt", r#"["Window",{"$id":"main"}]"#],
            None,
        )
        .unwrap();

        let assets = dir.root().join("assets");
        let ids = concinnity_cook::authoring::world::known_names(
            &world,
            Some(&concinnity_host::store::source::Root::at(&assets)),
        )
        .unwrap();
        assert_eq!(ids, ["notes", "main"]);
        assert!(!dir.root().join("data").exists(), "add cooks nothing");
    }

    #[test]
    fn a_file_is_named_from_the_assets_folder_and_one_outside_is_refused() {
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("project/world.jsonl");
        dir.write("project/assets/notes.txt", "hello");
        dir.write("project/assets/kits/more.txt", "hello");
        dir.write("project/README.txt", "hello");
        dir.write("notes.txt", "hello");
        let root = dir.join("project");

        for outside in ["../notes.txt", "README.txt", "."] {
            let refused = add_in(&root, &world, None, &[outside], None, None).unwrap_err();
            let refused = refused.to_string();
            assert!(
                refused.contains("not in the project's assets folder"),
                "{refused}"
            );
            assert!(!world.exists());
        }

        // Nor is one a link in there leads to.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("..", root.join("assets/up")).unwrap();
            add_in(&root, &world, None, &["assets/up/README.txt"], None, None).unwrap_err();
        }

        // However a target is spelled, its line names it from the folder.
        let absolute = dir.join("project/assets/kits/more.txt");
        let targets = ["./assets/kits/../notes.txt", absolute.to_str().unwrap()];
        add_in(&root, &world, None, &targets, None, None).unwrap();
        let ids = concinnity_cook::authoring::world::known_names(
            &world,
            Some(&concinnity_host::store::source::Root::at(&root)),
        )
        .unwrap();
        assert_eq!(ids, ["notes", "more"]);
    }

    #[test]
    fn one_bad_target_leaves_the_world_untouched() {
        crate::test_support::own_process();
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("world.jsonl");
        std::fs::write(&world, "[\"Logger\",{\"$id\":\"log\"}]\n").unwrap();
        let before = std::fs::read_to_string(&world).unwrap();

        let err = add_to_path(&world, None, &["Window", "NotARealAssetType"], None).unwrap_err();
        assert!(err.to_string().contains("could not resolve"), "got: {err}");
        assert_eq!(std::fs::read_to_string(&world).unwrap(), before);
    }

    #[test]
    fn a_failed_add_does_not_leave_a_new_world_behind() {
        let dir = crate::test_support::in_temp_cwd();
        let world = dir.root().join("world.jsonl");
        std::fs::create_dir("assets").unwrap();
        std::fs::write("assets/notes.txt", "hello").unwrap();
        let window = r#"["Window",{"$id":"main"}]"#;
        let targets = ["assets/notes.txt", window, window];

        let err = add_to_path(&world, None, &targets, None).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert!(!world.exists());
    }

    #[test]
    fn a_missing_file_target_is_refused() {
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("world.jsonl");
        let missing = dir.join("scene.fbx");

        let err = add_to_path(&world, None, &[missing.to_str().unwrap()], None).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(err.to_string().contains("no such file"), "got: {err}");
        assert!(!world.exists());
    }

    #[test]
    fn an_id_names_a_single_target() {
        let dir = concinnity_testing::TempTree::new();
        let world = dir.join("world.jsonl");
        std::fs::write(&world, "").unwrap();

        let err = add_to_path(&world, Some("lamp"), &["Window", "Logger"], None).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert_eq!(std::fs::read_to_string(&world).unwrap(), "");
    }

    // is_path_like

    #[test]
    fn is_path_like_recognizes_separators_prefixes_and_dotted_files() {
        assert!(is_path_like("models/scene.glb"));
        assert!(is_path_like("models\\scene.glb"));
        assert!(is_path_like("./scene.glb"));
        assert!(is_path_like("~/scene.glb"));
        assert!(is_path_like("scene.glb"));
        // A bare known type name is not a path, even without a dot.
        assert!(!is_path_like("Window"));
    }

    // A `.jsonl` file joins with an `Include` line.

    // A project with an application and `extra` as `props.jsonl` in its
    // assets folder.
    fn project(extra: &str) -> concinnity_testing::TempTree {
        let tree = concinnity_testing::TempTree::new();
        tree.write("app.jsonl", "[\"AppConfig\",{\"name\":\"lamp\"}]\n");
        tree.write("assets/props.jsonl", extra);
        tree
    }

    fn include(tree: &concinnity_testing::TempTree) -> std::io::Result<Vec<String>> {
        add_in(
            tree.path(),
            &tree.join("app.jsonl"),
            None,
            &["assets/props.jsonl"],
            None,
            None,
        )
    }

    #[test]
    fn an_asset_file_joins_the_application_once() {
        let tree = project("[\"TextLabel\",{\"$id\":\"hi\",\"content\":\"Hi\"}]\n");
        assert_eq!(include(&tree).unwrap(), ["Added Include"]);
        let app = std::fs::read_to_string(tree.join("app.jsonl")).unwrap();
        assert!(
            app.contains(r#"["Include",{"path":"assets/props.jsonl"}]"#),
            "{app}"
        );
        assert_eq!(
            include(&tree).unwrap(),
            ["Already includes assets/props.jsonl"]
        );
        assert_eq!(
            std::fs::read_to_string(tree.join("app.jsonl")).unwrap(),
            app
        );
    }

    #[test]
    fn a_file_that_does_not_parse_or_is_an_application_is_refused() {
        let tree = project("[\"TextLabel\",{}]\nnot a line\n");
        let e = include(&tree).unwrap_err();
        assert!(e.to_string().contains("line 2"), "{e}");
        let tree = project("[\"AppConfig\",{\"name\":\"other\"}]\n");
        let e = include(&tree).unwrap_err();
        assert!(e.to_string().contains("AppConfig"), "{e}");
        let app = std::fs::read_to_string(tree.join("app.jsonl")).unwrap();
        assert!(!app.contains("Include"), "{app}");
    }

    #[test]
    fn an_include_that_breaks_a_clean_application_is_taken_back() {
        let tree = project("[\"NoSuchType\",{}]\n");
        let before = std::fs::read_to_string(tree.join("app.jsonl")).unwrap();
        let e = include(&tree).unwrap_err();
        assert!(e.to_string().contains("NoSuchType"), "{e}");
        assert_eq!(
            std::fs::read_to_string(tree.join("app.jsonl")).unwrap(),
            before
        );
    }

    #[test]
    fn a_broken_include_starts_no_application() {
        let tree = project("[\"NoSuchType\",{}]\n");
        let app = tree.join("app.jsonl");
        std::fs::remove_file(&app).unwrap();
        let e = include(&tree).unwrap_err();
        assert!(e.to_string().contains("NoSuchType"), "{e}");
        assert!(!app.exists());
    }

    #[test]
    fn every_listed_extension_is_one_an_add_takes() {
        let tree = concinnity_testing::TempTree::new();
        let unknown = |ext: &str| {
            entry_from_path_in(tree.path(), &format!("missing.{ext}"))
                .is_err_and(|e| e.to_string().contains("unknown extension"))
        };
        for ext in EXTENSIONS {
            assert!(!unknown(ext), "{ext}");
        }
        assert!(unknown("xyz"));
    }

    #[test]
    fn a_file_cannot_include_itself() {
        let tree = project("");
        let props = tree.join("assets/props.jsonl");
        let e = add_in(
            tree.path(),
            &props,
            None,
            &["assets/props.jsonl"],
            None,
            None,
        )
        .unwrap_err();
        assert!(e.to_string().contains("own file"), "{e}");
    }
}
