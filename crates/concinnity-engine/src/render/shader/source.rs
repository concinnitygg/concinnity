//! Source assembly for the single-source engine shaders.
//!
//! Every consumer that compiles one of `src/render/shader/hlsl/*.hlsl` assembles the same
//! text the same way: the file's body, its `{...}` fragment markers replaced,
//! and the program's variant defines injected ahead of it. Both the fragments
//! and the defines ride the text rather than an include path or a command line,
//! so the backends' content-addressed shader cache keys them -- which is what
//! keeps two pool sizes, two Hi-Z variants, or two revisions of a shared helper
//! from ever sharing an artifact.
//!
//! Every program also leads with one `CN_BACKEND_*` define naming the backend
//! it compiles for (`backend_define`). The assembler adds it rather than each
//! program table, so a shader branches on the backend the same way everywhere
//! and no table can forget it.
//!
//! It lives here, below the device backends, because the assembly is what they
//! and export have to agree on: an export's precompile and a renderer's runtime
//! compile must produce byte-identical source for the content-addressed cache
//! to be sound across them. Keeping one implementation
//! is what makes that true by construction rather than by review.
//!
//! Reading a shader off disk is not part of it. Hot-reload wants the checkout's
//! copy to win over the embedded one, and that is a `std` filesystem concern in
//! a `no_std` crate -- so `assemble_with` takes a resolver and the device crate
//! supplies the one that reads disk first.

use alloc::borrow::Cow;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use concinnity_core::fnv::Fnv1a;

use crate::render::shader::embedded;
use concinnity_core::platform::Platform;

/// The shared fragments, as (marker, file). A shader carrying a marker has the
/// named file's text spliced in at that point.
///
/// Several come in pairs, because a shader's resource bindings sit between the
/// halves: `MAIN_TYPES` / `PROBE_TYPES` / `RT_TYPES` / `RAYMARCH_TYPES` declare the
/// records a binding names, and `MAIN_SHADING` / `PROBE_COMMON` / `RT_TRACE` /
/// `RAYMARCH_COMMON` the code that reads the bound resources.
///
/// `PARTICLE_TYPES` is the one shared by two halves of a *system* rather than of
/// a shader: the simulation kernel writes the pool the render pair reads.
///
/// The order is load-bearing where one fragment carries another's marker: the
/// splice runs the table once, so a nested marker is only replaced if its own
/// row comes later.
pub const FRAGMENTS: &[(&str, &str)] = &[
    // MAIN_RESOURCES leads every fragment it carries: the main pass's records,
    // bindings and shading, which the bindless pass and the grass draws share.
    ("{MAIN_RESOURCES}", "main_resources.hlsl"),
    ("{POST_COMMON}", "post_common.hlsl"),
    // MAIN_TYPES leads OBJECT_COMMON because it carries that marker itself:
    // the object record belongs with the rest of the main pass's vocabulary,
    // and a fragment spliced after its own marker has been passed would land
    // unreplaced.
    ("{MAIN_TYPES}", "main_types.hlsl"),
    ("{VIEW_UNIFORMS}", "view_uniforms.hlsl"),
    ("{OBJECT_COMMON}", "object_common.hlsl"),
    // TILE_MORPH_TYPES trails OBJECT_COMMON, which carries its marker; the
    // grass kernel's tile record carries it too, behind a guard.
    ("{TILE_MORPH_TYPES}", "tile_morph_types.hlsl"),
    // GROUND_RULE_TYPES trails MAIN_RESOURCES, which carries its marker; the
    // grass kernel's block carries it too, behind a guard.
    ("{GROUND_RULE_TYPES}", "ground_rule_types.hlsl"),
    // CANOPY_TYPES trails MAIN_RESOURCES, which carries its marker.
    ("{CANOPY_TYPES}", "canopy_types.hlsl"),
    ("{PROBE_TYPES}", "probe_types.hlsl"),
    // TRANSPARENT_PROBES leads PROBE_COMMON because it carries that marker:
    // the transparent producers' environment fallback reads the probe set.
    ("{TRANSPARENT_PROBES}", "transparent_probes.hlsl"),
    ("{PROBE_COMMON}", "probe_common.hlsl"),
    // ENV_ALONG trails PROBE_COMMON, whose probe set it reads, and
    // TRANSPARENT_PROBES, which carries its marker.
    ("{ENV_ALONG}", "env_along.hlsl"),
    ("{RT_TYPES}", "rt_types.hlsl"),
    ("{RT_TRACE}", "rt_trace.hlsl"),
    // LEVEL_LAYER trails RT_TYPES, which carries its marker; the sky's cubes
    // and the water carry it too, behind a guard.
    ("{LEVEL_LAYER}", "level_layer.hlsl"),
    // LEVEL_WAVES trails RT_TYPES, which carries its marker; the water
    // carries it too, behind a guard.
    ("{LEVEL_WAVES}", "level_waves.hlsl"),
    ("{REFLECTION_MISS}", "reflection_miss.hlsl"),
    ("{REFLECTION_HIT}", "reflection_hit.hlsl"),
    ("{GLASS_REFLECTION}", "glass_reflection.hlsl"),
    ("{TRANSPARENT_TYPES}", "transparent_types.hlsl"),
    // CLOUD_TYPES leads DAYLIGHT_TYPES, whose marker it carries.
    ("{CLOUD_TYPES}", "cloud_types.hlsl"),
    ("{CLOUD_LATTICE}", "cloud_lattice.hlsl"),
    // CLOUDS_COMMON reads the daylight its includer splices ahead of it.
    ("{CLOUDS_COMMON}", "clouds_common.hlsl"),
    // DAYLIGHT_TYPES trails VIEW_UNIFORMS and TRANSPARENT_TYPES, which carry
    // its marker, behind a guard; DAYLIGHT trails the passes that read it
    // (MAIN_SHADING, the water).
    ("{DAYLIGHT_TYPES}", "daylight_types.hlsl"),
    // REACTIVE_MASK trails TRANSPARENT_TYPES, which carries its marker; the
    // particle pass carries it too.
    ("{REACTIVE_MASK}", "reactive_mask.hlsl"),
    ("{TRANSPARENT_SCENE}", "transparent_scene.hlsl"),
    // The air's fragments trail TRANSPARENT_SCENE, which carries their markers
    // to haze what the transparent producers draw; AIR_HAZE trails
    // ATMOSPHERE_COMMON, whose functions it reads.
    ("{ATMOSPHERE_TYPES}", "atmosphere_types.hlsl"),
    ("{ATMOSPHERE_COMMON}", "atmosphere_common.hlsl"),
    ("{AIR_HAZE}", "air_haze.hlsl"),
    ("{TRANSPARENT_RT}", "transparent_rt.hlsl"),
    // CLUSTER_TYPES trails MAIN_TYPES and TRANSPARENT_TYPES, which carry its
    // marker: the forward and transparent passes both read the cluster grid.
    ("{CLUSTER_TYPES}", "cluster_types.hlsl"),
    ("{TEXTURE_SIZE}", "texture_size.hlsl"),
    ("{MOTION_SURFACE}", "motion_surface.hlsl"),
    // TILE_MORPH trails MAIN_RESOURCES, which carries its marker after the
    // vertex stream's declaration; the shadow pass and the grass kernel carry
    // it too.
    ("{TILE_MORPH}", "tile_morph.hlsl"),
    ("{PARTICLE_TYPES}", "particle_types.hlsl"),
    // RAYMARCH_TYPES leads LIGHT_TYPES for the reason MAIN_TYPES leads
    // OBJECT_COMMON: it carries that marker itself, and the main pass's own
    // splice carries it too, so the light records land whichever half asked.
    ("{RAYMARCH_TYPES}", "raymarch_types.hlsl"),
    ("{LIGHT_TYPES}", "light_types.hlsl"),
    ("{RAYMARCH_COMMON}", "raymarch_common.hlsl"),
    ("{MAIN_SHADING}", "main_shading.hlsl"),
    ("{DAYLIGHT}", "daylight.hlsl"),
    // CANOPY trails MAIN_SHADING, which carries its marker, and leads
    // GRASS_FIELD, whose marker it carries; the grass kernel carries
    // GRASS_FIELD too.
    ("{CANOPY}", "canopy.hlsl"),
    // GROUND_SURFACE trails CANOPY, whose functions it reads; MAIN_SHADING and
    // the reflection trace carry its marker after CANOPY's.
    ("{GROUND_SURFACE}", "ground_surface.hlsl"),
    // PLANET_NOISE trails CANOPY, which carries its marker; the planet sea
    // carries it too.
    ("{PLANET_NOISE}", "planet_noise.hlsl"),
    ("{GRASS_FIELD}", "grass_field.hlsl"),
    // SURFACE_INPUTS trails MAIN_SHADING, which carries its marker, and
    // SPECULAR_AA trails SURFACE_INPUTS.
    ("{SURFACE_INPUTS}", "surface_inputs.hlsl"),
    ("{SPECULAR_AA}", "specular_aa.hlsl"),
    ("{GBUFFER_COMMON}", "gbuffer_common.hlsl"),
    // SHADOW_CASCADE trails MAIN_SHADING and RAYMARCH_COMMON, which carry its
    // marker, and leads SHADOW_BIAS, whose marker it carries.
    ("{SHADOW_CASCADE}", "shadow_cascade.hlsl"),
    ("{SHADOW_BIAS}", "shadow_bias.hlsl"),
    // DEPTH_CONVENTION trails every fragment that carries it (MAIN_SHADING,
    // RAYMARCH_COMMON), so no marker is left unreplaced.
    ("{DEPTH_CONVENTION}", "depth_convention.hlsl"),
    ("{SKY_RAY}", "sky_ray.hlsl"),
    ("{NIGHT_SKY}", "night_sky.hlsl"),
    ("{WIND}", "wind.hlsl"),
    ("{HIZ_TEST}", "hiz_test.hlsl"),
    ("{CULL_COMMON}", "cull_common.hlsl"),
    // HDR_STORE trails every fragment that carries it (VIEW_UNIFORMS,
    // TRANSPARENT_TYPES, RAYMARCH_TYPES, ATMOSPHERE_TYPES).
    ("{HDR_STORE}", "hdr_store.hlsl"),
    // FLOAT_CLASS trails HDR_STORE, which carries its marker; TAA and the
    // reflection resolve carry it too.
    ("{FLOAT_CLASS}", "float_class.hlsl"),
    // REFLECTION_CUT trails MAIN_SHADING, which carries its marker.
    ("{REFLECTION_CUT}", "reflection_cut.hlsl"),
    // The two hooks a world Shader defines, with the engine's own shading as
    // the default. A world compile passes its files as caller splices for the
    // same markers, which take precedence over these rows.
    ("{SURFACE_PARAMS}", "surface_params_default.hlsl"),
    ("{SURFACE_VERTEX}", "surface_vertex_default.hlsl"),
    ("{SURFACE_FRAGMENT}", "surface_fragment_default.hlsl"),
];

/// Prepend a `#define` line per `(name, value)` pair. The defines become part
/// of the source text on purpose: the shader cache keys on the assembled
/// source, so two pool sizes can never share an artifact.
fn inject_defines(source: &str, defines: &[(&str, &str)]) -> String {
    if defines.is_empty() {
        return source.to_string();
    }
    let mut out = String::with_capacity(source.len() + defines.len() * 32);
    for (name, value) in defines {
        out.push_str("#define ");
        out.push_str(name);
        out.push(' ');
        out.push_str(value);
        out.push('\n');
    }
    out.push_str(source);
    out
}

/// The define every assembled source leads with, naming the backend it compiles
/// for. A shader branches on it wherever the backends bind one declaration at
/// different slots or in a different shape.
fn backend_define(platform: Platform) -> &'static str {
    match platform {
        Platform::Metal => "CN_BACKEND_METAL",
        Platform::DirectX => "CN_BACKEND_DIRECTX",
        Platform::Vulkan => "CN_BACKEND_VULKAN",
        Platform::WebGpu => "CN_BACKEND_WEBGPU",
    }
}

/// The exact source text a program compiles for `platform`, from the embedded
/// shaders alone. `file` names the shader under `src/render/shader/hlsl/`.
pub fn assemble(file: &str, platform: Platform, defines: &[(&str, &str)]) -> String {
    assemble_with(file, platform, defines, |_| None)
}

/// Digest of one assembled source text, identifying the artifact an export
/// compiled from it.
///
/// A precompiled artifact is only usable if the source still matches the one it
/// was built from, and the name alone cannot say so: hot-reload exists precisely
/// to compile an edited shader, and a shipped artifact keyed by name would
/// shadow the edit. Comparing digests makes the shipped copy a content hit --
/// used whenever the text is unchanged, skipped the moment it is not, in any
/// build and under any flag.
///
/// FNV-1a, because it is over a few kilobytes on a path that then either does
/// nothing or invokes a compiler; the cost has to disappear next to both.
pub fn source_digest(source: &str) -> u64 {
    Fnv1a::of(source.as_bytes())
}

/// The same assembly against a caller-supplied resolver, which is how the
/// device crate lets a hot-reload build prefer the checkout's copy of a shader
/// (and of every fragment it splices) over the embedded one. A resolver that
/// returns `None` falls back to the embedded text, so a missing file loses the
/// edit rather than the shader.
fn assemble_with(
    file: &str,
    platform: Platform,
    defines: &[(&str, &str)],
    resolve: impl Fn(&str) -> Option<Cow<'static, str>>,
) -> String {
    assemble_with_splices(file, platform, defines, resolve, &[])
}

/// Caller-supplied text for one marker, and the file it was read from when it
/// has one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Splice<'a> {
    /// The marker the text replaces.
    pub marker: &'a str,
    /// The text spliced in.
    pub text: &'a str,
    /// The file the text was read from. When set, `#line` directives fence the
    /// text: one ahead of it names this file, so a compiler reports the text's
    /// own lines against it, and one after it restores the template's
    /// numbering.
    pub path: Option<&'a str>,
}

impl<'a> Splice<'a> {
    /// Text with no file of its own, spliced in verbatim.
    pub const fn inline(marker: &'a str, text: &'a str) -> Self {
        Self {
            marker,
            text,
            path: None,
        }
    }

    /// Text read from `path`.
    const fn from_file(marker: &'a str, text: &'a str, path: &'a str) -> Self {
        Self {
            marker,
            text,
            path: Some(path),
        }
    }

    /// An authored file, fenced under its own path.
    pub const fn of(marker: &'a str, file: SourceFile<'a>) -> Self {
        Self::from_file(marker, file.text, file.path)
    }
}

/// An authored file a world splices into an engine template: the path it was
/// read from and its text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceFile<'a> {
    /// The path a compiler's diagnostics name the file by. It rides the
    /// assembled text in a `#line` directive, so it is part of what an
    /// artifact's source digest covers.
    pub path: &'a str,
    /// The file's text.
    pub text: &'a str,
}

/// The same assembly with caller-supplied text spliced in as well, for a shader
/// whose source is only complete once something outside the shader tree is
/// known. The raymarched SDF volumes are the case: a world authors the distance
/// field, so `{SDF_BODY}` is filled from the volume's payload rather than from
/// a file the table can name.
///
/// A caller's splice wins over a [`FRAGMENTS`] row for the same marker, which
/// is how a world Shader's hooks replace the engine's default ones; the
/// caller's splices also run after the table, so a fragment may carry one of
/// their markers and still have it filled. Like the defines and the shared
/// fragments, they ride the text, which is what makes the content-addressed
/// shader cache key two worlds' shaders apart.
///
/// A splice with a [`path`](Splice::path) is fenced by `#line` directives, and
/// the one after it names `file`, so `file` must be the name the compile is
/// given for the assembled text. Lines outside every splice then report as
/// they would with no splice at all.
pub fn assemble_with_splices(
    file: &str,
    platform: Platform,
    defines: &[(&str, &str)],
    resolve: impl Fn(&str) -> Option<Cow<'static, str>>,
    splices: &[Splice<'_>],
) -> String {
    let mut spliced = read(file, &resolve);
    // The table fills every marker the caller does not claim, then the
    // caller's text lands once, after it, so a table marker spelled inside a
    // world file is never expanded and a marker a fragment introduces is
    // still reached.
    for (marker, fragment_file) in FRAGMENTS {
        if spliced.contains(marker) && !splices.iter().any(|s| s.marker == *marker) {
            let text = read(fragment_file, &resolve);
            spliced = Cow::Owned(spliced.replace(marker, &text));
        }
    }
    let mut all = Vec::with_capacity(defines.len() + 1);
    all.push((backend_define(platform), "1"));
    all.extend_from_slice(defines);
    splice_all(&inject_defines(&spliced, &all), file, splices)
}

// Every caller marker in `text` replaced, in one pass, so no splice's text is
// ever rescanned for another's marker. Lines are counted in `text` itself,
// which is the numbering a restoring `#line` puts back.
fn splice_all(text: &str, file: &str, splices: &[Splice<'_>]) -> String {
    let mut out =
        String::with_capacity(text.len() + splices.iter().map(|s| s.text.len()).sum::<usize>());
    let mut rest = text;
    let mut line = 1;
    while let Some((at, splice)) = next_marker(rest, splices) {
        let before = &rest[..at];
        out.push_str(before);
        line += before.bytes().filter(|&b| b == b'\n').count();
        push_splice(&mut out, splice, file, line);
        rest = &rest[at + splice.marker.len()..];
    }
    out.push_str(rest);
    out
}

// The earliest caller marker in `text`, and where it starts.
fn next_marker<'s, 'a>(text: &str, splices: &'s [Splice<'a>]) -> Option<(usize, &'s Splice<'a>)> {
    splices
        .iter()
        .filter(|s| !s.marker.is_empty())
        .filter_map(|s| text.find(s.marker).map(|at| (at, s)))
        .min_by_key(|(at, _)| *at)
}

// Append one splice whose marker sat on `line` of `file`. The rest of that
// line follows the restoring directive, so it keeps its own number.
fn push_splice(out: &mut String, splice: &Splice<'_>, file: &str, line: usize) {
    let Some(path) = splice.path else {
        out.push_str(splice.text);
        return;
    };
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    push_line_directive(out, 1, path);
    out.push_str(splice.text);
    if !splice.text.ends_with('\n') {
        out.push('\n');
    }
    push_line_directive(out, line, file);
}

#[expect(
    clippy::let_underscore_must_use,
    reason = "writing to a String cannot fail"
)]
fn push_line_directive(out: &mut String, line: usize, path: &str) {
    use core::fmt::Write as _;
    let _ = writeln!(out, "#line {line} \"{}\"", escape_path(path));
}

// `path` as the body of an HLSL string literal: backslashes (a Windows
// separator) and quotes escaped, and a control character as a fixed-width octal
// escape, so the compiler reads back exactly `path`.
#[expect(
    clippy::let_underscore_must_use,
    reason = "writing to a String cannot fail"
)]
fn escape_path(path: &str) -> Cow<'_, str> {
    if !path
        .chars()
        .any(|c| c == '\\' || c == '"' || c.is_ascii_control())
    {
        return Cow::Borrowed(path);
    }
    let mut out = String::with_capacity(path.len() + 8);
    for c in path.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c if c.is_ascii_control() => {
                use core::fmt::Write as _;
                let _ = write!(out, "\\{:03o}", c as u32);
            }
            c => out.push(c),
        }
    }
    Cow::Owned(out)
}

fn read(file: &str, resolve: &impl Fn(&str) -> Option<Cow<'static, str>>) -> Cow<'static, str> {
    // A name no table carries reads as empty rather than panicking in a
    // renderer. The compile that follows reports the real error.
    resolve(file).unwrap_or_else(|| Cow::Borrowed(embedded::embedded(file).unwrap_or_default()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    const M: Platform = Platform::Metal;

    // The assembled text below the backend define every source leads with.
    fn body(src: &str) -> &str {
        src.strip_prefix("#define CN_BACKEND_METAL 1\n")
            .expect("the backend define leads")
    }

    #[test]
    fn defines_lead_the_body() {
        assert_eq!(
            inject_defines("BODY\n", &[("A", "1"), ("B", "2")]),
            "#define A 1\n#define B 2\nBODY\n"
        );
        assert_eq!(inject_defines("BODY\n", &[]), "BODY\n");
    }

    // Every assembly leads with the one define naming its backend, ahead of the
    // program's own, and no two backends share one.
    #[test]
    fn the_backend_define_leads_the_program_defines() {
        for platform in Platform::ALL {
            let src = assemble_with("x.hlsl", platform, &[("A", "1")], |_| {
                Some(Cow::Borrowed("BODY\n"))
            });
            let want = alloc::format!(
                "#define {} 1\n#define A 1\nBODY\n",
                backend_define(platform)
            );
            assert_eq!(src, want);
        }
        let mut names: Vec<&str> = Platform::ALL.into_iter().map(backend_define).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Platform::ALL.len());
    }

    // The marker is replaced by the shared text, and the replacement lands in
    // the assembled source rather than behind an include path -- which is what
    // makes the content-addressed cache key cover it.
    #[test]
    fn the_post_common_marker_is_spliced_into_the_body() {
        let src = assemble_with("x.hlsl", M, &[], |f| {
            (f == "x.hlsl").then_some(Cow::Borrowed("A\n{POST_COMMON}\nB\n"))
        });
        assert!(!src.contains("{POST_COMMON}"));
        assert!(src.contains("float2 reflection_source_uv("));
        assert!(body(&src).starts_with("A\n") && src.ends_with("\nB\n"));
    }

    // The probe and ray-tracing fragments each splice in two halves, and the
    // order matters: the record declarations have to precede the helpers that
    // read them, because a shader puts its resource bindings between the two.
    #[test]
    fn the_paired_fragments_splice_records_before_helpers() {
        let body = "{PROBE_TYPES}\n{PROBE_COMMON}\n{RT_TYPES}\n{RT_TRACE}\n";
        let src = assemble_with("x.hlsl", M, &[], |f| {
            (f == "x.hlsl").then_some(Cow::Borrowed(body))
        });
        for (marker, _) in FRAGMENTS {
            assert!(!src.contains(marker), "unspliced {marker}");
        }
        assert!(src.find("struct ProbeSet") < src.find("float3 probe_mask_specular("));
        assert!(src.find("struct RtGeomEntry") < src.find("float rt_trace_reflection("));
    }

    // The transparent probe block carries the probe helpers its environment
    // fallback calls, so its row has to run ahead of theirs.
    #[test]
    fn the_transparent_probes_splice_the_probe_helpers_they_call() {
        let src = assemble_with("x.hlsl", M, &[], |f| {
            (f == "x.hlsl").then_some(Cow::Borrowed("{TRANSPARENT_PROBES}\n"))
        });
        for (marker, _) in FRAGMENTS {
            assert!(!src.contains(marker), "unspliced {marker}");
        }
        let helper = src.find("float3 probe_mask_specular(");
        let caller = src.find("float3 transparent_environment(");
        assert!(helper.is_some() && helper < caller);
    }

    // A resolver that answers wins over the embedded copy; one that declines
    // falls back to it. This is the whole of what hot-reload needs from here.
    #[test]
    fn the_resolver_overrides_the_embedded_copy_and_declining_falls_back() {
        let overridden = assemble_with("fog.hlsl", M, &[], |f| {
            (f == "fog.hlsl").then_some(Cow::Borrowed("OVERRIDDEN\n"))
        });
        assert_eq!(body(&overridden), "OVERRIDDEN\n");
        assert_eq!(
            assemble_with("fog.hlsl", M, &[], |_| None),
            assemble("fog.hlsl", M, &[])
        );
    }

    // A caller-supplied splice fills a marker no file in the table names, which
    // is how a world's own distance field reaches the raymarch source.
    #[test]
    fn a_caller_splice_fills_a_marker_the_table_does_not_name() {
        let src = assemble_with_splices(
            "x.hlsl",
            M,
            &[],
            |f| (f == "x.hlsl").then_some(Cow::Borrowed("A\n{SDF_BODY}\nB\n")),
            &[Splice::inline("{SDF_BODY}", "float map() { return 1.0; }")],
        );
        assert_eq!(body(&src), "A\nfloat map() { return 1.0; }\nB\n");
    }

    // The caller's splices run after the table's, so a shared fragment may
    // carry one of their markers. Nothing does today; the ordering is what
    // keeps that from becoming a silent unreplaced marker if one ever does.
    #[test]
    fn a_caller_splice_reaches_a_marker_inside_a_shared_fragment() {
        let src = assemble_with_splices(
            "x.hlsl",
            M,
            &[],
            |f| match f {
                "x.hlsl" => Some(Cow::Borrowed("{POST_COMMON}\n")),
                "post_common.hlsl" => Some(Cow::Borrowed("frag {SDF_BODY} end")),
                _ => None,
            },
            &[Splice::inline("{SDF_BODY}", "FILLED")],
        );
        assert_eq!(body(&src), "frag FILLED end\n");
    }

    // A world file lands verbatim: a table marker spelled inside it (in a
    // comment, say) is not expanded, and its text is never rescanned.
    #[test]
    fn a_caller_splice_is_not_rescanned_for_table_markers() {
        let src = assemble_with_splices(
            "x.hlsl",
            M,
            &[],
            |f| (f == "x.hlsl").then_some(Cow::Borrowed("{SURFACE_FRAGMENT}\n")),
            &[Splice::inline(
                "{SURFACE_FRAGMENT}",
                "// see {MAIN_TYPES} and {SURFACE_VERTEX}\n",
            )],
        );
        assert_eq!(body(&src), "// see {MAIN_TYPES} and {SURFACE_VERTEX}\n\n");
    }

    // A caller splice for a marker the table also names replaces the table's
    // default: a world Shader's hooks land where the engine's own would.
    #[test]
    fn a_caller_splice_wins_over_a_table_row_for_the_same_marker() {
        let body = "{SURFACE_VERTEX}\n{SURFACE_FRAGMENT}\n";
        let src = assemble_with_splices(
            "x.hlsl",
            M,
            &[],
            |f| (f == "x.hlsl").then_some(Cow::Borrowed(body)),
            &[Splice::inline("{SURFACE_FRAGMENT}", "WORLD SHADE")],
        );
        assert!(src.contains("WORLD SHADE"));
        assert!(
            !src.contains("float4 shade(VertexOut v, GpuObjectData od)\n{"),
            "default shade replaced"
        );
        assert!(
            src.contains("VertexOut transform("),
            "default transform kept"
        );
    }

    // The two halves of the raymarch splice land in the order the source needs:
    // the records a binding names, then the body that reads them, then the
    // world's own field after both. The light records arrive through the types
    // half, so a raymarch shader never declares them itself.
    #[test]
    fn the_raymarch_source_assembles_records_then_body_then_the_world_field() {
        let src = assemble_with_splices(
            "raymarch.hlsl",
            M,
            &[("RAYMARCH_SURFACE", "1")],
            |_| None,
            &[Splice::inline("{SDF_BODY}", "// the world's field")],
        );
        for (marker, _) in FRAGMENTS {
            assert!(!src.contains(marker), "unspliced {marker}");
        }
        assert!(!src.contains("{SDF_BODY}"));
        let types = src.find("struct SdfVolumeUniforms").expect("records");
        let lights = src.find("struct LightUniforms").expect("light records");
        let body = src.find("RayHit coneRaymarch(").expect("marcher");
        let field = src.find("// the world's field").expect("world field");
        let entry = src
            .find("RaymarchBackOut raymarch_fragment(")
            .expect("entry");
        assert!(lights < types, "light records precede the volume block");
        assert!(types < body, "records precede the body that reads them");
        assert!(
            body < field,
            "the field is declared after the helpers call it"
        );
        assert!(field < entry, "the entry points come last");
    }

    // Both halves of the light-record splice resolve: the main pass carries it
    // through its own types fragment and the raymarch pass through its. A
    // shader that declared these itself would be the drift the split removes.
    #[test]
    fn both_passes_take_the_light_records_from_one_fragment() {
        for file in ["main_bindless.hlsl", "raymarch.hlsl"] {
            let src = assemble(file, M, &[]);
            assert!(!src.contains("{LIGHT_TYPES}"), "{file} left the marker");
            assert_eq!(
                src.matches("struct LightUniforms").count(),
                1,
                "{file} declares the light block other than once"
            );
        }
    }

    // A body without the marker keeps its text byte for byte, so the splice
    // cannot perturb the key of a program that does not use it.
    #[test]
    fn a_body_without_the_marker_is_untouched() {
        let src = assemble_with("x.hlsl", M, &[], |f| {
            (f == "x.hlsl").then_some(Cow::Borrowed("BODY\n"))
        });
        assert_eq!(body(&src), "BODY\n");
    }

    // Every fragment the table names has to exist, or a shader carrying its
    // marker would silently splice in nothing.
    #[test]
    fn every_fragment_the_table_names_is_embedded() {
        for (marker, file) in FRAGMENTS {
            assert!(
                embedded::embedded(file).is_some(),
                "{marker} names a missing {file}"
            );
        }
    }

    // The lookup and the table are the same set, and every name is unique --
    // a duplicate would make `embedded` return whichever came first.
    #[test]
    fn the_source_table_is_a_unique_set_the_lookup_covers() {
        let mut names: Vec<&str> = embedded::SOURCES.iter().map(|(n, _)| *n).collect();
        names.sort_unstable();
        let count = names.len();
        names.dedup();
        assert_eq!(names.len(), count, "duplicate shader name");
        for (name, text) in embedded::SOURCES {
            assert_eq!(embedded::embedded(name), Some(*text));
        }
        assert_eq!(embedded::embedded("not_a_shader.hlsl"), None);
    }

    // A splice read from a file is fenced: its lines number from 1 under its
    // path, and the template's numbering resumes after it as if the marker had
    // never been replaced.
    #[test]
    fn a_file_splice_is_fenced_by_line_directives() {
        let src = assemble_with_splices(
            "t.hlsl",
            M,
            &[],
            |f| (f == "t.hlsl").then_some(Cow::Borrowed("a\n{HOOK}\nb\n")),
            &[Splice::from_file("{HOOK}", "x\ny", "hooks/h.hlsl")],
        );
        assert_eq!(
            body(&src),
            "a\n#line 1 \"hooks/h.hlsl\"\nx\ny\n#line 3 \"t.hlsl\"\n\nb\n"
        );
    }

    // A marker mid-line starts the directive on a line of its own, and the rest
    // of the marker's line keeps that line's number.
    #[test]
    fn a_marker_mid_line_keeps_the_rest_of_its_line_numbered() {
        let src = assemble_with_splices(
            "t.hlsl",
            M,
            &[("A", "1")],
            |f| (f == "t.hlsl").then_some(Cow::Borrowed("a {HOOK} b\nc\n")),
            &[Splice::from_file("{HOOK}", "x\n", "h.hlsl")],
        );
        assert_eq!(
            src,
            "#define CN_BACKEND_METAL 1\n#define A 1\na \n#line 1 \"h.hlsl\"\nx\n#line 3 \"t.hlsl\"\n b\nc\n"
        );
    }

    // Each fence restores the numbering of the text around it, so a second
    // splice's restore counts no line the first one added; a splice with no
    // file lands verbatim, unfenced.
    #[test]
    fn every_fence_restores_the_template_numbering() {
        let src = assemble_with_splices(
            "t.hlsl",
            M,
            &[],
            |f| (f == "t.hlsl").then_some(Cow::Borrowed("{V}\n{F}\n{I}\nend\n")),
            &[
                Splice::from_file("{V}", "v1\nv2\nv3\n", "v.hlsl"),
                Splice::from_file("{F}", "f1\n", "f.hlsl"),
                Splice::inline("{I}", "inline"),
            ],
        );
        assert_eq!(
            body(&src),
            "#line 1 \"v.hlsl\"\nv1\nv2\nv3\n#line 2 \"t.hlsl\"\n\n\
             #line 1 \"f.hlsl\"\nf1\n#line 3 \"t.hlsl\"\n\ninline\nend\n"
        );
    }

    // A Windows path's separators and a quote are escaped, so the compiler
    // reads back the path exactly; an ordinary path is left as it is.
    #[test]
    fn a_path_is_escaped_for_the_string_literal() {
        assert_eq!(escape_path("shaders/water.hlsl"), "shaders/water.hlsl");
        assert_eq!(
            escape_path(r#"C:\world\my "best" shader.hlsl"#),
            r#"C:\\world\\my \"best\" shader.hlsl"#
        );
        assert_eq!(escape_path("a\tb\nc\u{7f}"), r"a\011b\012c\177");
        assert_eq!(escape_path("vatten/sjö.hlsl"), "vatten/sjö.hlsl");
    }
}
