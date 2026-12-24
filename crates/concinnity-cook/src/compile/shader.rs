//! Compiling a world `Shader`'s two files into every program the backend it
//! cooks for consumes.
//!
//! A world Shader defines hooks the engine's own main-pass entries call, so it
//! compiles as those programs do: each entry in
//! `concinnity_engine::render::shader::programs::surface` is assembled from the
//! engine's template with the world's files spliced at the hook markers and
//! compiled for the host's target (see `program`).
//!
//! Shared by the payload build and by `cn run -f`'s hot reload, so an edit
//! recompiles through exactly the path the cook took.

use concinnity_core::platform::Platform;
use concinnity_engine::components::{ShaderPrograms, ShaderSource};
use concinnity_engine::render::shader::programs::surface::{self, Sources};
use concinnity_engine::render::shader::source::SourceFile;
use concinnity_shader::diagnostics::Diagnostic;

use crate::compile::program::{self, ProgramError};

/// A Shader's compiled programs, and what the compiler warned of.
#[derive(Debug)]
pub struct CompiledShader {
    /// The payload the renderer loads.
    pub programs: ShaderPrograms,
    /// Every located warning, each once, in the order first reported.
    pub warnings: Vec<Diagnostic>,
}

/// Compile every program `platform` consumes from a Shader's files.
///
/// Each file's text is fenced by `#line` directives naming its
/// [`SourceFile::path`], so a diagnostic in a Shader's own file carries that
/// path verbatim, and one in the engine's template carries the template's file
/// name (`main_bindless.hlsl`). A caller matches a diagnostic to a file by
/// comparing it with the path it passed here. The path is part of the
/// assembled text and so of every artifact's source digest.
///
/// # Errors
///
/// Returns an error if a file names another file or declares what would need a
/// binding, or an entry fails to compile. The error names the Shader and the
/// entries and carries the compiler's own diagnostics: a
/// file with a syntax error, or one missing its hook, has to fail the build
/// here, where the message can point at it, rather than at a renderer's init on
/// someone else's machine.
pub fn compile_world_shader(
    name: &str,
    sources: &Sources<'_>,
    platform: Platform,
) -> Result<CompiledShader, ProgramError> {
    let owner = format!("Shader '{name}'");
    program::check_authored(&owner, sources.vertex.into_iter().chain([sources.fragment]))?;
    let vertex = sources.vertex.map(|file| program::marked(file, 0));
    let fragment = program::marked(sources.fragment, usize::from(vertex.is_some()));
    let marked = Sources {
        vertex: sources
            .vertex
            .zip(vertex.as_deref())
            .map(|(file, text)| SourceFile { text, ..file }),
        fragment: SourceFile {
            text: &fragment,
            ..sources.fragment
        },
        ..*sources
    };
    let assembled: Vec<(String, String)> = surface::ALL
        .iter()
        .map(|program| {
            (
                surface::source(program, platform, sources),
                surface::source(program, platform, &marked),
            )
        })
        .collect();
    let jobs: Vec<program::Job<'_>> = surface::ALL
        .iter()
        .zip(&assembled)
        .map(|(program, (source, marked))| program::Job {
            file: program.file,
            entry: program.entry,
            source,
            marked,
        })
        .collect();
    let compiled = program::compile_all(
        &owner,
        &format!("shader-{name}"),
        &jobs,
        platform,
        &program::SHADER_ADVICE,
        hook_hint,
    )?;
    let owned = |file: SourceFile<'_>| ShaderSource {
        path: file.path.to_string(),
        text: file.text.to_string(),
    };
    Ok(CompiledShader {
        programs: ShaderPrograms {
            name: name.to_string(),
            vertex: sources.vertex.map(owned),
            fragment: owned(sources.fragment),
            params: sources.params.to_vec(),
            programs: compiled.programs,
        },
        warnings: compiled.warnings,
    })
}

// A call to a hook no file defined gets the hooks' signatures, and a read of
// `params` by a Shader listing none says where they are listed; every other
// failure (a syntax error, no compiler) carries its own remedy.
fn hook_hint(diagnostic: &str) -> &'static str {
    if program::calls_undefined(diagnostic, &["shade", "transform"]) {
        "\nA Shader's `fragment` file must define `float4 shade(VertexOut v, \
             GpuObjectData od)` and its `vertex` file, when declared, `VertexOut \
             transform(float4x4 model, float3 pos, float3 normal, float3 tangent, \
             float3 color, float2 uv)`."
    } else if diagnostic.contains("undeclared identifier 'params'") {
        "\nA Shader lists the numbers its files read as `params.name` in its own `params`."
    } else {
        ""
    }
}

/// Read one of a Shader's files, naming the path on failure.
///
/// # Errors
///
/// Returns an error if the file cannot be read.
pub fn read_shader_source(source_path: &std::path::Path) -> Result<String, std::io::Error> {
    std::fs::read_to_string(source_path).map_err(|e| {
        std::io::Error::new(
            e.kind(),
            format!(
                "Failed to read shader source '{}': {e}",
                source_path.display()
            ),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::render::shader::source;

    const SHADE: &str =
        "float4 shade(VertexOut v, GpuObjectData od) { return float4(1.0, 0.0, 1.0, 1.0); }\n";
    const TRANSFORM: &str = "VertexOut transform(float4x4 model, float3 pos, float3 normal, \
        float3 tangent, float3 color, float2 uv) { return project_vertex(model, pos + \
        float3(0.0, 0.1, 0.0), normal, tangent, color, uv); }\n";

    #[test]
    fn a_read_error_reports_the_path_and_keeps_the_io_error_kind() {
        let err = read_shader_source(std::path::Path::new("/no/such/user.hlsl")).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(
            err.to_string()
                .starts_with("Failed to read shader source '/no/such/user.hlsl'"),
            "got: {err}"
        );
    }

    const FRAGMENT_PATH: &str = "shaders/magenta.hlsl";
    const VERTEX_PATH: &str = "shaders/sway.hlsl";

    fn fragment(text: &str) -> SourceFile<'_> {
        SourceFile {
            path: FRAGMENT_PATH,
            text,
        }
    }

    fn fragment_only(text: &str) -> Sources<'_> {
        Sources {
            vertex: None,
            fragment: fragment(text),
            params: &[],
        }
    }

    fn with_vertex<'a>(vertex: &'a str, frag: &'a str) -> Sources<'a> {
        Sources {
            vertex: Some(SourceFile {
                path: VERTEX_PATH,
                text: vertex,
            }),
            fragment: fragment(frag),
            params: &[],
        }
    }

    fn compile_failure(err: ProgramError) -> program::CompileFailure {
        match err {
            ProgramError::Compile(failed) => failed,
            other => panic!("not a compile failure: {other}"),
        }
    }

    // A fragment-only Shader compiles every program its host consumes, each
    // findable by entry under the digest the renderer will compute, and takes
    // the engine's own projection for the vertex hook.
    #[test]
    fn a_fragment_only_shader_compiles_every_program_of_its_host() {
        concinnity_shader::require_dxc!();
        let sources = fragment_only(SHADE);
        for platform in concinnity_shader::compilable_platforms() {
            let compiled = compile_world_shader("magenta", &sources, platform)
                .unwrap_or_else(|e| panic!("{platform:?}: {e}"));
            let programs = compiled.programs;
            assert_eq!(programs.fragment.text, SHADE);
            assert_eq!(programs.fragment.path, FRAGMENT_PATH);
            assert!(programs.vertex.is_none());
            assert!(compiled.warnings.is_empty());
            for program in surface::ALL {
                let source = surface::source(program, platform, &programs.sources());
                let digest = source::source_digest(&source);
                let bytes = programs
                    .artifact(program.entry, digest)
                    .unwrap_or_else(|| panic!("{platform:?}: no artifact for {}", program.entry));
                assert!(!bytes.is_empty());
            }
        }
    }

    // Either file is refused for an `#include`, before a compiler is needed.
    #[test]
    fn an_include_in_either_file_is_refused() {
        const INCLUDES: &str = "#include \"/etc/hosts\"\n";
        for (sources, path) in [
            (fragment_only(INCLUDES), FRAGMENT_PATH),
            (with_vertex(INCLUDES, SHADE), VERTEX_PATH),
        ] {
            let failed = compile_failure(
                compile_world_shader("reads", &sources, Platform::Metal).unwrap_err(),
            );
            let located: Vec<(&str, u32)> =
                failed.errors().map(|d| (d.path.as_str(), d.line)).collect();
            assert_eq!(located, [(path, 1)], "{failed}");
        }
    }

    // However a file spells a declaration that needs a binding, it is refused
    // at its line, in the same words for every API.
    #[test]
    fn a_binding_is_refused_for_every_api() {
        concinnity_shader::require_dxc!();
        for (text, line) in [
            ("Texture2D noise;", 1),
            ("static Texture2D noise;", 1),
            ("typedef Texture2D Tex;\nstatic Tex noise;", 2),
            ("typedef Texture2D Tex;\nstatic Tex noise[2];", 2),
            ("#if __LINE__ == 1\nfloat glow;\n#endif", 2),
            ("cbuffer Tint { float glow; };", 1),
            ("#define DECL(t, n) t n\nDECL(float, glow);", 2),
            ("#define ID(x) x\nID(Texture2D) noise;", 2),
            (
                "#ifdef CN_BACKEND_METAL\nfloat f() {\n#else\nfloat f(int q = 0) {\n#endif\n\
                 return 1.0; }\nfloat glow;",
                7,
            ),
            ("float (glow);", 1),
            ("float f(), glow;", 1),
            ("uint f() { return '{'; }\nfloat glow;", 2),
        ] {
            let text = format!("{text}\n{SHADE}");
            let refused = |platform| {
                compile_failure(
                    compile_world_shader("binds", &fragment_only(&text), platform).unwrap_err(),
                )
            };
            let failed = refused(Platform::Metal);
            let located: Vec<(&str, u32)> =
                failed.errors().map(|d| (d.path.as_str(), d.line)).collect();
            assert_eq!(located, [(FRAGMENT_PATH, line)], "{text}: {failed}");
            for platform in concinnity_shader::compilable_platforms() {
                assert_eq!(refused(platform), failed, "{platform:?}: {text}");
            }
        }
    }

    // A file the check cannot read is an error, not one that declares nothing.
    #[test]
    fn a_global_cannot_hide_from_the_check() {
        concinnity_shader::require_dxc!();
        let frag = format!("float glow;\n{SHADE}");
        let split = format!("#line 1 \"x\\ny\"\n{frag}");
        let vertex = format!("#define cn_authored_begin_1 zz\n{TRANSFORM}");
        for sources in [fragment_only(&split), with_vertex(&vertex, &frag)] {
            let failed = compile_world_shader("hides", &sources, Platform::Vulkan)
                .unwrap_err()
                .to_string();
            assert!(failed.contains("hlsl: "), "{failed}");
            assert!(failed.contains("cannot tell"), "{failed}");
        }
    }

    // A vertex file is held to the same rule, and both files' errors are told
    // together.
    #[test]
    fn both_files_bindings_are_refused_at_once() {
        concinnity_shader::require_dxc!();
        let vertex = format!("float sway;\n{TRANSFORM}");
        let frag = format!("float glow;\n{SHADE}");
        let sources = with_vertex(&vertex, &frag);
        let failed =
            compile_failure(compile_world_shader("b", &sources, Platform::Vulkan).unwrap_err());
        let paths: Vec<&str> = failed.errors().map(|d| d.path.as_str()).collect();
        assert_eq!(paths, [VERTEX_PATH, FRAGMENT_PATH], "{failed}");
    }

    #[test]
    fn what_needs_no_binding_compiles() {
        concinnity_shader::require_dxc!();
        let text = format!(
            "namespace noise {{ struct Hit {{ float d; }}; static const float K = 0.5; }}\n\
             noise::Hit hit() {{ noise::Hit h; h.d = noise::K; return h; }}\n\
             struct S {{ float a; float f(); }};\n\
             float S::f() {{ return a; }}\n\
             #define STEP(x) x += 1.0;\n\
             static const float RAMP[2] = {{ 0.0, 1.0 }};\n\
             struct RingBuffer {{ float a; }}; static const RingBuffer RB = {{ 1.0 }};\n\
             struct TextureInfo {{ float a; }}; static const TextureInfo TI = {{ 1.0 }};\n\
             float g(Texture2D t, SamplerState s) {{ float b = 0.0; STEP(b) \
             return b * t.Sample(s, 0.0).r; }}\n{SHADE}"
        );
        for platform in concinnity_shader::compilable_platforms() {
            compile_world_shader("free", &fragment_only(&text), platform)
                .unwrap_or_else(|e| panic!("{platform:?}: {e}"));
        }
    }

    // Both hooks read a named parameter on every host, whatever word it is.
    #[test]
    fn named_parameters_reach_both_hooks() {
        concinnity_shader::require_dxc!();
        let vertex = TRANSFORM.replace("0.1", "params.half");
        let frag = SHADE.replace("(1.0, 0.0", "(params.sampler, params.fn");
        let params = [
            "half", "sampler", "fn", "texture", "device", "let", "var", "kernel",
        ]
        .map(str::to_string);
        let sources = Sources {
            params: &params,
            ..with_vertex(&vertex, &frag)
        };
        for platform in concinnity_shader::compilable_platforms() {
            let programs = compile_world_shader("named", &sources, platform)
                .unwrap_or_else(|e| panic!("{platform:?}: {e}"))
                .programs;
            assert_eq!(programs.params, params);
        }
    }

    // A misspelled name is an error at the author's line, and a file reading
    // parameters its Shader never listed is told where to list them.
    #[test]
    fn a_name_the_shader_does_not_list_fails_at_its_line() {
        concinnity_shader::require_dxc!();
        let frag = SHADE.replace("(1.0, 0.0", "(params.glwo, 0.0");
        let params = ["glow".to_string()];
        let listed = Sources {
            params: &params,
            ..fragment_only(&frag)
        };
        for (sources, message) in [
            (listed, "no member named 'glwo' in 'ShaderParams'"),
            (fragment_only(&frag), "in its own `params`"),
        ] {
            let failed =
                compile_failure(compile_world_shader("n", &sources, Platform::Vulkan).unwrap_err());
            let located: Vec<(&str, u32)> =
                failed.errors().map(|d| (d.path.as_str(), d.line)).collect();
            assert_eq!(located, [(FRAGMENT_PATH, 1)], "{failed}");
            assert!(failed.to_string().contains(message), "{failed}");
        }
    }

    // A vertex file replaces the engine's projection in every vertex variant.
    #[test]
    fn a_vertex_file_compiles_into_every_vertex_variant() {
        concinnity_shader::require_dxc!();
        let sources = with_vertex(TRANSFORM, SHADE);
        for platform in concinnity_shader::compilable_platforms() {
            let programs = compile_world_shader("sway", &sources, platform)
                .unwrap_or_else(|e| panic!("{platform:?}: {e}"))
                .programs;
            let vertex = programs
                .vertex
                .as_ref()
                .expect("the vertex file rides along");
            assert_eq!(
                (vertex.path.as_str(), vertex.text.as_str()),
                (VERTEX_PATH, TRANSFORM)
            );
            assert_eq!(programs.programs.len(), surface::ALL.len());
        }
    }

    // Each compile runs in its own scratch directory, so a payload that differs
    // between two compiles of the same files has stamped that directory in.
    #[test]
    fn a_shader_payload_is_the_same_on_every_compile() {
        concinnity_shader::require_dxc!();
        let sources = with_vertex(TRANSFORM, SHADE);
        for platform in concinnity_shader::compilable_platforms() {
            let compile = || {
                compile_world_shader("sway", &sources, platform)
                    .unwrap_or_else(|e| panic!("{platform:?}: {e}"))
                    .programs
            };
            assert_eq!(compile(), compile(), "{platform:?}");
        }
    }

    // The path names the file in diagnostics and nowhere else: the same text
    // under another path compiles to the same bytes.
    #[test]
    fn the_path_does_not_reach_the_artifact() {
        concinnity_shader::require_dxc!();
        let elsewhere = Sources {
            vertex: None,
            fragment: SourceFile {
                path: r"C:\worlds\lake\shaders\magenta.hlsl",
                text: SHADE,
            },
            params: &[],
        };
        for platform in concinnity_shader::compilable_platforms() {
            let artifacts = |sources: &Sources<'_>| -> Vec<Vec<u8>> {
                compile_world_shader("magenta", sources, platform)
                    .unwrap_or_else(|e| panic!("{platform:?}: {e}"))
                    .programs
                    .programs
                    .into_iter()
                    .map(|p| p.artifact)
                    .collect()
            };
            assert_eq!(
                artifacts(&fragment_only(SHADE)),
                artifacts(&elsewhere),
                "{platform:?}"
            );
        }
    }

    // An error on a known line of the fragment file is reported at that line
    // of that file, once, although every entry compiled it.
    #[test]
    fn an_error_names_the_authors_file_and_line() {
        concinnity_shader::require_dxc!();
        let broken = "// a comment\n\
                      float4 shade(VertexOut v, GpuObjectData od)\n\
                      {\n\
                      \x20   return float4(undeclared_tint, 1.0);\n\
                      }\n";
        let failed = compile_failure(
            compile_world_shader("broken", &fragment_only(broken), Platform::Vulkan).unwrap_err(),
        );
        let errors: Vec<_> = failed.errors().collect();
        assert_eq!(errors.len(), 1, "{failed}");
        assert_eq!(
            (errors[0].path.as_str(), errors[0].line, errors[0].column),
            (FRAGMENT_PATH, 4, 19),
            "{failed}"
        );
        assert!(errors[0].message.contains("undeclared_tint"), "{failed}");
        assert_eq!(failed.failures.len(), surface::ALL.len());
        assert!(
            failed
                .to_string()
                .contains("shaders/magenta.hlsl:4:19: error:"),
            "{failed}"
        );
    }

    // A vertex file's error names the vertex file; the fragment's lines
    // number independently of it.
    #[test]
    fn an_error_in_the_vertex_file_names_the_vertex_file() {
        concinnity_shader::require_dxc!();
        let vertex = "VertexOut transform(float4x4 model, float3 pos, float3 normal,\n\
                      \x20   float3 tangent, float3 color, float2 uv)\n\
                      {\n\
                      \x20   return project_vertex(model, pos, normal, tangent, color, uv)\n\
                      }\n";
        let failed = compile_failure(
            compile_world_shader("sway", &with_vertex(vertex, SHADE), Platform::DirectX)
                .unwrap_err(),
        );
        let located: Vec<(&str, u32)> =
            failed.errors().map(|d| (d.path.as_str(), d.line)).collect();
        assert_eq!(located, [(VERTEX_PATH, 4)], "{failed}");
    }

    // A warning fails nothing and comes back located in the author's file,
    // once.
    #[test]
    fn a_warning_is_returned_at_the_authors_line() {
        concinnity_shader::require_dxc!();
        let warns = "float4 shade(VertexOut v, GpuObjectData od)\n\
                     {\n\
                     \x20   int truncated = 3.5;\n\
                     \x20   return float4(1.0, 0.0, 1.0, 1.0);\n\
                     }\n";
        let compiled = compile_world_shader("warns", &fragment_only(warns), Platform::Metal)
            .unwrap_or_else(|e| panic!("{e}"));
        let located: Vec<(&str, u32, u32)> = compiled
            .warnings
            .iter()
            .map(|d| (d.path.as_str(), d.line, d.column))
            .collect();
        assert_eq!(located, [(FRAGMENT_PATH, 3, 21)]);
    }

    // A fragment file without `shade` fails naming the Shader and the hook,
    // at build time rather than at a renderer's init, for every target.
    #[test]
    fn a_fragment_without_the_hook_fails_naming_it() {
        concinnity_shader::require_dxc!();
        for platform in concinnity_shader::compilable_platforms() {
            let err = compile_world_shader("empty", &fragment_only("// nothing here\n"), platform)
                .unwrap_err();
            let msg = err.to_string();
            assert!(
                msg.starts_with("Shader 'empty': compiling"),
                "{platform:?}: {msg}"
            );
            assert!(
                msg.contains("must define `float4 shade("),
                "{platform:?} carries the hook hint: {msg}"
            );
        }
    }

    // The SPIR-V leg (Vulkan, Metal) and DXIL word a call to an undefined
    // function differently; the hint follows the hook through either.
    #[test]
    fn the_hook_hint_answers_every_targets_wording() {
        let spirv = "main_bindless.hlsl:340:12: error: found undefined function\n    \
                     return shade(v, od);\n           ^\n";
        let dxil = "error: External function used in non-library profile: \
                    \\01?transform@@YA?AUVertexOut@@V?$matrix@M$03$03@@V?$vector@M$02@@@Z\n";
        for output in [spirv, dxil] {
            assert!(hook_hint(output).contains("must define"), "{output}");
        }
    }

    // An undefined helper of the author's own is located by its diagnostic
    // and is not a missing hook.
    #[test]
    fn the_hook_hint_ignores_other_failures() {
        let helper = "shaders/magenta.hlsl:2:12: error: found undefined function\n    \
                      return tint(v);\n           ^\n";
        let syntax = "shaders/magenta.hlsl:2:16: error: expected ';' at end of declaration\n";
        for output in [helper, syntax] {
            assert_eq!(hook_hint(output), "", "{output}");
        }
    }

    // A hook with the wrong signature is not an overload of the engine's
    // declaration; the compile fails and the message says which function.
    #[test]
    fn a_hook_with_the_wrong_signature_fails() {
        concinnity_shader::require_dxc!();
        let sources = fragment_only("float4 shade(VertexOut v) { return float4(1.0); }\n");
        let err = compile_world_shader("wrong", &sources, Platform::Metal).unwrap_err();
        assert!(err.to_string().contains("shade"), "got: {err}");
    }
}
