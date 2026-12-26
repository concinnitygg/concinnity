use concinnity_core::platform::PlatformSet;
use concinnity_engine::components::{Shader, ShaderPrograms, ShaderStage};
use concinnity_engine::render::shader::programs::surface::Sources;
use concinnity_engine::render::shader::source::SourceFile;

use crate::asset::BuildCtx;
use crate::compile::shader::{compile_world_shader, read_shader_source};

// The on-disk path the build reads a declared source path from.
pub(super) fn resolve_source_path_for(
    raw: &str,
    ctx: &BuildCtx<'_>,
) -> std::io::Result<std::path::PathBuf> {
    concinnity_host::store::source::resolve(raw, ctx.root)
}

// The declared path of one of the Shader's files, straight from the args.
fn declared_path(args: &serde_json::Value, stage: ShaderStage) -> Option<String> {
    let field = match stage {
        ShaderStage::Vertex => "vertex",
        ShaderStage::Fragment => "fragment",
    };
    args.get(field)
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

// A Shader's compiled programs, or an error naming what this host is missing.
fn world_shader_programs(
    name: &str,
    sources: &Sources<'_>,
    targets: PlatformSet,
    have_compiler: bool,
) -> std::io::Result<ShaderPrograms> {
    let owner = format!("Shader '{name}'");
    crate::compile::program::require_compiler(&owner, have_compiler)?;
    crate::compile::program::for_each_target(
        &owner,
        targets,
        |platform| Ok(compile_world_shader(name, sources, platform)?.programs),
        |shader: &mut ShaderPrograms| &mut shader.programs,
    )
}

impl crate::asset::BuildAsset for Shader {
    // Read the declared files and compile every program each target backend
    // consumes into one container: a Shader is one asset with one payload, so its
    // programs load and unload together.
    fn compile_payload(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> std::io::Result<Vec<u8>> {
        let fragment_raw = declared_path(args, ShaderStage::Fragment).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "Shader '{}': no `fragment` file declared (set it to a `.hlsl` path \
                     defining `shade`)",
                    ctx.name
                ),
            )
        })?;
        let fragment = read_shader_source(&resolve_source_path_for(&fragment_raw, ctx)?)?;
        let vertex_raw = declared_path(args, ShaderStage::Vertex);
        let vertex = vertex_raw
            .as_deref()
            .map(|raw| read_shader_source(&resolve_source_path_for(raw, ctx)?))
            .transpose()?;
        let params = crate::authoring::material_params::names(args);
        // Diagnostics name each file as the world declared it.
        let sources = Sources {
            vertex: vertex_raw
                .as_deref()
                .zip(vertex.as_deref())
                .map(|(path, text)| SourceFile { path, text }),
            fragment: SourceFile {
                path: &fragment_raw,
                text: &fragment,
            },
            params: &params,
        };
        let programs = world_shader_programs(
            ctx.name,
            &sources,
            ctx.targets,
            concinnity_shader::dxc_available(),
        )?;
        programs.encode().map_err(|e| {
            std::io::Error::other(format!("Asset '{}': shader payload encode: {e}", ctx.name))
        })
    }

    // The same files compile to SPIR-V on one backend, a DXIL container on
    // another and MSL text on the third, so the target belongs in the cache key.
    fn target_key(ctx: &BuildCtx<'_>) -> Option<String> {
        Some(ctx.targets.key())
    }

    // The payload carries the Shader's name for diagnostics.
    fn dependency_args(_: &serde_json::Value, ctx: &BuildCtx<'_>) -> Vec<serde_json::Value> {
        vec![serde_json::json!({"name": ctx.name})]
    }

    // Only the declared files are read, each under the build's root.
    fn source_files(args: &serde_json::Value, ctx: &BuildCtx<'_>) -> crate::asset::SourceFiles {
        use crate::asset::SourceFiles;
        let mut inputs = Vec::new();
        for stage in [ShaderStage::Vertex, ShaderStage::Fragment] {
            let Some(raw) = declared_path(args, stage) else {
                continue;
            };
            inputs.extend(concinnity_host::store::source::find_existing(
                &raw, ctx.root,
            ));
        }
        SourceFiles::Only(inputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::{BuildAsset, SourceFiles};
    use concinnity_core::platform::Platform;

    fn ctx() -> BuildCtx<'static> {
        with_root(None)
    }

    fn with_root(root: Option<&concinnity_host::store::source::Root>) -> BuildCtx<'_> {
        BuildCtx::new("s", PlatformSet::single(Platform::Metal), root, &[])
    }

    fn args(fragment: &str) -> serde_json::Value {
        serde_json::json!({ "fragment": fragment })
    }

    // A Shader that has to be compiled on a host with no compiler is an error
    // naming the Shader, not a payload that quietly renders as something else.
    // The message carries the resolver's own reason, so it says what to install.
    #[test]
    fn a_shader_needing_a_compiler_fails_when_there_is_none() {
        let sources = Sources {
            vertex: Some(SourceFile {
                path: "v.hlsl",
                text: "VertexOut transform() {}",
            }),
            fragment: SourceFile {
                path: "f.hlsl",
                text: "float4 shade() { return float4(1.0); }",
            },
            params: &[],
        };
        let err = world_shader_programs("wall", &sources, Platform::Metal.into(), false)
            .expect_err("no compiler is an error");

        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        let message = err.to_string();
        assert!(message.contains("wall"), "{message}");
        assert!(
            message.contains("compiled payload") || message.contains("dxc"),
            "{message}"
        );
    }

    // One payload carries every target's programs, each found under the digest
    // that target's renderer computes, so a blob plays on whichever backend a
    // launch selects.
    #[test]
    fn a_shader_cooked_for_several_targets_carries_each_targets_programs() {
        use concinnity_core::platform::{Platform, PlatformSet};
        use concinnity_engine::render::shader::programs::surface;
        use concinnity_engine::render::shader::source::source_digest;

        concinnity_shader::require_dxc!();
        let sources = Sources {
            vertex: None,
            fragment: SourceFile {
                path: "f.hlsl",
                text: "float4 shade(VertexOut v, GpuObjectData od) { return 1.0; }\n",
            },
            params: &[],
        };
        let targets: PlatformSet = [Platform::Metal, Platform::Vulkan].into_iter().collect();
        let programs = world_shader_programs("both", &sources, targets, true).unwrap();
        assert_eq!(programs.programs.len(), 2 * surface::ALL.len());
        for platform in targets.iter() {
            for program in surface::ALL {
                let source = surface::source(program, platform, &programs.sources());
                assert!(
                    programs
                        .artifact(program.entry, source_digest(&source))
                        .is_some(),
                    "{platform:?}: no artifact for {}",
                    program.entry
                );
            }
        }
    }

    // The payload names its Shader, so two Shaders over the same files do not
    // share one.
    #[test]
    fn a_shader_keys_on_its_name() {
        let named = |name| {
            let ctx = BuildCtx::new(name, PlatformSet::single(Platform::Metal), None, &[]);
            Shader::dependency_args(&args("f.hlsl"), &ctx)
        };
        assert_ne!(named("wall"), named("floor"));
    }

    // A declared path names a file under the build's root; with no root it is
    // left as authored.
    #[test]
    fn a_declared_path_resolves_under_the_root() {
        let dir = std::path::Path::new("/cn-none/p");
        let root = concinnity_host::store::source::Root::at(dir);
        assert_eq!(
            resolve_source_path_for("shaders/x.hlsl", &with_root(Some(&root))).unwrap(),
            dir.join("shaders/x.hlsl")
        );
        assert!(resolve_source_path_for("../x.hlsl", &with_root(Some(&root))).is_err());
        assert_eq!(
            resolve_source_path_for("shaders/x.hlsl", &ctx()).unwrap(),
            std::path::Path::new("shaders/x.hlsl")
        );
    }

    // The fragment file is the one required input: without it there is no
    // `shade`, and the error says which field to set.
    #[test]
    fn no_fragment_file_is_a_hard_error() {
        let err = Shader::compile_payload(&serde_json::json!({}), &ctx()).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(
            err.to_string().contains("no `fragment` file declared"),
            "got: {err}"
        );
        let err = Shader::compile_payload(&args(""), &ctx()).unwrap_err();
        assert!(
            err.to_string().contains("no `fragment` file declared"),
            "got: {err}"
        );
    }

    // A missing file fails at the read, naming the path, before any compiler
    // runs.
    #[test]
    fn a_missing_file_names_the_path() {
        let err = Shader::compile_payload(&args("/no/such/user.hlsl"), &ctx()).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(err.to_string().contains("/no/such/user.hlsl"), "got: {err}");

        let both = serde_json::json!({"vertex": "/no/such/v.hlsl", "fragment": "/no/such/f.hlsl"});
        let dir = tempfile::tempdir().unwrap();
        let frag = dir.path().join("f.hlsl");
        std::fs::write(&frag, "// f").unwrap();
        let mut both = both;
        both["fragment"] = serde_json::Value::String(frag.to_string_lossy().into_owned());
        let err = Shader::compile_payload(&both, &ctx()).unwrap_err();
        assert!(err.to_string().contains("/no/such/v.hlsl"), "got: {err}");
    }

    #[test]
    fn source_files_reports_the_declared_files_once_they_exist_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let frag = dir.path().join("f.hlsl");
        let vert = dir.path().join("v.hlsl");
        let raw_f = frag.to_string_lossy().into_owned();
        let raw_v = vert.to_string_lossy().into_owned();
        let both = serde_json::json!({"vertex": raw_v, "fragment": raw_f});
        // Nothing on disk yet: an empty set, since there is no input to hash.
        assert_eq!(
            Shader::source_files(&both, &ctx()),
            SourceFiles::Only(Vec::new())
        );
        std::fs::write(&frag, "// f").unwrap();
        assert_eq!(
            Shader::source_files(&both, &ctx()),
            SourceFiles::Only(vec![frag.clone()])
        );
        std::fs::write(&vert, "// v").unwrap();
        assert_eq!(
            Shader::source_files(&both, &ctx()),
            SourceFiles::Only(vec![vert, frag])
        );
        // A Shader declaring nothing hashes nothing.
        assert_eq!(
            Shader::source_files(&serde_json::json!({}), &ctx()),
            SourceFiles::Only(Vec::new())
        );
        // The same files compile to different artifacts per backend.
        let metal = PlatformSet::single(Platform::Metal);
        assert_eq!(
            Shader::target_key(&BuildCtx::new("test", metal, None, &[])),
            Some(metal.key())
        );
    }
}
