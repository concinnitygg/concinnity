// The scene programs compiled to WGSL, which the WGSL leg refuses wherever a
// browser would (see concinnity-shader's `browser`). These need dxc and Tint,
// and skip without them.

use concinnity_core::platform::Platform;
use concinnity_engine::render::shader::programs::web;
use concinnity_shader::HlslTarget;
use rayon::prelude::*;

#[test]
fn every_scene_program_compiles_to_wgsl_every_browser_takes() {
    concinnity_shader::require_tint!();
    let work = crate::shader::compiler_work::dir().expect("compiler work dir");
    let variants: Vec<_> = web::SCENE.variants().collect();
    let failures: Vec<String> = variants
        .par_iter()
        .filter_map(|variant| {
            let job = concinnity_shader::HlslJob {
                source: &variant.assemble(Platform::WebGpu),
                file_name: variant.program.file,
                entry: variant.program.entry,
                target: HlslTarget::Wgsl,
            };
            concinnity_shader::compile(&job, work.path())
                .err()
                .map(|e| format!("{}: {e}", variant.artifact_name()))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
