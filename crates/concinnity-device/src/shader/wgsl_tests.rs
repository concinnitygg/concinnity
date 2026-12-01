// The scene programs compiled to WGSL and checked for what a browser refuses
// on a device with no optional features: immediates (a push constant left as
// one), an `enable` extension, a pointer into a uniform buffer passed to a
// function, which Firefox's front end refuses, and a bind group past the four
// a device offers or one sharing the push group. These need dxc and Tint, and
// skip without them.

use concinnity_core::platform::Platform;
use concinnity_engine::render::shader::programs::web;
use concinnity_shader::{HlslTarget, PUSH_CONSTANT_GROUP};
use rayon::prelude::*;

// A device's bind groups without optional limits.
const BIND_GROUPS: u32 = 4;

// What WGSL text carries that some browser refuses on a device without
// features, and why.
fn refusal(wgsl: &str) -> Option<&'static str> {
    if wgsl.contains("var<immediate>") {
        Some("an immediate, which a browser takes only behind a feature")
    } else if wgsl
        .lines()
        .any(|line| line.trim_start().starts_with("enable "))
    {
        Some("an extension, which needs a device feature")
    } else if wgsl.contains("ptr<uniform") {
        Some("a pointer to a uniform buffer passed to a function, which Firefox refuses")
    } else if bindings(wgsl).any(|(group, _)| group >= BIND_GROUPS) {
        Some("a bind group past the four a device offers")
    } else if bindings(wgsl).any(|(group, binding)| group == PUSH_CONSTANT_GROUP && binding != 0) {
        Some("a binding in the push group beside the push constants")
    } else {
        None
    }
}

// Every `@group(g) @binding(b)` the text declares.
fn bindings(wgsl: &str) -> impl Iterator<Item = (u32, u32)> + '_ {
    wgsl.split("@group(").skip(1).filter_map(|rest| {
        let (group, rest) = rest.split_once(')')?;
        let binding = rest
            .trim_start()
            .strip_prefix("@binding(")?
            .split(')')
            .next()?;
        Some((group.parse().ok()?, binding.parse().ok()?))
    })
}

#[test]
fn every_scene_program_compiles_to_wgsl_every_browser_takes() {
    concinnity_shader::require_tint!();
    let work = crate::shader::compiler_work::dir().expect("compiler work dir");
    let variants: Vec<_> = web::SCENE.variants().collect();
    let failures: Vec<String> = variants
        .par_iter()
        .filter_map(|variant| {
            let name = variant.artifact_name();
            let job = concinnity_shader::HlslJob {
                source: &variant.assemble(Platform::WebGpu),
                file_name: variant.program.file,
                entry: variant.program.entry,
                target: HlslTarget::Wgsl,
            };
            match concinnity_shader::compile(&job, work.path()) {
                Ok(wgsl) => {
                    let wgsl = String::from_utf8_lossy(&wgsl);
                    refusal(&wgsl).map(|why| format!("{name}: {why}"))
                }
                Err(e) => Some(format!("{name}: {e}")),
            }
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn what_a_browser_refuses_is_named() {
    assert!(refusal("var<immediate> p : P;").is_some());
    assert!(refusal("enable subgroups;\nfn f() {}").is_some());
    assert!(refusal("fn f(m : ptr<uniform, mat4x4<f32>>) {}").is_some());
    assert!(refusal("enable f16;").is_some());
    assert_eq!(refusal("struct F { fog_enable : u32 }"), None);
    assert!(refusal("@group(4) @binding(0) var t : texture_2d<f32>;").is_some());
    assert!(refusal("@group(3) @binding(1) var t : texture_2d<f32>;").is_some());
    assert_eq!(refusal("@group(3) @binding(0) var<uniform> p : P;"), None);
    assert_eq!(
        refusal("@group(0) @binding(7) var t : texture_2d<f32>;"),
        None
    );
}
