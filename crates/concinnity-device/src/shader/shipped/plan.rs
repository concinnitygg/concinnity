//! Planning and compiling the programs an export ships.

use concinnity_core::platform::Platform;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::shader::source::source_digest;
use concinnity_shader::HlslTarget;

use super::format::ShippedSet;
use super::{Shipped, lookup};
use crate::shader::world_programs::WorldPrograms;

/// Compile every engine program for `platforms`, and what `world` leaves a
/// player to compile, into the file an export ships, returning its bytes and
/// how many artifacts it holds.
///
/// # Errors
///
/// When this build cannot plan for one of `platforms`, or a program fails to
/// compile, including when its toolchain is missing.
pub fn precompile_shipped_shaders(
    platforms: &[Platform],
    world: &WorldPrograms,
) -> Result<(Vec<u8>, usize), String> {
    use rayon::prelude::*;
    let mut set = ShippedSet::default();
    for &platform in platforms {
        let failed = |e: RenderError| format!("{}: {e}", platform.key());
        let mut plan = plan(platform).map_err(failed)?;
        plan.extend(world_plan(platform, world).map_err(failed)?);
        let compiled: Vec<RenderResult<Vec<u8>>> = plan
            .par_iter()
            .map(|planned| planned.compile().map_err(|e| e.context(&planned.label)))
            .collect();
        for (planned, bytes) in plan.into_iter().zip(compiled) {
            let digest = source_digest(&planned.source);
            set.insert(platform, planned.name, digest, bytes.map_err(failed)?);
        }
    }
    Ok((set.encode(), set.len()))
}

// The browser player's programs. Every build with a native backend can plan
// for the web, whichever one it renders with.
const WEBGPU: crate::shader::builtin::Backend = crate::shader::builtin::Backend {
    platform: Platform::WebGpu,
    target: |_| HlslTarget::cooked(Platform::WebGpu),
};

// What `world`'s cooked programs leave a player on `platform` to compile: the
// MSL the cook stores for Metal. Every other backend loads the cook's artifact.
#[cfg(backend_metal)]
fn world_plan(platform: Platform, world: &WorldPrograms) -> RenderResult<Vec<Planned>> {
    if platform == Platform::Metal {
        crate::metal::world_msl::shipped_plan(world)
    } else {
        Ok(Vec::new())
    }
}

#[cfg(not(backend_metal))]
#[expect(
    clippy::unnecessary_wraps,
    reason = "matches the Metal version, which can fail"
)]
fn world_plan(_platform: Platform, _world: &WorldPrograms) -> RenderResult<Vec<Planned>> {
    Ok(Vec::new())
}

// Every engine artifact `platform`'s backend fetches by name, as a player
// assembles it.
pub(crate) fn plan(platform: Platform) -> RenderResult<Vec<Planned>> {
    if platform == Platform::WebGpu {
        return Ok(WEBGPU.plan(&concinnity_engine::render::shader::programs::web::TABLE));
    }
    #[cfg(backend_metal)]
    if platform == Platform::Metal {
        return Ok(crate::metal::builtin_shaders::shipped_plan());
    }
    #[cfg(backend_dx)]
    if platform == Platform::DirectX {
        return Ok(crate::directx::builtin_shaders::shipped_plan());
    }
    #[cfg(backend_vk)]
    if platform == Platform::Vulkan {
        return Ok(crate::vulkan::builtin_shaders::shipped_plan());
    }
    Err(RenderError::Other(format!(
        "this build has no backend for {}",
        platform.key()
    )))
}

/// One artifact as a player fetches it: the name it is looked up by, the exact
/// source a shipped copy must have been compiled from, and how that source
/// compiles. For a built-in program, a native backend's runtime fetch and an
/// export's precompile both build it through the same constructor, so the two
/// cannot key different text; the WebGPU backend checks a shipped program against
/// the engine's own assembly instead, which a test holds to the same text.
pub(crate) struct Planned {
    pub(crate) name: String,
    /// What errors call it.
    pub(crate) label: String,
    pub(crate) source: String,
    pub(crate) compile: Compile,
}

/// How a planned artifact's source compiles.
#[derive(Clone, Copy)]
pub(crate) enum Compile {
    /// One HLSL entry through dxc to `target`.
    Hlsl {
        file: &'static str,
        entry: &'static str,
        target: HlslTarget,
    },
    /// MSL text through the Metal toolchain to a metallib.
    #[cfg(backend_metal)]
    Msl,
}

impl Planned {
    /// The copy of this artifact an export shipped for `platform`, if any.
    pub(crate) fn shipped(&self, platform: Platform) -> Option<Shipped<'static>> {
        lookup(platform, &self.name)
    }

    /// Compile the source, bypassing every cache.
    pub(crate) fn compile(&self) -> RenderResult<Vec<u8>> {
        match self.compile {
            Compile::Hlsl {
                file,
                entry,
                target,
            } => crate::shader::compile::compile(file, entry, &self.source, target),
            #[cfg(backend_metal)]
            Compile::Msl => crate::metal::msl_cache::compile_to_metallib(&self.source),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The browser player's plan is the WebGPU table's programs, assembled for
    // WebGPU, whatever backend this build itself renders with.
    #[test]
    fn the_web_plan_is_the_webgpu_table_assembled_for_webgpu() {
        let plan = plan(Platform::WebGpu).expect("every build can plan for the web");
        let names: Vec<_> = plan.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "fullscreen_vert.hlsl",
                "composite_frag.hlsl",
                "text_vert.hlsl",
                "text_frag.hlsl",
                "cull_early.hlsl",
                "cull_shadow.hlsl",
                "cull_scan.hlsl",
                "cull_scatter.hlsl",
                "main_bindless_vert.hlsl",
                "main_bindless_frag.hlsl",
                "shadow_vert_bindless.hlsl",
                "light_cull.hlsl",
                "sky_vert.hlsl",
                "sky_frag.hlsl",
                "hiz_init_single.hlsl",
                "hiz_downsample.hlsl",
            ]
        );
        assert!(
            plan.iter()
                .all(|p| p.source.starts_with("#define CN_BACKEND_WEBGPU 1\n"))
        );
        // The browser checks a shipped program against the engine's own
        // assembly, so the export must digest the same text.
        let table = &concinnity_engine::render::shader::programs::web::TABLE;
        for (planned, program) in plan.iter().zip(table.programs()) {
            assert_eq!(
                planned.source,
                program.at(false).assemble(Platform::WebGpu),
                "{}",
                planned.name
            );
        }
    }

    // The file an export ships holds one artifact per planned program, under
    // the names the player looks them up by.
    #[test]
    fn the_shipped_file_holds_every_planned_web_program() {
        concinnity_shader::require_tint!();
        let (bytes, count) =
            precompile_shipped_shaders(&[Platform::WebGpu], &WorldPrograms::default())
                .expect("the web programs compile");
        let plan = plan(Platform::WebGpu).expect("the web plan");
        assert_eq!(count, plan.len());
        let artifacts =
            super::super::format::decode(&bytes, crate::shader::stamp::SHIPPED_SHADER_STAMP)
                .expect("the shipped file decodes");
        let mut shipped: Vec<_> = artifacts.keys().cloned().collect();
        let mut planned: Vec<_> = plan
            .iter()
            .map(|p| (Platform::WebGpu.key().to_string(), p.name.clone()))
            .collect();
        shipped.sort_unstable();
        planned.sort_unstable();
        assert_eq!(shipped, planned);
    }

    // Each web program compiles to WGSL text naming its entry point, at the
    // offsets its layout was checked at.
    #[test]
    fn the_web_programs_compile_to_wgsl() {
        concinnity_shader::require_tint!();
        let table = &concinnity_engine::render::shader::programs::web::TABLE;
        let plan = plan(Platform::WebGpu).expect("the web plan");
        for (planned, program) in plan.iter().zip(table.programs()) {
            let wgsl = planned.compile().expect("the program compiles for WebGPU");
            let text = String::from_utf8(wgsl).expect("WGSL is text");
            assert!(
                text.contains(&format!("fn {}(", program.entry)),
                "{}: {text}",
                planned.name
            );
            // Tint moves a member below WGSL's alignment with `@align`, which
            // would leave the layout the guard checked behind.
            assert!(!text.contains("@align"), "{}: {text}", planned.name);
        }
    }
}
