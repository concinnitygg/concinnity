//! The WebGPU backend's programs: WGSL an export compiled ahead of time, made
//! into shader modules.

use concinnity_core::platform::Platform;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::shader::programs::{ShaderProgram, shared};
use concinnity_engine::render::shader::source::source_digest;

use crate::shader::shipped::Shipped;

/// The shader modules the frame draws with.
pub(super) struct Programs {
    pub(super) fullscreen_vert: wgpu::ShaderModule,
    pub(super) composite_frag: wgpu::ShaderModule,
    pub(super) text_vert: wgpu::ShaderModule,
    pub(super) text_frag: wgpu::ShaderModule,
}

impl Programs {
    /// Make each program into a module from the WGSL `artifact` finds for its
    /// artifact name. `refusal` is why the shipped shader file was refused, if
    /// it was, which is then why a program is missing.
    ///
    /// # Errors
    ///
    /// Returns an error if a program was not shipped, was compiled from other
    /// source than this build assembles, or is not text.
    pub(super) fn load<'a>(
        device: &wgpu::Device,
        artifact: impl Fn(&str) -> Option<Shipped<'a>>,
        refusal: Option<&str>,
    ) -> RenderResult<Self> {
        let module = |program| shipped_module(device, program, &artifact, refusal);
        Ok(Self {
            fullscreen_vert: module(&shared::FULLSCREEN_VERT)?,
            composite_frag: module(&shared::COMPOSITE_FRAG)?,
            text_vert: module(&shared::TEXT_VERT)?,
            text_frag: module(&shared::TEXT_FRAG)?,
        })
    }
}

/// The shader module of the WGSL `artifact` finds for `program`, as
/// [`Programs::load`] makes its own.
///
/// # Errors
///
/// Returns an error if the program was not shipped, was compiled from other
/// source than this build assembles, or is not text.
pub(super) fn shipped_module<'a>(
    device: &wgpu::Device,
    program: &ShaderProgram,
    artifact: &impl Fn(&str) -> Option<Shipped<'a>>,
    refusal: Option<&str>,
) -> RenderResult<wgpu::ShaderModule> {
    let wgsl = shipped_wgsl(program, artifact, refusal)?;
    Ok(device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(program.label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    }))
}

// The WGSL shipped for `program`, refused when it was compiled from other
// source than this build assembles for WebGPU.
fn shipped_wgsl<'a>(
    program: &ShaderProgram,
    artifact: &impl Fn(&str) -> Option<Shipped<'a>>,
    refusal: Option<&str>,
) -> RenderResult<&'a str> {
    let variant = program.at(false);
    let name = variant.artifact_name();
    let (digest, bytes) = artifact(&name).ok_or_else(|| {
        RenderError::ShaderCompile(match refusal {
            Some(why) => format!("{name}: the shipped shader file was refused: {why}"),
            None => format!("{name}: the export shipped no WebGPU program"),
        })
    })?;
    if digest != source_digest(&variant.assemble(Platform::WebGpu)) {
        return Err(RenderError::ShaderCompile(format!(
            "{name}: shipped from other shader source than this build's"
        )));
    }
    std::str::from_utf8(bytes).map_err(|e| {
        RenderError::ShaderCompile(format!("{name}: the shipped WGSL is not text: {e}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(program: &ShaderProgram) -> u64 {
        source_digest(&program.at(false).assemble(Platform::WebGpu))
    }

    #[test]
    fn a_program_is_found_by_its_artifact_name_and_source() {
        let program = &shared::COMPOSITE_FRAG;
        let found = shipped_wgsl(
            program,
            &|name: &str| {
                (name == "composite_frag.hlsl")
                    .then_some((digest(program), b"fn f() {}".as_slice()))
            },
            None,
        );
        assert_eq!(found.ok(), Some("fn f() {}"));
    }

    // Each refusal names the program, since the export is what has to change.
    #[test]
    fn a_missing_stale_or_binary_program_is_refused() {
        let program = &shared::COMPOSITE_FRAG;
        let refused = |artifact: &dyn Fn(&str) -> Option<Shipped<'static>>| {
            let error = shipped_wgsl(program, &artifact, None).expect_err("refused");
            assert!(error.to_string().contains("composite_frag.hlsl"), "{error}");
            error.to_string()
        };
        assert!(refused(&|_| None).contains("shipped no WebGPU program"));
        assert!(refused(&|_| Some((digest(program) ^ 1, b"".as_slice()))).contains("other shader"));
        assert!(refused(&|_| Some((digest(program), [0xFF].as_slice()))).contains("not text"));
    }

    // A program missing because the whole file was refused says so.
    #[test]
    fn a_program_missing_from_a_refused_file_gives_the_refusal() {
        let error = shipped_wgsl(
            &shared::COMPOSITE_FRAG,
            &|_| None,
            Some("stamped elsewhere"),
        )
        .expect_err("refused");
        assert!(
            error.to_string().contains("refused: stamped elsewhere"),
            "{error}"
        );
    }
}
