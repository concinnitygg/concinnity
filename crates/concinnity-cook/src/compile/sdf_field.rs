//! Compiling an `SdfVolume`'s authored distance field into every entry the
//! volume draws with.
//!
//! Every other engine shader is the engine's own, compiled on first use or by
//! export. This one is only complete once a world authors the field that goes
//! in the middle of the template, so it compiles here, where a shipped player
//! never needs a compiler of its own. Each family's source is assembled with the
//! field spliced at its marker and compiled for the host's target (see
//! `program`).
//!
//! Shared by the payload build and by `cn run -f`'s hot reload, so an edit
//! recompiles through exactly the path the cook took.

use concinnity_core::platform::Platform;
use concinnity_engine::components::ShaderSource;
use concinnity_engine::render::sdf::programs::SdfPrograms;
use concinnity_engine::render::shader::programs::raymarch::{self, Family};
use concinnity_engine::render::shader::source::SourceFile;
use concinnity_shader::diagnostics::Diagnostic;

use crate::compile::program::{self, ProgramError};

/// A field's compiled programs, and what the compiler warned of.
#[derive(Debug)]
pub struct CompiledField {
    /// The payload the renderer loads.
    pub programs: SdfPrograms,
    /// Every located warning, each once, in the order first reported.
    pub warnings: Vec<Diagnostic>,
}

/// Compile every entry a volume with these flags draws with, from `field`.
///
/// The field's text is fenced by `#line` directives naming its
/// [`SourceFile::path`], so a diagnostic in the field carries that path
/// verbatim and one in the engine's template carries `raymarch.hlsl`. A
/// function the template calls with the wrong signature errors in the
/// template, and the note under it names the field's own line. The path is
/// part of the assembled text and so of every artifact's source digest.
///
/// # Errors
///
/// Returns an error if the field names another file or declares what would need
/// a binding, or an entry fails to compile. The error names the volume and the
/// entries and carries the compiler's own diagnostics: a
/// field with a syntax error, or one missing a function the template calls, has
/// to fail the build here, where the message can point at it, rather than at a
/// renderer's init on someone else's machine.
pub fn compile_sdf_field(
    name: &str,
    field: SourceFile<'_>,
    platform: Platform,
    volumetric: bool,
    cast_shadows: bool,
) -> Result<CompiledField, ProgramError> {
    let owner = format!("SdfVolume '{name}'");
    program::check_authored(&owner, [field])?;
    let marked = program::marked(field, 0);
    let marked = SourceFile {
        text: &marked,
        ..field
    };
    let sources: Vec<(Family, String, String)> = raymarch::families(volumetric, cast_shadows)
        .map(|family| {
            (
                family,
                raymarch::source(family, platform, field),
                raymarch::source(family, platform, marked),
            )
        })
        .collect();
    let jobs: Vec<program::Job<'_>> = sources
        .iter()
        .flat_map(|(family, source, marked)| {
            raymarch::ALL
                .iter()
                .filter(move |p| p.family == *family)
                .map(move |p| program::Job {
                    file: raymarch::FILE,
                    entry: p.entry,
                    source,
                    marked,
                })
        })
        .collect();
    let compiled = program::compile_all(
        &owner,
        &format!("sdf-{name}"),
        &jobs,
        platform,
        &program::FIELD_ADVICE,
        field_hint,
    )?;
    Ok(CompiledField {
        programs: SdfPrograms {
            field: ShaderSource {
                path: field.path.to_string(),
                text: field.text.to_string(),
            },
            programs: compiled.programs,
        },
        warnings: compiled.warnings,
    })
}

// A call to a function the field never defined gets the field's signatures;
// every other failure (a syntax error, no compiler) carries its own remedy.
fn field_hint(diagnostic: &str) -> &'static str {
    if program::calls_undefined(diagnostic, &["map", "shade", "sampleVolume"]) {
        "\nAn SdfVolume's field must define `float map(float3 p, SdfParams params, \
             float time)` and `SdfSurface shade(float3 p, float3 normal, SdfParams \
             params, float time, float2 frag_uv)`, or `VolumeSample sampleVolume(float3 \
             p, SdfParams params, float time)` for a volumetric volume."
    } else {
        ""
    }
}

#[cfg(test)]
mod tests;
