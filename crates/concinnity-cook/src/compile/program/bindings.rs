//! Refusing what an authored file declares that would need a binding.
//!
//! Anything a file declares outside its functions and types that is not a
//! `static` value is something the renderer has to bind: a constant buffer, a
//! texture, or a plain global, which the compiler gathers into a constant
//! buffer of its own. The compiler lists what an assembled program declares,
//! and a marker on each side of the authored text tells its declarations from
//! the engine's.

use concinnity_engine::render::shader::source::SourceFile;
use concinnity_shader::globals::Global;

use super::{Diagnostic, Severity};

/// What an asset offers in place of a binding of its own, as the end of the
/// message refusing one.
pub(crate) struct Advice {
    // In place of a constant buffer.
    values: &'static str,
    // In place of a global.
    global: &'static str,
    // In place of a texture or sampler.
    textures: &'static str,
}

/// A world Shader's.
pub(crate) const SHADER_ADVICE: Advice = Advice {
    values: "list each value in the Shader's `params`",
    global: "write `static const` for a fixed value, or list it in the Shader's `params`",
    textures: "read one of the world's with `pool_sample`",
};

/// An `SdfVolume` field's.
pub(crate) const FIELD_ADVICE: Advice = Advice {
    values: "read each value from the volume's `params` with `sdf_param`",
    global: "write `static const` for a fixed value, or read it from the volume's `params` with \
             `sdf_param`",
    textures: "compute the surface in the field itself",
};

const BEGIN: &str = "cn_authored_begin_";
const END: &str = "cn_authored_end_";

/// `file`'s text between two markers, as the file numbered `at` of those
/// spliced into one program. Its lines keep their numbers. For [`refused`] to
/// read; never what is compiled.
pub(crate) fn marked(file: SourceFile<'_>, at: usize) -> String {
    format!(
        "static const int {BEGIN}{at} = 0;\n#line 1\n{}\nstatic const int {END}{at} = 0;\n",
        file.text
    )
}

/// An error at each of `globals` that lies between the markers of a file
/// [`marked`] in `source` and would need a binding, with what `advice` says to
/// use in its place.
///
/// # Errors
///
/// Returns an error if a file's first marker is not among `globals`.
pub(super) fn refused(
    globals: &[Global],
    source: &str,
    advice: &Advice,
) -> Result<Vec<Diagnostic>, String> {
    let mut out = Vec::new();
    for at in (0..).take_while(|at| source.contains(&format!("{BEGIN}{at} = 0;\n#line 1\n"))) {
        let begin = format!("{BEGIN}{at}");
        let begin = globals
            .iter()
            .position(|g| g.name == begin)
            .ok_or("hlsl: cannot tell which declarations are the shader file's own")?;
        // The last such name, as the file could hold one too. With none, the
        // file has hidden the marker, and everything after counts.
        let end = format!("{END}{at}");
        let end = globals
            .iter()
            .rposition(|g| g.name == end)
            .unwrap_or(globals.len());
        let authored = globals.get(begin..end).unwrap_or_default();
        // A `static` one that is not a plain value names nothing until it is
        // assigned, and only some compilers refuse to read it.
        out.extend(
            authored
                .iter()
                .filter(|global| !global.is_static || resource(&global.ty, advice).is_some())
                .map(|global| Diagnostic {
                    path: global.path.clone(),
                    line: global.line,
                    column: global.column,
                    severity: Severity::Error,
                    message: message(global, advice),
                    context: String::new(),
                }),
        );
    }
    Ok(out)
}

fn message(global: &Global, advice: &Advice) -> String {
    match resource(&global.ty, advice) {
        Some((what, instead)) => {
            format!("a shader file cannot declare its own {what}; {instead}")
        }
        None => format!(
            "`{}` is a global, which nothing sets; {}",
            global.name, advice.global
        ),
    }
}

// What a global of type `ty` is when the renderer would bind it by itself, and
// what to use instead; `None` for a plain value or a type of the file's own.
fn resource<'a>(ty: &'a str, advice: &Advice) -> Option<(&'a str, &'static str)> {
    let name = ty.split('<').next().unwrap_or_default();
    if matches!(
        name,
        "cbuffer" | "tbuffer" | "ConstantBuffer" | "TextureBuffer"
    ) {
        Some((name, advice.values))
    } else if TEXTURES.contains(&name) {
        Some(("texture or sampler", advice.textures))
    } else if BUFFERS.contains(&name) {
        Some(("buffer", advice.values))
    } else {
        None
    }
}

// Every texture and sampler type HLSL has, as dxc names it.
const TEXTURES: &[&str] = &[
    "SamplerState",
    "SamplerComparisonState",
    "Texture1D",
    "Texture1DArray",
    "Texture2D",
    "Texture2DArray",
    "Texture2DMS",
    "Texture2DMSArray",
    "Texture3D",
    "TextureCube",
    "TextureCubeArray",
    "RWTexture1D",
    "RWTexture1DArray",
    "RWTexture2D",
    "RWTexture2DArray",
    "RWTexture2DMS",
    "RWTexture2DMSArray",
    "RWTexture3D",
    "RWTextureCube",
    "RWTextureCubeArray",
    "RasterizerOrderedTexture1D",
    "RasterizerOrderedTexture1DArray",
    "RasterizerOrderedTexture2D",
    "RasterizerOrderedTexture2DArray",
    "RasterizerOrderedTexture3D",
    "FeedbackTexture2D",
    "FeedbackTexture2DArray",
    "SubpassInput",
    "SubpassInputMS",
    "vk::SampledTexture1D",
    "vk::SampledTexture1DArray",
    "vk::SampledTexture2D",
    "vk::SampledTexture2DArray",
    "vk::SampledTexture2DMS",
    "vk::SampledTexture2DMSArray",
    "vk::SampledTexture3D",
    "vk::SampledTextureCube",
    "vk::SampledTextureCubeArray",
];

// Every other type HLSL has for memory the renderer binds.
const BUFFERS: &[&str] = &[
    "Buffer",
    "ByteAddressBuffer",
    "StructuredBuffer",
    "AppendStructuredBuffer",
    "ConsumeStructuredBuffer",
    "RWBuffer",
    "RWByteAddressBuffer",
    "RWStructuredBuffer",
    "RasterizerOrderedBuffer",
    "RasterizerOrderedByteAddressBuffer",
    "RasterizerOrderedStructuredBuffer",
    "RaytracingAccelerationStructure",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn global(name: &str, ty: &str, is_static: bool) -> Global {
        Global {
            name: name.to_string(),
            ty: ty.to_string(),
            is_static,
            path: "neon.hlsl".to_string(),
            line: 5,
            column: 7,
        }
    }

    // Two files marked as the first two of a program.
    fn source() -> String {
        let file = SourceFile {
            path: "neon.hlsl",
            text: "",
        };
        marked(file, 0) + &marked(file, 1)
    }

    fn marker(name: &str, at: usize) -> Global {
        global(&format!("{name}{at}"), "int", true)
    }

    #[test]
    fn only_what_lies_between_the_markers_is_refused() {
        let glow = global("glow", "float", false);
        let globals = [
            global("VIEW", "ConstantBuffer<View>", false),
            marker(BEGIN, 0),
            marker(END, 0),
            global("pool", "Texture2D", false),
            marker(BEGIN, 1),
            // One of the file's own, which ends nothing.
            marker(END, 1),
            glow.clone(),
            global("fixed", "float", true),
            marker(END, 1),
            global("table", "StructuredBuffer<float>", false),
        ];
        let found = refused(&globals, &source(), &SHADER_ADVICE).unwrap();
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!((found[0].line, found[0].column), (glow.line, glow.column));
        assert!(found[0].message.starts_with("`glow` is a global"));
    }

    #[test]
    fn a_file_whose_marker_is_missing_is_an_error() {
        let globals = [marker(BEGIN, 0), marker(END, 0)];
        assert!(refused(&globals, &source(), &SHADER_ADVICE).is_err());
        assert!(refused(&[], &source(), &SHADER_ADVICE).is_err());
    }

    #[test]
    fn a_type_is_a_resource_only_by_hlsls_own_name() {
        for ty in [
            "RingBuffer",
            "TextureInfo",
            "SamplerSet",
            "N::Texture2D",
            "float",
        ] {
            assert_eq!(resource(ty, &SHADER_ADVICE), None, "{ty}");
        }
    }

    #[test]
    fn each_kind_of_binding_says_what_to_use_instead() {
        for (ty, start, instead) in [
            (
                "cbuffer",
                "a shader file cannot declare its own cbuffer",
                "`params`",
            ),
            (
                "ConstantBuffer<S>",
                "a shader file cannot declare its own ConstantBuffer",
                "`params`",
            ),
            (
                "Texture2D<vector<float, 4> >",
                "a shader file cannot declare its own texture",
                "`pool_sample`",
            ),
            (
                "RWTexture3D<float>",
                "a shader file cannot declare its own texture",
                "`pool_sample`",
            ),
            (
                "SamplerComparisonState",
                "a shader file cannot declare its own texture or sampler",
                "`pool_sample`",
            ),
            (
                "RWStructuredBuffer<float>",
                "a shader file cannot declare its own buffer",
                "`params`",
            ),
            ("float4", "`it` is a global", "`static const`"),
        ] {
            let message = message(&global("it", ty, false), &SHADER_ADVICE);
            assert!(message.starts_with(start), "{ty}: {message}");
            assert!(message.contains(instead), "{ty}: {message}");
        }
    }
}
