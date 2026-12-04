//! What a compiled engine shader artifact is a function of beyond its source
//! text: the code that compiles it and the shader set it was assembled from.

use concinnity_core::fnv::Fnv1a;
use concinnity_engine::render::shader::embedded::SOURCES_HASH;

// SHADER_COMPILE_SOURCE_HASH: derived by build.rs from the modules that decide
// how an artifact is produced.
include!(concat!(env!("OUT_DIR"), "/shader_compile_source_hash.rs"));

/// What the content-addressed shader cache records as the toolchain behind an
/// engine SPIR-V or DXIL artifact. A metallib is keyed on the Metal toolchain's
/// release instead, which the cache segment's dxc stamp does not cover.
pub(crate) const COMPILER_TAG: &str = "hlsl";

/// Names everything a shipped shader file must match to be served: the compile
/// code here, the compile flags in `concinnity-shader`, the compiler tag and the
/// embedded engine shaders. An export compiled by a `concinnity` whose stamp
/// differs from the player's is refused.
pub const SHIPPED_SHADER_STAMP: u64 = {
    let mut hash = Fnv1a::new();
    hash.write(&SHADER_COMPILE_SOURCE_HASH.to_le_bytes());
    hash.write(&concinnity_shader::SOURCE_HASH.to_le_bytes());
    hash.write(COMPILER_TAG.as_bytes());
    hash.write(&SOURCES_HASH.to_le_bytes());
    hash.finish()
};

/// The marker a player carries before its shader stamp, for `cn export` to
/// find in the player's bytes.
pub const SHADER_STAMP_MARKER: &[u8; 16] = b"cn-shader-stamp:";

/// `stamp` as a player embeds it: the marker, 16 lowercase hex digits, and a
/// terminating zero.
pub const fn embedded_shader_stamp(stamp: u64) -> [u8; 33] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 33];
    let mut i = 0;
    while i < SHADER_STAMP_MARKER.len() {
        out[i] = SHADER_STAMP_MARKER[i];
        i += 1;
    }
    let mut digit = 0;
    while digit < 16 {
        out[SHADER_STAMP_MARKER.len() + digit] = HEX[((stamp >> (60 - 4 * digit)) & 0xf) as usize];
        digit += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_embedded_stamp_is_the_marker_then_hex_digits() {
        let stamp = super::embedded_shader_stamp(0x0123_4567_89ab_cdef);
        assert_eq!(&stamp[..32], b"cn-shader-stamp:0123456789abcdef");
        assert_eq!(stamp[32], 0);
    }
}
