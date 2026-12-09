//! The Hi-Z pyramid built a mip at a time: an init kernel, chosen by the main
//! pass's sample count, reduces the depth into mip 0, then one downsample
//! dispatch produces each further level. Metal and WebGPU build the pyramid
//! this way; Vulkan and DirectX use the single-pass downsampler in
//! [`super::spd`].

use super::ShaderProgram;

/// `hiz_init_msaa` from `hiz_build.hlsl`.
pub static HIZ_INIT_MSAA: ShaderProgram = ShaderProgram {
    file: "hiz_build.hlsl",
    entry: "hiz_init_msaa",
    label: "hiz_init_msaa.hlsl",
    gates: &["HIZ_INIT_MSAA"],
    msaa: false,
    screen_derivatives: true,
};
/// `hiz_init_single` from `hiz_build.hlsl`.
pub static HIZ_INIT_SINGLE: ShaderProgram = ShaderProgram {
    file: "hiz_build.hlsl",
    entry: "hiz_init_single",
    label: "hiz_init_single.hlsl",
    gates: &["HIZ_INIT_SINGLE"],
    msaa: false,
    screen_derivatives: true,
};
/// `hiz_downsample` from `hiz_build.hlsl`.
pub static HIZ_DOWNSAMPLE: ShaderProgram = ShaderProgram {
    file: "hiz_build.hlsl",
    entry: "hiz_downsample",
    label: "hiz_downsample.hlsl",
    gates: &["HIZ_DOWNSAMPLE"],
    msaa: false,
    screen_derivatives: true,
};

/// Every program in this module.
pub static ALL: &[&ShaderProgram] = &[&HIZ_INIT_MSAA, &HIZ_INIT_SINGLE, &HIZ_DOWNSAMPLE];

#[cfg(test)]
mod tests {
    #[test]
    fn every_declared_program_is_in_the_table() {
        super::super::declared::assert_table_is_complete(include_str!("hiz_chain.rs"));
    }
}
