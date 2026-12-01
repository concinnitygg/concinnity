//! What the WebGPU backend compiles to WGSL: the programs a frame with no
//! scene draws, the text overlay and the composite onto the canvas.
//!
//! These compile ahead of time through the shipped shader plan, since a browser
//! compiles only WGSL. The sources' default branches are the ones WebGPU takes:
//! it binds through the `[[vk::binding]]` annotations the SPIR-V carries, and
//! its clip space puts +1 at the top of the screen, as Metal and DirectX do.
//! WGSL turns a `[[vk::push_constant]]` block into an immediate, which a
//! browser accepts only behind a feature, so these programs declare theirs as a
//! uniform buffer in group 1 on WebGPU.

use super::{ShaderProgram, Table, shared};

static PROGRAMS: &[&ShaderProgram] = &[
    &shared::FULLSCREEN_VERT,
    &shared::COMPOSITE_FRAG,
    &shared::TEXT_VERT,
    &shared::TEXT_FRAG,
];

/// Everything the WebGPU backend compiles.
pub static TABLE: Table = Table {
    programs: &[PROGRAMS],
    msaa: &[false],
};
