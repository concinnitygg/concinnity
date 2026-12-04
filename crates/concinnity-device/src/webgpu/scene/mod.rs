//! The scene on WebGPU: its geometry and per-frame records in GPU buffers, the
//! GPU cull that packs what each view draws into indirect lists, and the
//! per-slot indirect draws a pass issues from them.
//!
//! WebGPU has no indirect count, so a pass draws every slot of a list each
//! frame, the slots past what the cull kept zeroed to draw nothing.

mod bind;
mod buffers;
mod cull;
mod environment;
mod fallbacks;
mod hiz;
mod indirect;
mod light_bins;
mod lights;
mod main_pass;
mod renderer;
mod shadow_pass;
mod shadows;
mod spot_slices;

pub(super) use renderer::SceneRenderer;
#[cfg(backend_webgpu)]
pub(super) use renderer::{SceneInit, ScenePlan, ScenePrograms, draw_path_for, undrawn_content};

// A depth comparison as WebGPU spells it.
fn scene_compare(compare: concinnity_engine::render::depth::DepthCompare) -> wgpu::CompareFunction {
    use concinnity_engine::render::depth::DepthCompare;
    match compare {
        DepthCompare::Less => wgpu::CompareFunction::Less,
        DepthCompare::LessEqual => wgpu::CompareFunction::LessEqual,
        DepthCompare::Greater => wgpu::CompareFunction::Greater,
        DepthCompare::GreaterEqual => wgpu::CompareFunction::GreaterEqual,
    }
}

// The usage that lets the tests read a buffer back.
#[cfg(test)]
const READ_BACK: wgpu::BufferUsages = wgpu::BufferUsages::COPY_SRC;
#[cfg(not(test))]
const READ_BACK: wgpu::BufferUsages = wgpu::BufferUsages::empty();

#[cfg(test)]
mod tests;
