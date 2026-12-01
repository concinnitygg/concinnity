//! The scene on WebGPU: its geometry and per-frame records in GPU buffers, the
//! GPU cull that packs what each view draws into indirect lists, and the
//! per-slot indirect draws a pass issues from them.
//!
//! WebGPU has no indirect count, so a pass draws every slot of a list each
//! frame, the slots past what the cull kept zeroed to draw nothing.

mod buffers;
mod cull;
mod indirect;

pub(super) use buffers::{RecordFrame, SceneBuffers};
pub(super) use cull::{CullFrame, CullPass, CullPrograms};
pub(super) use indirect::draw_slots;

// The usage that lets the tests read a buffer back.
#[cfg(test)]
const READ_BACK: wgpu::BufferUsages = wgpu::BufferUsages::COPY_SRC;
#[cfg(not(test))]
const READ_BACK: wgpu::BufferUsages = wgpu::BufferUsages::empty();

#[cfg(test)]
mod tests;
