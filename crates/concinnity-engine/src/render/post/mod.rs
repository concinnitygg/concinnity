//! Fullscreen post-processing passes written once, over a small backend seam.
//!
//! A screen-space post pass is the same three operations on every backend:
//! build a fullscreen-triangle pipeline from a shader program plus an output
//! format, create the persistent targets it writes, and encode one draw that
//! binds N textures, a constants blob, and the world's reflection probes when
//! its program reads them. [`device::PostPassDevice`] is those operations and
//! nothing else, so a pass written against it carries its whole implementation
//! here rather than three times over.
//!
//! This is narrower than [`super::fullscreen`], the earlier seam: those traits
//! share a pass's *orchestration* (the begin/draw/end order) while every
//! resource, layout and bind stays per backend. Here the resources and the
//! binds cross the seam too, which is what lets a pass's state machine and its
//! target lifecycle live in this crate.
//!
//! Each effect also owns its settings resolve: `from_config` turns the fields
//! of its authored asset into clamped settings, or `None` when the effect is off, and the settings build
//! the per-frame uniform once the camera is known.

/// Bloom: the prefilter and the octave chain, written once.
pub mod bloom;

/// The backend seam: pipelines, persistent targets, and one fullscreen draw.
pub mod device;

/// The reactive mask's disocclusion term for a temporal upscaler, written
/// once.
pub mod disocclusion;

/// Each frame's G-buffer normal and motion, kept for the next frame's
/// temporal passes.
pub mod motion_snapshot;

/// The ping-pong ring and history-validity gate a temporal pass accumulates
/// through, as a pure state machine.
pub mod history;

/// Hardware ray-traced reflection settings, resolved from the authored config.
pub mod rt_reflections;

/// The level surface reflection rays meet analytically.
pub mod reflection_layer;

/// The sphere a planet's ground stays under, which bounds a reflection ray's
/// far reach.
pub mod ground_bound;

pub mod program;

pub mod reflection_composite;

/// The reduced glass reflection's accumulation over frames.
pub mod glass_reflection;

/// The ray-traced reflection's denoiser, ahead of the composite's blur.
pub mod reflection_denoise;

/// Which reflection resolve runs each frame, and whether the composite exists.
pub mod reflection_path;

/// Screen-space ambient occlusion: the kernel and blur, written once.
pub mod ssao;

/// Screen-space global illumination: the gather and composite, written once.
pub mod ssgi;

/// The engine-owned post passes' pipelines as a shader rebuild makes them.
pub mod reload;

pub mod ssr;

pub mod taa;

/// The pixel of its block a reduced reflection texel traces from each frame.
pub mod trace_block;

#[cfg(test)]
mod mock;
