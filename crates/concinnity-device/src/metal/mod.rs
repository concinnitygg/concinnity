//! Metal rendering backend. Gated by `#[cfg(backend_metal)]` on the mod
//! declaration in lib.rs; compiled on macOS only.

mod allocator;
mod atmosphere;
mod auto_exposure;
mod bindless_args;
mod blas_residency;
mod bucket_pipelines;
mod canopy;
mod clouds;
mod context;
mod cull;
mod cull_readback;
mod decal;
mod depth;
mod descriptors;
mod dispatch;
mod encode;
mod error;
mod fault_log;
// pub(in crate::metal) so the render-graph executor, planar mirror, and probe
// bake can name the shared main-pass param structs (MainPassCamera, DrawInputs,
// GpuFrameBuffers, FaceTargets) defined in draw/main.rs.
pub(crate) mod builtin_shaders;
#[cfg(test)]
mod cull_variants_tests;
pub(in crate::metal) mod draw;
mod fog;
mod frame_pacing;
mod frame_rings;
mod glass;
mod gpu_profile;
mod graph_events;
mod graph_exec;
mod graph_queues;
mod grass;
mod hiz;
mod hot_reload;
mod init;
mod light_cull;
mod lights;
mod line;
mod material_params;
mod model_history;
pub(crate) mod msl_cache;
mod parallel_encoder;
mod particle;
mod pass_timing;
mod pipeline;
mod pipeline_builder;
mod pipeline_env;
mod planar;
mod post;
mod probe;
mod probe_prefilter;
mod probe_set;
mod probe_shadow;
mod prop_probe;
mod pso;
mod quality;
mod raymarch;
mod raytrace;
mod reactive_mask;
mod readback_ring;
mod resources;
mod rt_ring;
mod scoped_encoder;
mod screenshot;
mod shadow_receivers;
mod sky;
#[cfg(test)]
mod test_gpu;
mod text_upload;
mod texture;
mod transient_pool;
mod transparent;
mod view_samples;
mod water;
mod water_sim;
mod water_wake;
pub(crate) mod world_msl;
mod world_shaders;

pub(crate) use context::MtlContext;
pub(crate) use gpu_profile::probe_device;
