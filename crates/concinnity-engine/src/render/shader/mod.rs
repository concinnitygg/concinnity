//! The single-source engine shaders: the embedded HLSL, source assembly, the
//! program tables each backend compiles, hot reload, and the main-pass
//! pipelines of a world's material shaders.

pub mod bucket_host;
pub mod compiled;
#[cfg(test)]
pub(crate) mod consts;
pub mod embedded;
pub mod live_buckets;
pub mod params;
pub mod pipeline_set;
pub mod programs;
pub mod reload;
pub mod source;
pub mod world_pipelines;
pub mod world_shader;
