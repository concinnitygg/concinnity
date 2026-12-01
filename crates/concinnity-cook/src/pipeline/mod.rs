//! Compile stage of the build pipeline. The world is loaded, expanded, and
//! validated upstream by `crate::build_only::prepare_world`; this module takes the
//! resulting `WorldJsonlAsset` list and:
//! - Resolves each asset to a `BlobAssetDef` via `asset_api::create_asset_def()`
//! - Compiles payloads for assets that need compilation
//! - Packs all payloads into blobs using `PayloadPacker` (fills locators)
//! - Sorts: components first, then systems in declared order
//!
//! The submodules follow that order: `desugar` rewrites source-backed assets
//! into inline data, `partition` splits components from resources, `hot_reload_sources` records
//! each texture and mesh handle's file, `pack` compiles and packs the payloads
//! through `dispatch` on a `build_pool` that shares the build's name and handle
//! tables, `lock_provenance` records each resource for the lock
//! file, and `entry` is the sequence the public entry points drive, reporting
//! each stage through `progress`. `validate` is the compile-free half, for
//! callers that only want the checks.

mod build_pool;
mod desugar;
#[cfg(test)]
mod dispatch;
mod entry;
mod hot_reload_sources;
mod lock_provenance;
mod pack;
mod partition;
mod progress;
mod result;
mod texture_roles;
mod validate;

#[cfg(test)]
mod bench;
#[cfg(test)]
mod fixtures;

pub(crate) use entry::write_blobs_to;
pub use entry::{
    BuildReport, ThumbnailReport, build_compiled, build_compiled_with_progress, build_from_path,
    build_loaded, build_pipeline_from_str, write_build_outputs,
};
pub use progress::{BuildProgress, BuildStage, ProgressFn};
pub(crate) use progress::{Progress, StageProgress};
pub use result::{MeshSourceInfo, PipelineResult, TextureSourceInfo};
pub use validate::{validate_asset, validate_world_jsonl};
