//! Asset / shader / .jsonl hot-reload machinery for dev sessions (`cn run -f`
//! and `cn serve` / `cn mcp`). The watcher, off-thread decode, and the
//! reload passes are driven once per frame from a `FrameHook::tick` (see
//! `driver::HotReloadDriver`). The passive source catalogs these consume are
//! captured by graphics init and reached through the engine's live-edit
//! contract (`concinnity_runtime::live_edit::hot_reload_sources`); the
//! per-frame backend and pushed fog come from `api::handoff::render_handoff`.
//!
//! Split by responsibility:
//!   driver     `HotReloadDriver`, the per-frame drive + ECS effect apply
//!   state      `AssetHotReloadState` + decode result types + `run_frame` entry
//!   watcher    the `notify` filesystem watcher
//!   `watch_dirs` the directories each captured catalog's sources live in
//!   decode     off-thread payload decode + poll/apply (textures, meshes, IBL)
//!   `world_reload`  a world-file save compiled, diffed and applied in place, or
//!              the world restarted from it
//!   `world_diff`    the entries two versions of a world differ in
//!   `handle_order`  where the compile hands out resource handles
//!   appliers   what a changed entry does to the running world, by asset type
//!   shader     per-Shader recompile: pipeline swap on the frame thread, and a
//!              live override for a Shader whose scene is not loaded
//!   sdf        per-SdfVolume field recompile: one compile per field and flag
//!              set, swapped into every volume reading the field
//!   `compile_queue`  the off-thread compiles both run, newest save wins
//!   files      which subjects a filesystem event touches
//!   report     what became of each reload, logged
//!   animation  file-backed Animation clip re-import into the `AnimationSystem`
//!   signals    `ReloadSignals`, the reload requests the watcher and the
//!              `reload-assets` tool call raise for the frame thread

mod animation;
mod appliers;
mod apply;
mod compile_queue;
mod decode;
mod driver;
mod files;
mod handle_order;
mod report;
mod sdf;
mod shader;
mod signals;
mod state;
mod watch_dirs;
mod watcher;
mod world_diff;
mod world_files;
mod world_reload;

#[cfg(test)]
mod tests;

pub(crate) use driver::HotReloadDriver;
pub(crate) use signals::ReloadSignals;
pub(crate) use world_files::world_files;
pub(crate) use world_reload::BuiltFrom;
