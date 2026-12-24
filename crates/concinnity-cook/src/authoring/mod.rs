//! The authored world model: the input side of the cook.
//!
//! Owns .jsonl parsing and I/O plus structural validation
//! (`world`), the authoring type vocabulary (`registry`, whose
//! `RegisteredType` is instantiated from the shared registry list in
//! concinnity-engine), the asset cross-reference metadata (`refs`,
//! `resource_type`), the world's places and the moves between them (`flow`),
//! the typed authoring vocabulary (`spec`) and the world
//! templates built from it (`template`). Everything here operates on the
//! authored input; the shipped runtime plays compiled blobs and never links
//! this crate.
//!
//! The authored medium is JSON (an asset's `args` is its public JSON schema),
//! so serde_json is intrinsic to this module's job; typed struct-first
//! authoring is served by `spec`'s `AssetSpec` builders, converted to world
//! entries by `spec::json`.
//!
//! Semantic validation of an authored world lives one level up, in
//! `crate::check`, alongside the compile-backed checks that need this crate's
//! compilers.

mod error;

pub use error::AuthoringError;

pub mod field_path;
pub mod flow;
pub(crate) mod material_params;
pub(crate) mod param_clamp;
pub mod refs;
pub mod registry;
pub mod resource_type;
pub(crate) mod source_args;
pub mod spec;
pub mod template;
pub mod validate;
pub mod world;

/// Deserialize authored JSON, resolving its name-string references through
/// the calling thread's build tables.
///
/// # Errors
///
/// Returns the serde error when `value` does not deserialize into `T`.
pub fn from_authored<T: serde::de::DeserializeOwned>(
    value: &serde_json::Value,
) -> serde_json::Result<T> {
    concinnity_host::thread::asset_id::install_resolver();
    T::deserialize(value)
}
