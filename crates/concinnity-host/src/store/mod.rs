//! The project's state tree on disk: where it is anchored (`paths`), how a source
//! asset is found inside it (`source`), how the compiled blob is read out of it
//! (`blob`), how the runtime's regenerable artifacts are kept in it (`cache`),
//! how a regenerable container is published without a reader ever seeing it
//! part-written (`atomic`), how small persisted files are written off the
//! caller's thread (`writer`, `cbor`), and whether a path in a folder stays in it
//! (`links`).
//!
//! This is the only home for filesystem knowledge below the runtime and cook
//! crates. `concinnity_engine::blob` owns the pure bytes <-> metadata
//! transforms and performs no I/O; concinnity-engine owns the runtime blob types
//! and the `PayloadStore` seam and knows neither paths nor files. The reads that
//! join the two live here.

pub mod atomic;
pub mod blob;
pub mod cache;
pub mod cbor;
pub mod links;
pub mod paths;
pub mod source;
pub mod writer;
