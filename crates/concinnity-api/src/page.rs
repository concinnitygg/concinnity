//! The page's own files, built in gzipped.

/// One file: the path it is served at, and its bytes gzipped.
pub type File = (&'static str, &'static [u8]);

/// The files `build.rs` gathered: the built UI, or a placeholder page when the
/// checkout has none.
pub static FILES: &[File] = include!(concat!(env!("OUT_DIR"), "/ui_files.rs"));
