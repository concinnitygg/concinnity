//! The shader artifacts an exported app ships: every built-in program compiled
//! ahead of time for the player's graphics APIs, and a metallib for each program
//! the world's own shaders cooked to MSL, in one read-only file beside its data.
//! A program's artifact comes from here when it was compiled from the exact
//! source the renderer asks for, so a player needs no shader compiler; otherwise
//! a native backend takes it from the runtime cache or a compile, as in a
//! development run, which ships none, and the WebGPU backend, which has no
//! compiler, refuses to start.

use std::path::Path;
use std::sync::OnceLock;

use concinnity_core::platform::Platform;

mod format;
#[cfg(any(backend_dx, backend_vk, backend_metal))]
mod plan;

#[cfg(test)]
pub(crate) use format::ShippedSet;
#[cfg(all(test, any(backend_dx, backend_vk, backend_metal)))]
pub(crate) use plan::plan;
#[cfg(any(backend_dx, backend_vk, backend_metal))]
pub use plan::precompile_shipped_shaders;
#[cfg(any(backend_dx, backend_vk, backend_metal))]
pub(crate) use plan::{Compile, Planned};

/// One shipped artifact: the digest of the source it was compiled from, and
/// its bytes.
pub(crate) type Shipped<'a> = (u64, &'a [u8]);

static SHIPPED: OnceLock<format::Artifacts> = OnceLock::new();

// Why the shipped file handed over was refused, when it was.
static REFUSED: OnceLock<String> = OnceLock::new();

/// Load the shader artifacts an export shipped at `path`, for the life
/// of the process. Call it before the first backend starts; a missing,
/// unreadable or mismatched file leaves every program to the runtime cache and
/// a compile.
pub fn use_shipped_shaders(path: &Path) {
    match std::fs::read(path) {
        Ok(bytes) => load(&bytes, &path.display().to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => tracing::warn!("shipped shaders at {} unreadable: {e}", path.display()),
    }
}

/// Load the shader artifacts an export shipped, handed over as the
/// file's `bytes`, for the life of the process. Call it before the first
/// backend starts; a mismatched file leaves every program to the runtime cache
/// and a compile on a native backend, and without one on WebGPU, which has no
/// compiler.
pub fn use_shipped_shader_bytes(bytes: &[u8]) {
    load(bytes, "the shader file handed over");
}

// Decode `bytes`, which `origin` names in the log, and keep what they hold.
fn load(bytes: &[u8], origin: &str) {
    let artifacts = match format::decode(bytes, super::stamp::SHIPPED_SHADER_STAMP) {
        Ok(artifacts) => artifacts,
        Err(e) => {
            tracing::warn!("shipped shaders in {origin} are unusable: {e}");
            let _first = REFUSED.set(e);
            return;
        }
    };
    let count = artifacts.len();
    if SHIPPED.set(artifacts).is_ok() {
        tracing::info!("shipped shaders: {count} artifacts from {origin}");
    }
}

/// Why the shipped shader file was refused, if one was and none loaded since:
/// what a backend with no compiler of its own reports when a program is
/// missing.
#[cfg(any(backend_webgpu, test))]
pub(crate) fn refusal() -> Option<&'static str> {
    if SHIPPED.get().is_some() {
        return None;
    }
    REFUSED.get().map(String::as_str)
}

// The shipped artifact `name` for `platform`, if the export shipped one.
pub(crate) fn lookup(platform: Platform, name: &str) -> Option<Shipped<'static>> {
    SHIPPED
        .get()?
        .get(&(platform.key().to_string(), name.to_string()))
        .map(|(digest, bytes)| (*digest, bytes.as_slice()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_shipped_until_a_file_is_loaded() {
        assert!(lookup(Platform::Metal, "never-shipped").is_none());
    }

    // A refused file leaves its reason for the backend that finds no program,
    // and a file loaded after it is what programs come from, with no refusal
    // left to report. One test, since both share the process's one load.
    #[test]
    fn a_refused_file_says_why_until_one_loads() {
        concinnity_testing::own_process();
        use_shipped_shader_bytes(b"not a shipped shader file");
        assert!(refusal().is_some_and(|why| why.contains("not a shipped shader file")));

        let mut set = ShippedSet::default();
        set.insert(
            Platform::WebGpu,
            "loaded.hlsl".into(),
            7,
            b"fn f() {}".to_vec(),
        );
        use_shipped_shader_bytes(&set.encode());
        assert_eq!(
            lookup(Platform::WebGpu, "loaded.hlsl"),
            Some((7, b"fn f() {}".as_slice()))
        );
        assert_eq!(refusal(), None);
    }

    // An export that shipped no file, or one the process cannot read, leaves
    // every program to the cache and a compile without counting as a refusal;
    // a file that is there is read and loaded.
    #[test]
    fn only_a_readable_file_is_loaded_and_a_missing_one_is_no_refusal() {
        concinnity_testing::own_process();
        let tmp = concinnity_testing::TempTree::new();
        use_shipped_shaders(&tmp.join("absent.bin"));
        use_shipped_shaders(tmp.path());
        assert_eq!(refusal(), None);
        assert!(lookup(Platform::Vulkan, "file.hlsl").is_none());

        let mut set = ShippedSet::default();
        set.insert(Platform::Vulkan, "file.hlsl".into(), 3, b"spirv".to_vec());
        use_shipped_shaders(&tmp.write("shaders.bin", set.encode()));
        assert_eq!(
            lookup(Platform::Vulkan, "file.hlsl"),
            Some((3, b"spirv".as_slice()))
        );
    }
}
