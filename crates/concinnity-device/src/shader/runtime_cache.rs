// The runtime cache segment (`cache/0`): compiled shaders and pipeline blobs,
// read once and written at checkpoints. Nothing is read or written under test.

use concinnity_engine::blob::CacheEntryKind;
use concinnity_host::store::cache;

// Off under `cargo test`, where every operation below is a no-op.
pub(crate) fn enabled() -> bool {
    !cfg!(test)
}

// The bytes stored for `key`, or `None` when the segment holds no such entry.
pub(crate) fn load(kind: CacheEntryKind, key: &str) -> Option<Vec<u8>> {
    enabled().then(|| cache::load(kind, key))?
}

// Hold `bytes` under `key` until the next checkpoint, reporting whether the
// segment took them.
pub(crate) fn store(kind: CacheEntryKind, key: &str, bytes: &[u8]) -> bool {
    enabled() && cache::store(kind, key, bytes)
}

// Drop `key`'s entry, for a caller whose artifact turned out unusable. Only the
// pipeline blobs have one: a shader artifact is content-addressed, so a bad
// entry is a bad key rather than one to withdraw.
#[cfg(any(backend_dx, backend_vk))]
pub(crate) fn delete(kind: CacheEntryKind, key: &str) {
    if enabled() {
        cache::delete(kind, key);
    }
}

// Adopt `id` as the host shader toolchain the segment's entries were produced
// by, reporting whether entries another toolchain produced were discarded.
pub(crate) fn verify_toolchain(id: &str) -> bool {
    enabled() && cache::verify_toolchain(id)
}

// Write everything produced since the last checkpoint. Called at the end of a
// renderer init, so a crash later in the session cannot lose the warm-up, and
// again at teardown for what was built lazily after it.
pub(crate) fn checkpoint() {
    if enabled() {
        cache::flush();
    }
}
