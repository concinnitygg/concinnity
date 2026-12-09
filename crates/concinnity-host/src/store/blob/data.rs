// Payload residency: which blob payload sections are in memory right now.
//
// This is runtime memory policy, not format, so it sits here rather than in
// `concinnity_engine::blob` -- it deals in file paths and lazy disk reads, both of
// which that module is deliberately free of.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::ecs::PayloadLocator;
use concinnity_engine::error::PayloadError;

use super::BlobLayout;

// State of one blob file's payload section.
//
// `Unloaded` is the lazy state of an overflow blob: its file is on disk but has
// not been read yet. `Loaded` holds the resident bytes. `Released` means a
// system deliberately freed the payload after consuming it -- reads then error
// rather than reload, since the data is known to be no longer needed.
enum BlobSlot {
    // overflow blob not yet read, at this file path
    Unloaded(std::path::PathBuf),
    // payload section resident in memory
    Loaded(Vec<u8>),
    // payload deliberately released after use; reads error, no reload
    Released,
}

/// Holds the raw payload sections of each blob file.
///
/// Indexed by `PayloadLocator::blob_index`. From files, blob 0's payload
/// section is loaded eagerly by [`super::load_raw_at`] -- it carries the defs
/// and the primary payloads and is needed immediately -- and overflow blobs
/// (1, 2, ...) start `Unloaded` and are read from disk on demand the first time
/// a locator references them, so a large world does not pay the RAM (or I/O)
/// cost of every overflow blob at startup. From blobs already in memory
/// ([`super::load_raw_in_memory`]), every section is resident from the start.
///
/// Systems call `release(blob_index)` after consuming a blob's payloads (e.g.
/// after uploading SPIR-V to the GPU) so the memory is freed promptly.
pub struct BlobData {
    // slots[i] is the payload state of blob i
    slots: Vec<BlobSlot>,
    // The blob files the payloads came from. `None` for payloads compiled or
    // handed over in memory, and for empty stores.
    layout: Option<BlobLayout>,
}

impl BlobData {
    /// Build an in-memory store where every section is already resident, for
    /// payloads with no blob file to read back from, so there is nothing to
    /// lazily load. A `None` section is treated as already released.
    pub fn new(payload_sections: Vec<Option<Vec<u8>>>) -> Self {
        let slots = payload_sections
            .into_iter()
            .map(|s| match s {
                Some(bytes) => BlobSlot::Loaded(bytes),
                None => BlobSlot::Released,
            })
            .collect();
        Self {
            slots,
            layout: None,
        }
    }

    /// empty store for worlds with no compiled payloads (tests, runtime-only worlds)
    pub fn empty() -> Self {
        Self {
            slots: Vec::new(),
            layout: None,
        }
    }

    // Build the store of the world at `layout`: blob 0's section is already
    // resident, each overflow blob up to `max_index` stays `Unloaded` until a
    // locator first reaches it.
    pub(super) fn from_blob_files(
        layout: BlobLayout,
        blob0_payload: Vec<u8>,
        max_index: u32,
    ) -> Self {
        let slots = std::iter::once(BlobSlot::Loaded(blob0_payload))
            .chain((1..=max_index).map(|i| BlobSlot::Unloaded(layout.path(i))))
            .collect();
        Self {
            slots,
            layout: Some(layout),
        }
    }

    /// The blob files the payloads were loaded from, so a streamed payload can
    /// be re-read from disk rather than kept in RAM. `None` when they came
    /// from memory.
    pub fn layout(&self) -> Option<&BlobLayout> {
        self.layout.as_ref()
    }

    /// read the bytes for a given locator
    ///
    /// An `Unloaded` overflow blob is read from its file on first access and
    /// becomes `Loaded`. Errors if the locator is out of range, the blob was
    /// released, or the on-demand load fails.
    pub(crate) fn read(&mut self, locator: &PayloadLocator) -> Result<&[u8], PayloadError> {
        let index = locator.blob_index;
        let count = u32::saturating_from(self.slots.len());
        let idx = index as usize;
        let slot = self
            .slots
            .get_mut(idx)
            .ok_or(PayloadError::NoSuchBlob { index, count })?;
        if let BlobSlot::Unloaded(path) = slot {
            tracing::debug!("BlobData: lazily loading overflow blob {}", index);
            let bytes = super::read_payload_section(path).map_err(|source| PayloadError::Load {
                index,
                source: Box::new(source),
            })?;
            *slot = BlobSlot::Loaded(bytes);
        }

        // An `Unloaded` slot was loaded just above, so anything but `Loaded`
        // here is a section a system released after consuming it.
        let BlobSlot::Loaded(section) = &self.slots[idx] else {
            return Err(PayloadError::Released { index });
        };

        let out_of_bounds = || PayloadError::OutOfBounds {
            index,
            offset: locator.offset,
            len: locator.len,
            section_len: section.len(),
        };
        let start = usize::saturating_from(locator.offset);
        let end = start
            .checked_add(usize::saturating_from(locator.len))
            .ok_or_else(out_of_bounds)?;
        section.get(start..end).ok_or_else(out_of_bounds)
    }

    /// release a blob's in-memory payload once all systems that need it have
    /// finished consuming it (e.g. after GPU upload)
    ///
    /// subsequent `read()` calls for locators in this blob return an error
    /// rather than reloading -- the data is known to no longer be needed -- so
    /// only call this once you are sure no other system needs it
    pub fn release(&mut self, blob_index: u32) {
        if let Some(slot) = self.slots.get_mut(blob_index as usize)
            && !matches!(slot, BlobSlot::Released)
        {
            tracing::debug!("BlobData: releasing payload for blob {}", blob_index);
            *slot = BlobSlot::Released;
        }
    }

    /// Release every payload section still resident, called once every system
    /// has finished init. Systems read compiled payloads only during init and
    /// cache what they keep (GPU uploads, decoded audio clips, streaming
    /// sources that own their extracted bytes or re-read from disk), so nothing
    /// consults `BlobData` again at runtime -- the resident sections are dead
    /// weight past `World::start`. Never-loaded overflow slots are left as they
    /// are: they hold only a file path and were needed by no system. Returns the
    /// number of bytes freed.
    pub fn release_all_resident(&mut self) -> usize {
        let mut freed = 0;
        for slot in &mut self.slots {
            if let BlobSlot::Loaded(bytes) = slot {
                freed += bytes.len();
                *slot = BlobSlot::Released;
            }
        }
        freed
    }

    // true if the blob's payload is resident in memory right now; an
    // `Unloaded` overflow blob reports false until its first read
    #[cfg(test)]
    pub(crate) fn is_loaded(&self, blob_index: u32) -> bool {
        matches!(
            self.slots.get(blob_index as usize),
            Some(BlobSlot::Loaded(_))
        )
    }
}

// The runtime `PayloadStore` a `PipelineContext` hands to systems. A thin
// adapter over the inherent API so the pure ECS mechanism names no blob type.
impl concinnity_engine::ecs::PayloadStore for BlobData {
    fn read(&mut self, locator: &PayloadLocator) -> Result<&[u8], PayloadError> {
        Self::read(self, locator)
    }

    fn release(&mut self, blob_index: u32) {
        Self::release(self, blob_index);
    }

    fn release_all_resident(&mut self) -> usize {
        Self::release_all_resident(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::blob::{BlobMeta, encode_cnb, world_stamp};
    use std::path::Path;

    fn locator(blob_index: u32, offset: u64, len: u64) -> PayloadLocator {
        PayloadLocator {
            blob_index,
            offset,
            len,
        }
    }

    // The store of a world whose files are in `dir`, spanning `max_index`
    // overflow blobs.
    fn from_files(dir: &Path, blob0_payload: &[u8], max_index: u32) -> BlobData {
        let layout = BlobLayout::at(&dir.join("0"));
        BlobData::from_blob_files(layout, blob0_payload.to_vec(), max_index)
    }

    #[test]
    fn a_store_held_in_memory_has_no_layout() {
        assert_eq!(BlobData::empty().layout(), None);
        assert_eq!(BlobData::new(vec![Some(vec![1, 2, 3])]).layout(), None);
    }

    #[test]
    fn from_blob_files_keeps_its_layout_with_blob0_resident() {
        let bd = from_files(Path::new("data"), b"primary", 2);
        assert_eq!(bd.layout(), Some(&BlobLayout::at(Path::new("data/0"))));
        assert!(bd.is_loaded(0));
        // overflow slots stay deferred until first read
        assert!(!bd.is_loaded(1));
        assert!(!bd.is_loaded(2));
    }

    #[test]
    fn read_lazily_loads_an_unloaded_overflow_blob() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("1");
        let image = encode_cnb(world_stamp(), &BlobMeta::default(), b"hello world").unwrap();
        std::fs::write(&path, image).expect("write blob");

        let mut bd = from_files(dir.path(), b"", 1);
        assert!(!bd.is_loaded(1));

        assert_eq!(bd.read(&locator(1, 6, 5)).expect("read ok"), b"world");
        // the lazy load promoted the slot to resident
        assert!(bd.is_loaded(1));
    }

    #[test]
    fn read_errors_when_a_deferred_overflow_blob_is_missing() {
        let mut bd = from_files(Path::new("/nonexistent/cn"), b"", 1);
        let error = bd.read(&locator(1, 0, 1)).unwrap_err();
        assert!(
            matches!(error, PayloadError::Load { index: 1, .. }),
            "{error:?}"
        );
        assert!(
            std::error::Error::source(&error).is_some(),
            "the failed read stays reachable"
        );
    }

    #[test]
    fn read_errors_on_released_blob() {
        // a `None` section is treated as already released
        let mut bd = BlobData::new(vec![None]);
        assert!(matches!(
            bd.read(&locator(0, 0, 1)),
            Err(PayloadError::Released { index: 0 })
        ));
    }

    #[test]
    fn release_then_read_errors() {
        let mut bd = BlobData::new(vec![Some(b"abcd".to_vec())]);
        assert_eq!(bd.read(&locator(0, 0, 2)).expect("read ok"), b"ab");
        bd.release(0);
        assert!(!bd.is_loaded(0));
        assert!(matches!(
            bd.read(&locator(0, 0, 2)),
            Err(PayloadError::Released { index: 0 })
        ));
    }

    #[test]
    fn release_all_resident_frees_loaded_sections() {
        // Blob 0 resident, blob 1 a deferred (never-loaded) overflow slot.
        let mut bd = from_files(Path::new("/nonexistent/cn"), b"abcd", 1);
        assert!(bd.is_loaded(0));
        assert!(!bd.is_loaded(1));

        let freed = bd.release_all_resident();
        assert_eq!(freed, 4, "blob 0's four bytes were freed");
        assert!(!bd.is_loaded(0));
        // The freed section now errors on read rather than reloading.
        assert!(matches!(
            bd.read(&locator(0, 0, 1)),
            Err(PayloadError::Released { index: 0 })
        ));
        // A second sweep frees nothing (idempotent).
        assert_eq!(bd.release_all_resident(), 0);
    }

    #[test]
    fn read_errors_on_out_of_range_blob() {
        let mut bd = BlobData::empty();
        assert!(matches!(
            bd.read(&locator(3, 0, 1)),
            Err(PayloadError::NoSuchBlob { index: 3, count: 0 })
        ));
    }

    #[test]
    fn read_errors_when_the_locator_runs_past_the_section() {
        let mut bd = BlobData::new(vec![Some(b"abcd".to_vec())]);
        for loc in [locator(0, 2, 99), locator(0, u64::MAX, 1)] {
            let error = bd.read(&loc).unwrap_err();
            assert!(
                matches!(
                    error,
                    PayloadError::OutOfBounds {
                        index: 0,
                        section_len: 4,
                        ..
                    }
                ),
                "{error:?}"
            );
        }
    }
}
