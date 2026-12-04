//! Runtime blob access: the state root's `data/` path layout, the payload
//! residency store, and all blob file I/O. `concinnity_engine::blob` owns the
//! format contract (schema, header, version, bytes <-> metadata) and is
//! deliberately I/O-free, so every read below is `fs` here plus a pure parse
//! there. Blob data is read-only at runtime; concinnity-cook writes what
//! `concinnity_engine::blob::encode_cnb` returns.
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use concinnity_core::math::SaturatingFrom;
pub use concinnity_engine::blob::{BLOB_MAGIC, HEADER_SIZE, WorldManifest};
use concinnity_engine::blob::{BlobError, parse_cnb, parse_payload_section_start, payload_section};

mod data;
mod error;

pub use error::BlobLoadError;

pub use concinnity_engine::SCHEMA_VERSION;
pub use concinnity_engine::blob::{BlobAssetDef, BlobMeta, ResourceRecord};
pub use data::BlobData;

// The primary blob this process reads, named by whatever anchored it. Process
// state because payloads stream off disk long after startup: a locator resolved
// mid-frame has no caller to carry the layout down from.
fn anchored_primary() -> &'static Mutex<Option<PathBuf>> {
    static PRIMARY: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();
    PRIMARY.get_or_init(|| Mutex::new(None))
}

// Anchor the process's blob layout on `primary`: that file is blob 0 and its
// siblings named by index are the overflow payload blobs. Reached only through
// `load_raw_at`, so a process addresses the blobs it actually opened.
fn anchor(primary: &Path) {
    *anchored_primary()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(primary.to_path_buf());
}

// Blob 0 is the primary blob; every other index names an overflow sibling.
const PRIMARY_INDEX: u32 = 0;

/// The primary blob inside `data_dir`: blob 0, holding the metadata block plus
/// the first payload section. What a host opens when it reads a state tree's
/// `data/`, and what a build writes there.
pub fn primary_in(data_dir: &Path) -> PathBuf {
    data_dir.join(PRIMARY_INDEX.to_string())
}

/// Format a blob file path for a given index. Blob 0 is the primary blob
/// [`load_raw_at`] opened (the metadata block plus the first payload section);
/// higher indices are overflow payload blobs, which are always its siblings.
/// The format crate is path-agnostic; this layout knowledge stays here.
///
/// `None` before any load, so there is no layout to resolve against.
pub fn blob_path(index: u32) -> Option<PathBuf> {
    let primary = anchored_primary()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    resolve_blob_path(primary.as_deref(), index)
}

// Pure resolution split out so the sibling naming is unit-testable without the
// process-global anchor.
fn resolve_blob_path(primary: Option<&Path>, index: u32) -> Option<PathBuf> {
    let primary = primary?;
    Some(if index == PRIMARY_INDEX {
        primary.to_path_buf()
    } else {
        primary
            .parent()
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
            .join(index.to_string())
    })
}

/// Read and deserialize a blob's metadata section (component defs + resource
/// records). Returns (meta, `payload_start_offset`).
///
/// # Errors
///
/// Returns an error if the file cannot be read or its header and metadata do
/// not parse.
pub fn read_cnb(path: &Path) -> Result<(BlobMeta, usize), BlobLoadError> {
    parse_primary(&read_file(path)?).map_err(|source| BlobLoadError::format(path, source))
}

/// Byte offset within a blob file at which its payload section begins. Reads
/// only the header; the disk-backed streaming source uses it to turn a
/// `PayloadLocator` offset into an absolute file offset.
///
/// # Errors
///
/// Returns an error if the file cannot be opened, or its header cannot be read
/// or does not parse.
pub fn payload_section_start(path: &Path) -> Result<u64, BlobLoadError> {
    let mut file = fs::File::open(path).map_err(|source| BlobLoadError::io(path, source))?;
    let mut header = [0u8; HEADER_SIZE];
    file.read_exact(&mut header)
        .map_err(|source| BlobLoadError::io(path, source))?;
    parse_payload_section_start::<BlobMeta>(&header)
        .map_err(|source| BlobLoadError::format(path, source))
}

// Read just the payload section of an overflow blob file into memory.
fn read_payload_section(path: &Path) -> Result<Vec<u8>, BlobLoadError> {
    Ok(overflow_section(read_file(path)?))
}

fn read_file(path: &Path) -> Result<Vec<u8>, BlobLoadError> {
    fs::read(path).map_err(|source| BlobLoadError::io(path, source))
}

// A primary blob's metadata and where its payload section starts, refused when
// its manifest does not match its records, since every count a loader sizes by
// comes from the manifest.
fn parse_primary(image: &[u8]) -> Result<(BlobMeta, usize), BlobError> {
    let (meta, payload_start) = parse_cnb::<BlobMeta>(SCHEMA_VERSION, image)?;
    meta.verify_manifest()?;
    Ok((meta, payload_start))
}

// A primary blob image split into its metadata and its payload section, the
// payload moved down in place rather than copied into a second buffer.
fn split_primary(mut image: Vec<u8>) -> Result<(BlobMeta, Vec<u8>), BlobError> {
    let (meta, payload_start) = parse_primary(&image)?;
    image.drain(..payload_start);
    Ok((meta, image))
}

// An overflow blob image's payload section, moved down in place. Overflow
// blobs carry no metadata, so the read is lenient: an image too short for a
// header yields an empty section.
fn overflow_section(mut image: Vec<u8>) -> Vec<u8> {
    let start = image.len() - payload_section(&image).len();
    image.drain(..start);
    image
}

/// Load the blob file at `primary` and the payload store around it, anchoring
/// the process's blob layout on it, so a world written to `data/0` reads
/// `data/1`, `data/2`, ... beside it. The anchor outlives the call because
/// payloads stream off disk long after startup: a locator resolved mid-frame
/// has no caller to carry the layout down from.
///
/// Only blob 0's payload section is read here; overflow blobs (named by the
/// manifest's `max_blob_index`) start unloaded and `BlobData::read()` pulls
/// each from disk the first time a locator needs it. Defs are not resolved into
/// runtime `Asset`s: that resolution depends on the component registry, so it
/// lives with the caller that builds the `World` (concinnity-runtime's `blob`).
///
/// # Errors
///
/// Returns an error if a blob file cannot be read or does not parse.
pub fn load_raw_at(primary: &Path) -> Result<(BlobMeta, BlobData), BlobLoadError> {
    anchor(primary);
    load_raw_from(blob_path)
}

/// How many blob files the world whose primary blob is `primary` spans,
/// counting the primary, saturating at `u32::MAX`: what a caller holding no
/// files fetches before [`load_raw_in_memory`].
///
/// # Errors
///
/// Returns an error if `primary` does not parse.
pub fn blobs_spanned(primary: &[u8]) -> Result<u32, BlobLoadError> {
    let (meta, _) = parse_primary(primary).map_err(|source| BlobLoadError::FormatInMemory {
        index: PRIMARY_INDEX,
        source,
    })?;
    Ok(meta.manifest.max_blob_index.saturating_add(1))
}

/// Load a world whose blob files are already in memory, as a page that fetched
/// them holds them: `blobs[0]` is the primary blob and each further entry the
/// overflow blob of that index ([`blobs_spanned`] says how many). Every
/// payload section stays resident, since there is no file to read it back
/// from, so the store is not disk-backed. Nothing is anchored and no path is
/// read. Blobs past the ones the world spans are dropped with a warning.
///
/// # Errors
///
/// Returns an error if the primary blob does not parse, or the world names an
/// overflow blob `blobs` does not hold.
pub fn load_raw_in_memory(blobs: Vec<Vec<u8>>) -> Result<(BlobMeta, BlobData), BlobLoadError> {
    let mut blobs = blobs.into_iter();
    let primary = blobs.next().ok_or(BlobLoadError::MissingBlob {
        index: PRIMARY_INDEX,
    })?;
    let (meta, blob0_payload) =
        split_primary(primary).map_err(|source| BlobLoadError::FormatInMemory {
            index: PRIMARY_INDEX,
            source,
        })?;
    // Checked before anything is sized by it, since the span comes from the
    // bytes and a damaged one can name blobs no page ever fetched.
    let overflow = usize::saturating_from(meta.manifest.max_blob_index);
    if blobs.len() < overflow {
        return Err(BlobLoadError::MissingBlob {
            index: u32::saturating_from(blobs.len()).saturating_add(1),
        });
    }
    let mut sections = Vec::with_capacity(overflow + 1);
    sections.push(Some(blob0_payload));
    sections.extend(
        blobs
            .by_ref()
            .take(overflow)
            .map(|blob| Some(overflow_section(blob))),
    );
    let extra = blobs.len();
    if extra > 0 {
        tracing::warn!(
            "{extra} blob(s) past the {} this world spans were dropped",
            overflow + 1
        );
    }
    Ok((meta, BlobData::new(sections)))
}

// `load_raw_at` against an injected layout, so the eager/deferred split can be
// exercised without the process-global data-dir anchor.
fn load_raw_from(
    blob_path: impl Fn(u32) -> Option<PathBuf>,
) -> Result<(BlobMeta, BlobData), BlobLoadError> {
    let primary = blob_path(0).ok_or(BlobLoadError::NoStateRoot)?;
    let (meta, blob0_payload) = split_primary(read_file(&primary)?)
        .map_err(|source| BlobLoadError::format(&primary, source))?;
    tracing::debug!("Loaded blob 0 payload ({} bytes)", blob0_payload.len());
    let overflow_paths = (1..=meta.manifest.max_blob_index)
        .map(|i| blob_path(i).ok_or(BlobLoadError::NoStateRoot))
        .collect::<Result<Vec<_>, _>>()?;

    let blob_data = BlobData::from_blob_files(blob0_payload, overflow_paths);
    Ok((meta, blob_data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::blob::encode_cnb;

    #[test]
    fn an_anchored_primary_owns_blob_zero_and_its_siblings() {
        // Blob 0 is the file named verbatim (whatever it is called); every
        // overflow blob is its sibling named by index. Built through `join` so
        // the separator is the platform's.
        let primary = Path::new("out").join("blobs").join("0");
        assert_eq!(
            resolve_blob_path(Some(&primary), 0).as_deref(),
            Some(primary.as_path())
        );
        assert_eq!(
            resolve_blob_path(Some(&primary), 2),
            Some(Path::new("out").join("blobs").join("2"))
        );

        // A bare file name hangs its siblings off the working directory.
        assert_eq!(
            resolve_blob_path(Some(Path::new("0")), 1).as_deref(),
            Some(Path::new("1"))
        );

        // A state tree's `data/` is just a primary named `<tree>/data/0`, so
        // the overflow blobs land beside it the same way.
        let tree = crate::store::paths::StateTree::at(Path::new("/proj"));
        let data = tree.data_dir().join("0");
        assert_eq!(
            resolve_blob_path(Some(&data), 3),
            Some(tree.data_dir().join("3"))
        );
    }

    // With nothing anchored there is no layout to resolve against, which is
    // what turns a blob read into `NoStateRoot` rather than a read of some path
    // relative to the working directory.
    #[test]
    fn without_an_anchor_there_is_no_path() {
        assert_eq!(resolve_blob_path(None, 0), None);
        assert_eq!(resolve_blob_path(None, 3), None);
    }

    // A file that was read but cannot be used is not a disk failure, and the
    // reader is the only place that knows which file the bytes came from, so
    // the failure has to name both the path and what the format rejected.
    #[test]
    fn a_format_failure_names_the_file_and_keeps_its_cause() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("0");
        fs::write(&path, vec![0xabu8; HEADER_SIZE * 2]).unwrap();

        let error = read_cnb(&path).unwrap_err();
        assert!(
            matches!(
                error,
                BlobLoadError::Format {
                    source: BlobError::BadMagic,
                    ..
                }
            ),
            "{error:?}"
        );
        assert!(
            error.to_string().contains(&*path.to_string_lossy()),
            "{error}"
        );
        assert!(
            std::error::Error::source(&error).is_some(),
            "the format error stays reachable"
        );
    }

    // The other half of the split the flat code could not express: a file that
    // was never read at all.
    #[test]
    fn a_missing_file_reports_the_io_failure_that_found_it() {
        let error = read_cnb(Path::new("/nonexistent/cn/blob/path.cnb")).unwrap_err();
        let BlobLoadError::Io { source, .. } = &error else {
            panic!("expected an io failure, got {error:?}");
        };
        assert_eq!(source.kind(), std::io::ErrorKind::NotFound);
    }

    #[test]
    fn read_payload_section_returns_empty_for_a_short_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("short");
        fs::write(&path, vec![0u8; HEADER_SIZE - 1]).unwrap();
        assert!(read_payload_section(&path).unwrap().is_empty());
    }

    #[test]
    fn payload_section_start_skips_header_and_meta() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("0");
        let image = encode_cnb(SCHEMA_VERSION, &BlobMeta::default(), b"payloadbytes").unwrap();
        fs::write(&path, &image).unwrap();

        let start = payload_section_start(&path).expect("section start");
        assert_eq!(&image[usize::saturating_from(start)..], b"payloadbytes");
    }

    #[test]
    fn payload_section_start_rejects_bad_magic() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad");
        fs::write(&path, vec![0u8; HEADER_SIZE]).unwrap();
        assert!(matches!(
            payload_section_start(&path),
            Err(BlobLoadError::Format {
                source: BlobError::BadMagic,
                ..
            })
        ));
    }

    #[test]
    fn load_raw_reads_blob0_eagerly_and_defers_overflow() {
        use concinnity_engine::ecs::PayloadLocator;

        let dir = tempfile::tempdir().unwrap();
        let path_for = |idx: u32| Some(dir.path().join(idx.to_string()));

        // Blob 0: one def whose payload lives in overflow blob 1. The manifest
        // is derived exactly as cook derives it; `load_raw_from` trusts its
        // `max_blob_index` to name the overflow file.
        let defs = vec![BlobAssetDef {
            name: None,
            discriminant: 1,
            args_bytes: Vec::new(),
            payload: Some(PayloadLocator {
                blob_index: 1,
                offset: 0,
                len: 8,
            }),
        }];
        let meta = BlobMeta {
            manifest: WorldManifest::from_records(&defs, &[]),
            defs,
            resources: Vec::new(),
            scene_groups: Vec::new(),
            mesh_bounds: Vec::new(),
            physics_budget: None,
        };
        fs::write(
            path_for(0).unwrap(),
            encode_cnb(SCHEMA_VERSION, &meta, b"primary").unwrap(),
        )
        .unwrap();
        fs::write(
            path_for(1).unwrap(),
            encode_cnb(SCHEMA_VERSION, &BlobMeta::default(), b"overflow").unwrap(),
        )
        .unwrap();

        let (meta, mut bd) = load_raw_from(path_for).expect("load");
        assert_eq!(meta.defs.len(), 1);
        assert!(meta.resources.is_empty());
        assert_eq!(meta.manifest.component_counts, vec![(1, 1)]);
        assert!(bd.disk_backed());
        // Blob 0 resident, blob 1 deferred until its first read.
        assert!(bd.is_loaded(0));
        assert!(!bd.is_loaded(1));
        let loc = meta.defs[0].payload.clone().unwrap();
        assert_eq!(bd.read(&loc).expect("overflow read"), b"overflow");
        assert!(bd.is_loaded(1));
    }

    // A primary blob with one def whose payload is in blob 0 and one whose
    // payload is in overflow blob 1, and that overflow blob.
    fn primary_and_overflow() -> (Vec<u8>, Vec<u8>) {
        use concinnity_engine::ecs::PayloadLocator;
        let def = |blob_index, offset, len| BlobAssetDef {
            name: None,
            discriminant: 1,
            args_bytes: Vec::new(),
            payload: Some(PayloadLocator {
                blob_index,
                offset,
                len,
            }),
        };
        let defs = vec![def(0, 1, 6), def(1, 0, 8)];
        let meta = BlobMeta {
            manifest: WorldManifest::from_records(&defs, &[]),
            defs,
            resources: Vec::new(),
            scene_groups: Vec::new(),
            mesh_bounds: Vec::new(),
            physics_budget: None,
        };
        (
            encode_cnb(SCHEMA_VERSION, &meta, b"primary").unwrap(),
            encode_cnb(SCHEMA_VERSION, &BlobMeta::default(), b"overflow").unwrap(),
        )
    }

    #[test]
    fn blobs_in_memory_load_resident_and_read_their_payloads() {
        let (primary, overflow) = primary_and_overflow();
        assert_eq!(blobs_spanned(&primary).expect("spanned"), 2);
        let (meta, mut bd) = load_raw_in_memory(vec![primary, overflow]).expect("load");
        assert_eq!(meta.defs.len(), 2);
        assert!(!bd.disk_backed());
        assert!(bd.is_loaded(0));
        assert!(bd.is_loaded(1));
        let in_primary = meta.defs[0].payload.clone().unwrap();
        assert_eq!(bd.read(&in_primary).expect("primary read"), b"rimary");
        let in_overflow = meta.defs[1].payload.clone().unwrap();
        assert_eq!(bd.read(&in_overflow).expect("overflow read"), b"overflow");
    }

    // A span far past what was handed over is refused before anything is
    // sized by it.
    #[test]
    fn a_world_spanning_far_more_blobs_than_handed_over_is_refused() {
        use concinnity_engine::ecs::PayloadLocator;
        let defs = vec![BlobAssetDef {
            name: None,
            discriminant: 1,
            args_bytes: Vec::new(),
            payload: Some(PayloadLocator {
                blob_index: u32::MAX,
                offset: 0,
                len: 1,
            }),
        }];
        let meta = BlobMeta {
            manifest: WorldManifest::from_records(&defs, &[]),
            defs,
            ..BlobMeta::default()
        };
        let primary = encode_cnb(SCHEMA_VERSION, &meta, b"").unwrap();
        assert_eq!(blobs_spanned(&primary).expect("spanned"), u32::MAX);
        assert!(matches!(
            load_raw_in_memory(vec![primary]),
            Err(BlobLoadError::MissingBlob { index: 1 })
        ));
    }

    // A manifest that does not summarize its records is refused as corrupt.
    #[test]
    fn a_manifest_that_does_not_match_its_records_is_refused() {
        let mut meta = BlobMeta::default();
        meta.manifest.max_blob_index = 3;
        let primary = encode_cnb(SCHEMA_VERSION, &meta, b"").unwrap();
        assert!(matches!(
            load_raw_in_memory(vec![primary]),
            Err(BlobLoadError::FormatInMemory {
                index: 0,
                source: BlobError::ManifestMismatch,
            })
        ));
    }

    // Blobs past the ones the world spans are dropped, not loaded as payload.
    #[test]
    fn blobs_in_memory_past_the_world_are_dropped() {
        let (primary, overflow) = primary_and_overflow();
        let (_, mut bd) =
            load_raw_in_memory(vec![primary, overflow, b"extra".to_vec()]).expect("load");
        let past = concinnity_engine::ecs::PayloadLocator {
            blob_index: 2,
            offset: 0,
            len: 1,
        };
        assert!(bd.read(&past).is_err());
    }

    #[test]
    fn a_world_missing_an_overflow_blob_in_memory_names_it() {
        let (primary, _) = primary_and_overflow();
        assert!(matches!(
            load_raw_in_memory(vec![primary]),
            Err(BlobLoadError::MissingBlob { index: 1 })
        ));
        assert!(matches!(
            load_raw_in_memory(Vec::new()),
            Err(BlobLoadError::MissingBlob { index: 0 })
        ));
    }

    #[test]
    fn an_unusable_primary_in_memory_names_its_index_and_keeps_its_cause() {
        let Err(error) = load_raw_in_memory(vec![vec![0xab; HEADER_SIZE * 2]]) else {
            panic!("an unusable primary loaded");
        };
        assert!(
            matches!(
                error,
                BlobLoadError::FormatInMemory {
                    index: 0,
                    source: BlobError::BadMagic,
                }
            ),
            "{error:?}"
        );
        assert!(std::error::Error::source(&error).is_some());
    }

    // A layout that resolves to nothing is the uninstalled-state-root case, and
    // it has to name itself rather than folding onto a file-not-found.
    #[test]
    fn load_raw_without_a_layout_reports_no_state_root() {
        assert!(matches!(
            load_raw_from(|_| None),
            Err(BlobLoadError::NoStateRoot)
        ));
    }
}
