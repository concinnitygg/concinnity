// Streamed texture and deferred mesh payload sources.

use hashbrown::HashMap;

use concinnity_engine::ecs::PayloadLocator;
use concinnity_host::store::blob::{BlobLayout, BlobLoadError, payload_section_start};

use concinnity_engine::render::streaming::pools::DeferredMeshPayload;

// Why a blob's payload section could not be located: the blob, and the load
// failure, whose message carries its cause.
#[derive(Debug, thiserror::Error)]
#[error("blob {blob_index}: {source}")]
pub(crate) struct PayloadSectionError {
    blob_index: u32,
    #[source]
    source: BlobLoadError,
}

// Blob `blob_index`'s file in `layout` and where its payload section starts in
// it, so a locator's payload-section offset becomes an absolute file offset.
pub(crate) fn blob_payload_section(
    layout: &BlobLayout,
    blob_index: u32,
) -> Result<(std::path::PathBuf, u64), PayloadSectionError> {
    let path = layout.path(blob_index);
    let start = payload_section_start(&path)
        .map_err(|source| PayloadSectionError { blob_index, source })?;
    Ok((path, start))
}

// Build the payload source for a streamed texture pool. With a `layout`, payloads
// are re-read from the blob file; otherwise the retained `payloads` stay in RAM.
pub(crate) fn build_texture_payload_source(
    payloads: Vec<Vec<u8>>,
    locators: &[PayloadLocator],
    layout: Option<&BlobLayout>,
) -> Result<std::sync::Arc<dyn super::texture::PayloadSource>, PayloadSectionError> {
    let Some(layout) = layout else {
        return Ok(std::sync::Arc::new(super::texture::MemPayloadSource::new(
            payloads,
        )));
    };
    let mut sections: HashMap<u32, (std::path::PathBuf, u64)> = HashMap::new();
    let mut disk_locators = Vec::with_capacity(locators.len());
    for loc in locators {
        let (path, start) = if let Some(section) = sections.get(&loc.blob_index) {
            section.clone()
        } else {
            let section = blob_payload_section(layout, loc.blob_index)?;
            sections.insert(loc.blob_index, section.clone());
            section
        };
        disk_locators.push(super::texture::DiskTextureLocator {
            path,
            file_offset: start + loc.offset,
            len: loc.len,
        });
    }
    Ok(std::sync::Arc::new(super::texture::DiskPayloadSource::new(
        disk_locators,
    )))
}

// A deferred mesh payload's absolute byte range in its blob file, or None
// (logged) when the blob's header cannot be read.
pub(crate) fn disk_mesh_payload(
    layout: &BlobLayout,
    locator: &PayloadLocator,
) -> Option<DeferredMeshPayload> {
    match blob_payload_section(layout, locator.blob_index) {
        Ok((path, start)) => Some(DeferredMeshPayload::Disk {
            path: path.to_string_lossy().into_owned(),
            offset: start + locator.offset,
            len: locator.len,
        }),
        Err(e) => {
            tracing::warn!("GraphicsSystem: deferred mesh {e}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::bake::texture;

    // A log line names the blob and every cause, down to the read's own error.
    #[test]
    fn a_payload_section_error_names_the_blob_and_its_causes() {
        let error = PayloadSectionError {
            blob_index: 3,
            source: BlobLoadError::Io {
                path: "data/3".into(),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "gone"),
            },
        };
        assert_eq!(error.to_string(), "blob 3: reading data/3 failed: gone");

        let error = PayloadSectionError {
            blob_index: 1,
            source: BlobLoadError::Format {
                path: "data/1".into(),
                source: concinnity_engine::blob::BlobError::ValidityMismatch(7),
            },
        };
        let text = error.to_string();
        assert!(
            text.starts_with("blob 1: data/1 is not usable world data: "),
            "{text}"
        );
        assert_eq!(text.matches("different version").count(), 1, "{text}");
    }

    fn rgba_payload(texel: [u8; 4]) -> Vec<u8> {
        texture::serialize(&texture::TextureImage::rgba8(1, 1, texel.to_vec()))
    }

    // A blob file named `index` beside the primary, its payload section
    // holding `payload`.
    fn write_blob(tmp: &concinnity_testing::TempTree, index: u32, payload: &[u8]) {
        use concinnity_host::store::blob::{BlobMeta, world_stamp};
        let image =
            concinnity_engine::blob::encode_cnb(world_stamp(), &BlobMeta::default(), payload)
                .expect("encodes");
        tmp.write(&index.to_string(), image);
    }

    // A disk source turns each locator's payload-section offset into a file
    // offset in the blob it names, the primary or an overflow sibling.
    #[test]
    fn a_disk_texture_source_reads_payloads_from_each_blob() {
        let tmp = concinnity_testing::TempTree::new();
        let (a, b, c) = (
            rgba_payload([1, 2, 3, 4]),
            rgba_payload([5, 6, 7, 8]),
            rgba_payload([9, 9, 9, 9]),
        );
        write_blob(&tmp, 0, &[a.as_slice(), b.as_slice()].concat());
        write_blob(&tmp, 1, &c);
        let at = |blob_index, offset: usize, len: usize| PayloadLocator {
            blob_index,
            offset: offset as u64,
            len: len as u64,
        };
        let locators = [
            at(0, 0, a.len()),
            at(1, 0, c.len()),
            at(0, a.len(), b.len()),
        ];
        let layout = BlobLayout::at(&tmp.join("0"));

        let src = build_texture_payload_source(Vec::new(), &locators, Some(&layout))
            .expect("every blob has a payload section");
        let texel = |id| src.fetch(id).expect("decodes").mips[0].data.clone();
        assert_eq!(texel(0), vec![1, 2, 3, 4]);
        assert_eq!(texel(1), vec![9, 9, 9, 9]);
        assert_eq!(texel(2), vec![5, 6, 7, 8]);
    }

    #[test]
    fn a_disk_mesh_payload_is_an_absolute_range_in_its_blob() {
        let tmp = concinnity_testing::TempTree::new();
        write_blob(&tmp, 0, b"meshbytes");
        let layout = BlobLayout::at(&tmp.join("0"));
        let locator = PayloadLocator {
            blob_index: 0,
            offset: 4,
            len: 5,
        };
        let Some(DeferredMeshPayload::Disk { path, offset, len }) =
            disk_mesh_payload(&layout, &locator)
        else {
            panic!("a readable blob gives a disk range");
        };
        let file = std::fs::read(&path).expect("the range names the blob file");
        let start = usize::try_from(offset).expect("fits");
        assert_eq!(&file[start..start + 5], b"bytes");
        assert_eq!(len, 5);

        let missing = PayloadLocator {
            blob_index: 2,
            ..locator
        };
        assert!(disk_mesh_payload(&layout, &missing).is_none());
    }

    // The RAM-resident source decodes a compiled texture payload on fetch.
    #[test]
    fn build_texture_payload_source_mem_backed_decodes_payload() {
        // 1x1 RGBA tagged payload via the shared serializer.
        let payload = texture::serialize(&texture::TextureImage::rgba8(
            1,
            1,
            vec![0x11, 0x22, 0x33, 0xFF],
        ));

        let src = build_texture_payload_source(vec![payload], &[], None).expect("mem source");
        let decoded = src.fetch(0).expect("decodes item 0");
        assert_eq!((decoded.width(), decoded.height()), (1, 1));
        assert_eq!(decoded.mips[0].data, vec![0x11, 0x22, 0x33, 0xFF]);
        // Out-of-range item id surfaces an error rather than panicking.
        assert!(src.fetch(1).is_err());
    }
}
