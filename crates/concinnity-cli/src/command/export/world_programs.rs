//! The world's own shader programs, read back from the blobs an export ships.

use std::fmt::Display;
use std::io;
use std::path::Path;

use concinnity_engine::blob::BlobAssetDef;
use concinnity_engine::components::{SdfVolume, Shader, ShaderPrograms};
use concinnity_engine::ecs::{ComponentSlot, PayloadStore};
use concinnity_engine::error::PayloadError;
use concinnity_engine::render::sdf::programs::SdfPrograms;
use concinnity_host::store::blob::{load_raw_at, primary_in};
use concinnity_host::thread::asset_id::name_of;
use concinnity_runtime::{WorldField, WorldPrograms};

/// Every `Shader` and `SdfVolume` payload in the blobs under `data_dir`, which
/// this thread must have built for errors to name an asset as the world does.
pub(super) fn read_world_programs(data_dir: &Path) -> io::Result<WorldPrograms> {
    let (meta, mut payloads) = load_raw_at(&primary_in(data_dir)).map_err(io::Error::other)?;
    let mut world = WorldPrograms::default();
    for def in &meta.defs {
        let Some(locator) = &def.payload else {
            continue;
        };
        if def.discriminant == Shader::DISCRIMINANT {
            let shader = decode(
                "Shader",
                def,
                payloads.read(locator),
                ShaderPrograms::decode,
            )?;
            world.shaders.push(shader);
        } else if def.discriminant == SdfVolume::DISCRIMINANT {
            let programs = decode(
                "SdfVolume",
                def,
                payloads.read(locator),
                SdfPrograms::decode,
            )?;
            world.fields.push(WorldField {
                name: asset_name(def),
                programs,
            });
        }
    }
    Ok(world)
}

// `payload` decoded, or an error naming the asset `def` records.
fn decode<T, E: Display>(
    kind: &str,
    def: &BlobAssetDef,
    payload: Result<&[u8], PayloadError>,
    decode: impl FnOnce(&[u8]) -> Result<T, E>,
) -> io::Result<T> {
    let failed = |what: &str, e: &dyn Display| {
        io::Error::other(format!("{kind} '{}': {what}: {e}", asset_name(def)))
    };
    let bytes = payload.map_err(|e| failed("compiled programs unreadable", &e))?;
    decode(bytes).map_err(|e| failed("compiled programs do not decode", &e))
}

// The asset's declared name, or its id where this thread did not build it.
fn asset_name(def: &BlobAssetDef) -> String {
    def.name.map_or_else(String::new, |id| {
        name_of(id).unwrap_or_else(|| format!("#{}", id.0))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::blob::{
        BlobMeta, PayloadLocator, WorldManifest, encode_cnb, world_stamp,
    };
    use concinnity_engine::components::{ShaderSource, Window};
    use concinnity_host::thread::asset_id::intern;

    fn def(discriminant: u8, payload: Option<PayloadLocator>) -> BlobAssetDef {
        BlobAssetDef {
            name: None,
            discriminant,
            args_bytes: Vec::new(),
            payload,
        }
    }

    fn at(blob_index: u32, offset: usize, len: usize) -> PayloadLocator {
        PayloadLocator {
            blob_index,
            offset: offset as u64,
            len: len as u64,
        }
    }

    fn holding(defs: Vec<BlobAssetDef>) -> BlobMeta {
        BlobMeta {
            manifest: WorldManifest::from_records(&defs, &[]),
            defs,
            ..BlobMeta::default()
        }
    }

    fn write_blob(dir: &Path, index: u32, meta: &BlobMeta, payload: &[u8]) {
        let image = encode_cnb(world_stamp(), meta, payload).unwrap();
        std::fs::write(dir.join(index.to_string()), image).unwrap();
    }

    // A volume's payload in an overflow blob is read as the primary's are, and
    // neither another type's payload nor a Shader without one is taken.
    #[test]
    fn every_shader_and_field_payload_is_read_from_its_blob() {
        crate::test_support::own_process();
        let shader = ShaderPrograms {
            name: "wall".to_string(),
            ..ShaderPrograms::default()
        };
        let field = SdfPrograms {
            field: ShaderSource {
                path: "blob.hlsl".to_string(),
                text: "// map".to_string(),
            },
            programs: Vec::new(),
        };
        let other = b"pixels";
        let shader_bytes = shader.encode().unwrap();
        let field_bytes = field.encode().unwrap();
        let primary = [other.as_slice(), &shader_bytes].concat();

        let defs = vec![
            def(Window::DISCRIMINANT, Some(at(0, 0, other.len()))),
            def(
                Shader::DISCRIMINANT,
                Some(at(0, other.len(), shader_bytes.len())),
            ),
            def(Shader::DISCRIMINANT, None),
            BlobAssetDef {
                name: Some(intern("blob")),
                ..def(SdfVolume::DISCRIMINANT, Some(at(1, 0, field_bytes.len())))
            },
        ];
        let tmp = tempfile::tempdir().unwrap();
        write_blob(tmp.path(), 0, &holding(defs), &primary);
        write_blob(tmp.path(), 1, &BlobMeta::default(), &field_bytes);

        let world = read_world_programs(tmp.path()).unwrap();
        assert_eq!(world.shaders, [shader]);
        let blob = WorldField {
            name: "blob".to_string(),
            programs: field,
        };
        assert_eq!(world.fields, [blob]);
    }

    // A payload that does not decode, and one past the end of its blob, each
    // name the asset.
    #[test]
    fn an_unusable_payload_names_its_asset() {
        crate::test_support::own_process();
        let tmp = tempfile::tempdir().unwrap();
        let damaged = [0xff; 3];
        for (kind, discriminant) in [
            ("Shader", Shader::DISCRIMINANT),
            ("SdfVolume", SdfVolume::DISCRIMINANT),
        ] {
            for (len, what) in [(3, "do not decode"), (99, "unreadable")] {
                let record = BlobAssetDef {
                    name: Some(intern("broken")),
                    ..def(discriminant, Some(at(0, 0, len)))
                };
                write_blob(tmp.path(), 0, &holding(vec![record]), &damaged);
                let err = read_world_programs(tmp.path()).unwrap_err().to_string();
                assert!(err.contains(&format!("{kind} 'broken'")), "{err}");
                assert!(err.contains(what), "{err}");
            }
        }
    }

    #[test]
    fn a_data_directory_with_no_blobs_is_an_error() {
        crate::test_support::own_process();
        let tmp = tempfile::tempdir().unwrap();
        assert!(read_world_programs(tmp.path()).is_err());
    }
}
