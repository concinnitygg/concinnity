//! The shipped shader file: a magic, the format version and the compiling
//! build's stamp, then every artifact under its platform and name.

use std::collections::BTreeMap;

#[cfg(any(backend_dx, backend_vk, backend_metal, test))]
use concinnity_core::platform::Platform;

// Leads the file, with the format's version and the stamp of the build that
// compiled it after it.
const MAGIC: &[u8; 8] = b"cnshadr\0";
const VERSION: u32 = 2;

// The shipped artifacts, keyed by platform and artifact name.
pub(super) type Artifacts = BTreeMap<(String, String), (u64, Vec<u8>)>;

/// Artifacts being collected for a file to ship.
#[cfg(any(backend_dx, backend_vk, backend_metal, test))]
#[derive(Default)]
pub(crate) struct ShippedSet(Artifacts);

#[cfg(any(backend_dx, backend_vk, backend_metal, test))]
impl ShippedSet {
    /// Add `name`'s artifact for `platform`, compiled from source of `digest`.
    pub(crate) fn insert(&mut self, platform: Platform, name: String, digest: u64, bytes: Vec<u8>) {
        self.0
            .insert((platform.key().to_string(), name), (digest, bytes));
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// The file holding every artifact collected.
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&crate::shader::stamp::SHIPPED_SHADER_STAMP.to_le_bytes());
        put_len(&mut out, self.0.len());
        for ((platform, name), (digest, bytes)) in &self.0 {
            put_bytes(&mut out, platform.as_bytes());
            put_bytes(&mut out, name.as_bytes());
            out.extend_from_slice(&digest.to_le_bytes());
            put_bytes(&mut out, bytes);
        }
        out
    }
}

#[cfg(any(backend_dx, backend_vk, backend_metal, test))]
fn put_len(out: &mut Vec<u8>, len: usize) {
    out.extend_from_slice(&u64::try_from(len).unwrap_or(u64::MAX).to_le_bytes());
}

#[cfg(any(backend_dx, backend_vk, backend_metal, test))]
fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_len(out, bytes.len());
    out.extend_from_slice(bytes);
}

// The artifacts in a shipped file, which must carry `stamp`.
pub(super) fn decode(bytes: &[u8], stamp: u64) -> Result<Artifacts, String> {
    let mut reader = Reader(bytes);
    if reader.take(MAGIC.len())? != MAGIC {
        return Err("not a shipped shader file".to_string());
    }
    let version = u32::from_le_bytes(reader.array()?);
    if version != VERSION {
        return Err(format!("format version {version}, not {VERSION}"));
    }
    let shipped = u64::from_le_bytes(reader.array()?);
    if shipped != stamp {
        return Err(format!(
            "compiled by a build stamped {shipped:016x}, not this player's {stamp:016x}; \
             export it again with the `concinnity` built beside this player"
        ));
    }
    let count = reader.len()?;
    let mut artifacts = Artifacts::new();
    for _ in 0..count {
        let platform = reader.text()?;
        let name = reader.text()?;
        let digest = u64::from_le_bytes(reader.array()?);
        let len = reader.len()?;
        let bytes = reader.take(len)?.to_vec();
        artifacts.insert((platform, name), (digest, bytes));
    }
    if !reader.0.is_empty() {
        return Err("trailing bytes".to_string());
    }
    Ok(artifacts)
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.0.len() {
            return Err("truncated".to_string());
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    fn len(&mut self) -> Result<usize, String> {
        usize::try_from(u64::from_le_bytes(self.array()?)).map_err(|e| e.to_string())
    }

    fn text(&mut self) -> Result<String, String> {
        let len = self.len()?;
        String::from_utf8(self.take(len)?.to_vec()).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::stamp::SHIPPED_SHADER_STAMP;

    #[test]
    fn a_shipped_file_reads_back_what_was_written() {
        let mut set = ShippedSet::default();
        set.insert(Platform::DirectX, "a.hlsl".into(), 7, vec![1, 2, 3]);
        set.insert(Platform::Vulkan, "a.hlsl".into(), 9, vec![4]);
        let decoded = decode(&set.encode(), SHIPPED_SHADER_STAMP).unwrap();
        assert_eq!(decoded, set.0);
        assert_eq!(set.len(), 2);
    }

    #[test]
    fn a_damaged_file_is_refused() {
        let mut set = ShippedSet::default();
        set.insert(Platform::Metal, "b".into(), 1, vec![0; 16]);
        let bytes = set.encode();
        assert!(decode(&bytes[..bytes.len() - 1], SHIPPED_SHADER_STAMP).is_err());
        assert!(decode(b"something else entirely", SHIPPED_SHADER_STAMP).is_err());
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(decode(&longer, SHIPPED_SHADER_STAMP).is_err());
        let mut other_version = bytes.clone();
        other_version[MAGIC.len()] = 1;
        assert!(decode(&other_version, SHIPPED_SHADER_STAMP).is_err());
        assert!(decode(&bytes, SHIPPED_SHADER_STAMP ^ 1).is_err());
    }
}
