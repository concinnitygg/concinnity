//! Committed textures a compute kernel writes through a UAV and any shader
//! stage reads: the sky's tables and cloud targets and the water's fields. Each
//! rests in [`RESTING`]; its pass opens it for unordered access and closes it
//! again.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::error::map_hresult;
use super::texture::{write_format_srv, write_format_uav};

pub(super) const RESTING: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;

#[derive(Clone, Copy)]
pub(super) enum Slices {
    // Layers of a 2D texture: 1 for a plain one, 6 for a cube.
    Layers(u32),
    // The depth of a volume.
    Depth(u32),
}

#[derive(Clone, Copy)]
pub(super) struct StorageTexture<'a> {
    pub size: [u32; 2],
    pub slices: Slices,
    pub mips: u32,
    pub format: DXGI_FORMAT,
    // What to call the texture in an error.
    pub label: &'a str,
}

impl<'a> StorageTexture<'a> {
    // A single-level 2D texture.
    pub(super) fn flat(size: [u32; 2], format: DXGI_FORMAT, label: &'a str) -> Self {
        Self {
            size,
            slices: Slices::Layers(1),
            mips: 1,
            format,
            label,
        }
    }

    // A single-level volume, `size` texels a side.
    pub(super) fn volume(size: u32, format: DXGI_FORMAT, label: &'a str) -> Self {
        Self {
            slices: Slices::Depth(size),
            ..Self::flat([size; 2], format, label)
        }
    }

    fn desc(&self) -> D3D12_RESOURCE_DESC {
        let (dimension, slices) = match self.slices {
            Slices::Layers(n) => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, n),
            Slices::Depth(n) => (D3D12_RESOURCE_DIMENSION_TEXTURE3D, n),
        };
        D3D12_RESOURCE_DESC {
            Dimension: dimension,
            Width: u64::from(self.size[0]),
            Height: self.size[1],
            DepthOrArraySize: u16::saturating_from(slices),
            MipLevels: u16::saturating_from(self.mips),
            Format: self.format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        }
    }

    // Create the texture, in [`RESTING`].
    pub(super) fn create(&self, device: &ID3D12Device) -> RenderResult<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = self.desc();
        let label = self.label;
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: the create descriptor and every pointer it borrows are live for the call, and
        // the new COM object lands in a binding that owns it.
        unsafe {
            device.CreateCommittedResource(
                &raw const heap,
                D3D12_HEAP_FLAG_NONE,
                &raw const desc,
                RESTING,
                None,
                &raw mut out,
            )
        }
        .map_err(|e| map_hresult(e.code(), &format!("create {label}")))?;
        out.ok_or_else(|| RenderError::Other(format!("create {label} returned None")))
    }

    // Create the texture with a view of its first level and layer, or of the
    // whole volume, at `srv_cpu` and `uav_cpu`.
    pub(super) fn create_with_views(
        &self,
        device: &ID3D12Device,
        srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
        uav_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> RenderResult<ID3D12Resource> {
        let resource = self.create(device)?;
        match self.slices {
            Slices::Layers(_) => {
                write_format_srv(device, &resource, srv_cpu, self.format);
                write_format_uav(device, &resource, uav_cpu, self.format);
            }
            Slices::Depth(depth) => {
                write_volume_views(device, &resource, self.format, depth, srv_cpu, uav_cpu);
            }
        }
        Ok(resource)
    }
}

fn write_volume_views(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    format: DXGI_FORMAT,
    depth: u32,
    srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    uav_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture3D: D3D12_TEX3D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture3D: D3D12_TEX3D_UAV {
                MipSlice: 0,
                FirstWSlice: 0,
                WSize: depth,
            },
        },
    };
    // SAFETY: `srv` and `resource` are live for the call, and `srv_cpu` addresses a slot this
    // context reserved in a heap it owns.
    unsafe { device.CreateShaderResourceView(resource, Some(&raw const srv), srv_cpu) };
    // SAFETY: `uav` and `resource` are live for the call, and `uav_cpu` is another reserved slot
    // in that same owned heap.
    unsafe { device.CreateUnorderedAccessView(resource, None, Some(&raw const uav), uav_cpu) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_volume_is_3d_and_a_layered_texture_is_2d() {
        let format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let volume = StorageTexture::volume(32, format, "volume").desc();
        assert_eq!(volume.Dimension, D3D12_RESOURCE_DIMENSION_TEXTURE3D);
        assert_eq!((volume.Width, volume.Height), (32, 32));
        assert_eq!(volume.DepthOrArraySize, 32);

        let cube = StorageTexture {
            slices: Slices::Layers(6),
            mips: 3,
            ..StorageTexture::flat([16, 8], format, "cube")
        }
        .desc();
        assert_eq!(cube.Dimension, D3D12_RESOURCE_DIMENSION_TEXTURE2D);
        assert_eq!((cube.Width, cube.Height), (16, 8));
        assert_eq!((cube.DepthOrArraySize, cube.MipLevels), (6, 3));
        assert_eq!(cube.Flags, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    }
}
