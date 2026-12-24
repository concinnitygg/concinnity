//! Shader-resource views: what a view covers, and the one place it is written.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

// The part of a texture a view covers.
#[derive(Clone, Copy)]
pub(in crate::directx) enum SrvShape {
    // `mips` levels of a 2D texture from `first_mip`.
    Flat {
        first_mip: u32,
        mips: u32,
    },
    // A multisampled 2D texture.
    Multisampled,
    // `mips` levels from `first_mip` of the first `layers` layers.
    Layers {
        first_mip: u32,
        mips: u32,
        layers: u32,
    },
    // The first `mips` levels of a cube.
    Cube {
        mips: u32,
    },
    // The first `mips` levels of the first `cubes` cubes of an array.
    CubeArray {
        mips: u32,
        cubes: u32,
    },
    // The first level of a 3D texture.
    Volume,
}

impl SrvShape {
    // The first level of a 2D texture.
    pub(in crate::directx) const FLAT: Self = Self::Flat {
        first_mip: 0,
        mips: 1,
    };
}

// A shader-resource view of a texture, read as `format`.
#[derive(Clone, Copy)]
pub(in crate::directx) struct Srv {
    pub format: DXGI_FORMAT,
    pub shape: SrvShape,
}

impl Srv {
    // The first level of a 2D texture.
    pub(in crate::directx) const fn flat(format: DXGI_FORMAT) -> Self {
        Self {
            format,
            shape: SrvShape::FLAT,
        }
    }

    fn desc(self) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
        let (dimension, view) = match self.shape {
            SrvShape::Flat { first_mip, mips } => (
                D3D12_SRV_DIMENSION_TEXTURE2D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MostDetailedMip: first_mip,
                        MipLevels: mips,
                        PlaneSlice: 0,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            ),
            SrvShape::Multisampled => (
                D3D12_SRV_DIMENSION_TEXTURE2DMS,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DMS: D3D12_TEX2DMS_SRV {
                        UnusedField_NothingToDefine: 0,
                    },
                },
            ),
            SrvShape::Layers {
                first_mip,
                mips,
                layers,
            } => (
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: first_mip,
                        MipLevels: mips,
                        FirstArraySlice: 0,
                        ArraySize: layers,
                        PlaneSlice: 0,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            ),
            SrvShape::Cube { mips } => (
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCube: D3D12_TEXCUBE_SRV {
                        MostDetailedMip: 0,
                        MipLevels: mips,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            ),
            SrvShape::CubeArray { mips, cubes } => (
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: mips,
                        First2DArrayFace: 0,
                        NumCubes: cubes,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            ),
            SrvShape::Volume => (
                D3D12_SRV_DIMENSION_TEXTURE3D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            ),
        };
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: self.format,
            ViewDimension: dimension,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: view,
        }
    }

    // Write the view of `resource` at `srv_cpu`, a slot the caller reserved in a
    // heap it owns. Without a resource it is a null view, which reads zero.
    pub(in crate::directx) fn write(
        self,
        device: &ID3D12Device,
        resource: Option<&ID3D12Resource>,
        srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let desc = self.desc();
        // SAFETY: the view descriptor and the resource it names, if any, are live for the call, and
        // the destination handle addresses a slot the caller reserved for the view in a heap it
        // owns.
        unsafe { device.CreateShaderResourceView(resource, Some(&raw const desc), srv_cpu) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_FLOAT;

    fn desc(shape: SrvShape) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
        Srv {
            format: DXGI_FORMAT_R32_FLOAT,
            shape,
        }
        .desc()
    }

    #[test]
    fn a_flat_view_starts_at_its_first_level() {
        let desc = desc(SrvShape::Flat {
            first_mip: 2,
            mips: 3,
        });
        assert_eq!(desc.Format, DXGI_FORMAT_R32_FLOAT);
        assert_eq!(desc.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
        // SAFETY: the dimension above names the union's 2D member.
        let view = unsafe { desc.Anonymous.Texture2D };
        assert_eq!((view.MostDetailedMip, view.MipLevels), (2, 3));
    }

    #[test]
    fn a_layered_view_covers_every_layer_it_names() {
        let desc = desc(SrvShape::Layers {
            first_mip: 1,
            mips: 1,
            layers: 4,
        });
        assert_eq!(desc.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the dimension above names the union's array member.
        let view = unsafe { desc.Anonymous.Texture2DArray };
        assert_eq!((view.MostDetailedMip, view.MipLevels), (1, 1));
        assert_eq!((view.FirstArraySlice, view.ArraySize), (0, 4));
    }
}
