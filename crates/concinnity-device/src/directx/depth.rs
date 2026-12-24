// The core depth convention in D3D12 terms.

use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::depth::{DEPTH_CLEAR, DEPTH_INCLUSIVE_COMPARE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_D32_FLOAT, DXGI_SAMPLE_DESC,
};

use crate::directx::error::map_hresult;
use crate::directx::pso::CompareOp;

// The optimized clear a `D32_FLOAT` depth resource is created with: the value
// its passes clear it to, so the clear takes the fast path.
pub(in crate::directx) fn optimized_clear() -> D3D12_CLEAR_VALUE {
    optimized_clear_of(DXGI_FORMAT_D32_FLOAT)
}

// The same clear for a depth resource of `format`.
pub(in crate::directx) fn optimized_clear_of(format: DXGI_FORMAT) -> D3D12_CLEAR_VALUE {
    D3D12_CLEAR_VALUE {
        Format: format,
        Anonymous: D3D12_CLEAR_VALUE_0 {
            DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                Depth: DEPTH_CLEAR,
                Stencil: 0,
            },
        },
    }
}

// A 2D depth target cleared to the engine's far depth.
pub(in crate::directx) struct DepthTarget {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    // `D32_FLOAT`, or its typeless form where the target is also sampled.
    pub format: DXGI_FORMAT,
    // Beside the depth-stencil use every target has.
    pub flags: D3D12_RESOURCE_FLAGS,
    // Names the target in errors.
    pub label: &'static str,
}

impl DepthTarget {
    fn desc(&self) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(self.width),
            Height: self.height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: self.format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: self.samples,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | self.flags,
            ..Default::default()
        }
    }

    // Create the target in `DEPTH_WRITE`, its `D32_FLOAT` view written at
    // `dsv_cpu`.
    pub(in crate::directx) fn create(
        &self,
        device: &ID3D12Device,
        dsv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> RenderResult<ID3D12Resource> {
        let heap_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let clear_value = optimized_clear();
        let desc = self.desc();
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: the create descriptor and every pointer it borrows are live for the call, and the
        // new COM object lands in a binding that owns it.
        unsafe {
            device.CreateCommittedResource(
                &raw const heap_props,
                D3D12_HEAP_FLAG_NONE,
                &raw const desc,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                Some(&raw const clear_value),
                &raw mut texture,
            )
        }
        .map_err(|e| map_hresult(e.code(), &format!("create {}", self.label)))?;
        let texture = texture
            .ok_or_else(|| RenderError::Other(format!("create {} returned None", self.label)))?;
        let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D32_FLOAT,
            ViewDimension: if self.samples > 1 {
                D3D12_DSV_DIMENSION_TEXTURE2DMS
            } else {
                D3D12_DSV_DIMENSION_TEXTURE2D
            },
            Flags: D3D12_DSV_FLAG_NONE,
            ..Default::default()
        };
        // SAFETY: the view descriptor and the resource it names are live for the call, and the
        // destination handle addresses a slot this context reserved for the view in a heap it owns.
        unsafe { device.CreateDepthStencilView(&texture, Some(&raw const dsv_desc), dsv_cpu) };
        Ok(texture)
    }
}

// The shadow compare samplers' test: lit where the reference depth is no
// farther from the light than the stored caster.
pub(in crate::directx) fn shadow_sample_compare() -> D3D12_COMPARISON_FUNC {
    CompareOp::depth(DEPTH_INCLUSIVE_COMPARE).raw()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reversed depth: a sample is lit where its reference is at or nearer the
    // light than the stored caster.
    #[test]
    fn the_shadow_sampler_passes_at_or_nearer_the_light() {
        assert_eq!(shadow_sample_compare(), D3D12_COMPARISON_FUNC_GREATER_EQUAL);
    }
}
