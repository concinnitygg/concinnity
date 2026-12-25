//! Committed default-heap textures: the descriptor each one starts from, and
//! the one call that creates them.

use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

use super::error::map_hresult;

// A single-sample, single-level 2D texture of one layer with no flags, for a
// caller to change what differs.
pub(super) fn texture_2d_desc(width: u32, height: u32, format: DXGI_FORMAT) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    }
}

// The optimized clear of a color target cleared to `color`.
pub(super) fn color_clear(format: DXGI_FORMAT, color: [f32; 4]) -> D3D12_CLEAR_VALUE {
    D3D12_CLEAR_VALUE {
        Format: format,
        Anonymous: D3D12_CLEAR_VALUE_0 { Color: color },
    }
}

// Create the texture `desc` describes in a heap of its own, resting in `state`.
// `clear` is the value its passes clear it to, for a render or depth target.
// `label` names the texture in errors.
pub(super) fn create_committed_texture(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: Option<&D3D12_CLEAR_VALUE>,
    label: &str,
) -> RenderResult<ID3D12Resource> {
    let heap_props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the create descriptor and every pointer it borrows are live for the call, and the new
    // COM object lands in a binding that owns it.
    unsafe {
        device.CreateCommittedResource(
            &raw const heap_props,
            D3D12_HEAP_FLAG_NONE,
            desc,
            state,
            clear.map(std::ptr::from_ref),
            &raw mut texture,
        )
    }
    .map_err(|e| map_hresult(e.code(), &format!("create {label}")))?;
    texture.ok_or_else(|| RenderError::Other(format!("create {label} returned None")))
}
