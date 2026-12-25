//! A D3D12 device for GPU-gated unit tests, held under the process's GPU lease.
//! Each test skips when the machine has no D3D12 device.

use concinnity_testing::OnGpu;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12CreateDevice,
    ID3D12CommandQueue, ID3D12Device,
};

use super::allocator::DeviceAllocator;

pub(in crate::directx) type TestDevice = OnGpu<ID3D12Device>;

pub(in crate::directx) fn test_device() -> Option<TestDevice> {
    let lease = concinnity_testing::gpu_lease();
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: the out-parameter is a live local that receives the new COM object.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &raw mut device) }.ok()?;
    device.map(|device| lease.hold(device))
}

// An allocator on a direct queue of the test device, for 3 frames in flight.
pub(in crate::directx) fn test_allocator() -> Option<OnGpu<DeviceAllocator>> {
    let device = test_device()?;
    let queue_desc = D3D12_COMMAND_QUEUE_DESC {
        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
        ..Default::default()
    };
    // SAFETY: the create descriptor and every pointer it borrows are live for the call, and the
    // new COM object lands in a binding that owns it.
    let queue: ID3D12CommandQueue =
        unsafe { device.CreateCommandQueue(&raw const queue_desc) }.ok()?;
    Some(device.map(|device| DeviceAllocator::new(&device, &queue, 3)))
}
