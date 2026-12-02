//! The system's default Metal device for GPU-gated unit tests, held under the
//! process's GPU lease. Each test skips when the machine has no Metal device.

use concinnity_testing::OnGpu;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;

pub(in crate::metal) type TestDevice = OnGpu<Retained<ProtocolObject<dyn MTLDevice>>>;

pub(in crate::metal) fn test_device() -> Option<TestDevice> {
    let lease = concinnity_testing::gpu_lease();
    objc2_metal::MTLCreateSystemDefaultDevice().map(|device| lease.hold(device))
}
