//! A headless Vulkan device for GPU-gated unit tests. Each test skips when no
//! driver is present, and holds the process's GPU lease while its device lives.

use ash::vk;

use crate::vulkan::allocator::DeviceAllocator;
use crate::vulkan::owned::{DebugMessenger, DeviceCaps, DeviceLoader, VkDevice};

// A headless instance and device for GPU-gated tests, or None where no
// Vulkan driver is present. Field order is drop order for the explicit
// teardown in `Drop`.
pub(in crate::vulkan) struct TestGpu {
    pub device: ash::Device,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    _entry: ash::Entry,
    _lease: concinnity_testing::GpuLease,
}

impl Drop for TestGpu {
    fn drop(&mut self) {
        // SAFETY: the device is destroyed exactly once here, and the test that owned it has
        // already waited for it to go idle, so no submission still references it.
        unsafe { self.device.destroy_device(None) };
        // SAFETY: the device created from this instance is gone above, and nothing else derived
        // from it outlives `self`.
        unsafe { self.instance.destroy_instance(None) };
    }
}

// A headless device behind the owning `VkDevice`, for tests of the handles that
// retire through it. The device field drops before the lease.
pub(in crate::vulkan) struct TestDevice {
    pub device: VkDevice,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    _lease: concinnity_testing::GpuLease,
}

// An allocator, a command pool and the device's one queue, for tests that
// upload or submit work on a test device.
pub(in crate::vulkan) struct TestQueue {
    pub alloc: DeviceAllocator,
    pub pool: vk::CommandPool,
    pub queue: vk::Queue,
}

impl TestQueue {
    fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
    ) -> Self {
        let alloc = DeviceAllocator::new(instance, physical_device, device, 2);
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(0)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: the create-info is live for the call and names this device's queue family.
        let pool = unsafe { device.create_command_pool(&info, None) }.expect("pool");
        // SAFETY: family 0, index 0 is the one queue every test device creates.
        let queue = unsafe { device.get_device_queue(0, 0) };
        Self { alloc, pool, queue }
    }

    // Wait for the queue, then free the allocator's blocks and the pool. Every
    // pooled resource must be dropped first.
    pub(in crate::vulkan) fn destroy(self, device: &ash::Device) {
        // SAFETY: the queue belongs to this device; the wait takes no borrowed state.
        unsafe { device.queue_wait_idle(self.queue) }.expect("wait");
        self.alloc.destroy();
        // SAFETY: the queue idled above, so no command buffer from the pool is in flight.
        unsafe { device.destroy_command_pool(self.pool, None) };
    }
}

impl TestGpu {
    pub(in crate::vulkan) fn queue(&self) -> TestQueue {
        TestQueue::new(&self.instance, self.physical_device, &self.device)
    }
}

impl TestDevice {
    pub(in crate::vulkan) fn queue(&self) -> TestQueue {
        TestQueue::new(&self.instance, self.physical_device, &self.device)
    }
}

// What a test device is built from, owned by nothing yet.
struct RawGpu {
    device: ash::Device,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    entry: ash::Entry,
    lease: concinnity_testing::GpuLease,
}

pub(in crate::vulkan) fn test_device(frames_in_flight: usize) -> Option<TestDevice> {
    let Some(raw) = raw_gpu(false) else {
        eprintln!("skipped: no Vulkan driver");
        return None;
    };
    let instance = raw.instance.clone();
    let device = VkDevice::new(
        DeviceLoader {
            entry: raw.entry,
            instance: raw.instance,
            streamline: None,
        },
        raw.device,
        frames_in_flight,
        DebugMessenger {
            utils: None,
            messenger: None,
            filter: None,
        },
        DeviceCaps {
            depth_bias_clamp: false,
            independent_blend: false,
            compute_derivatives: false,
        },
    );
    Some(TestDevice {
        device,
        instance,
        physical_device: raw.physical_device,
        _lease: raw.lease,
    })
}

pub(in crate::vulkan) fn test_gpu() -> Option<TestGpu> {
    let gpu = test_gpu_impl(false);
    if gpu.is_none() {
        eprintln!("skipped: no Vulkan driver");
    }
    gpu
}

// A device with `bufferDeviceAddress` enabled (core 1.2), for the
// device-address pool tests, or None where the driver cannot provide one.
pub(in crate::vulkan) fn test_gpu_with_device_address() -> Option<TestGpu> {
    let gpu = test_gpu_impl(true);
    if gpu.is_none() {
        eprintln!("skipped: no bufferDeviceAddress-capable Vulkan driver");
    }
    gpu
}

fn test_gpu_impl(device_address: bool) -> Option<TestGpu> {
    raw_gpu(device_address).map(|raw| TestGpu {
        device: raw.device,
        instance: raw.instance,
        physical_device: raw.physical_device,
        _entry: raw.entry,
        _lease: raw.lease,
    })
}

fn raw_gpu(device_address: bool) -> Option<RawGpu> {
    let lease = concinnity_testing::gpu_lease();
    let entry = crate::vulkan::loader::load_entry().ok()?;
    let app = vk::ApplicationInfo::default().api_version(if device_address {
        vk::API_VERSION_1_2
    } else {
        vk::API_VERSION_1_0
    });
    // SAFETY: the create-info and every slice it borrows are live for the call, and each handle
    // it names belongs to this device.
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )
    }
    .ok()?;
    let destroy_instance = |instance: ash::Instance| {
        // SAFETY: `instance` was created here and nothing derived from it outlives this call.
        unsafe { instance.destroy_instance(None) };
        None
    };
    // SAFETY: an enumeration query on a live instance handle; it only reads, and ash sizes the
    // output vector from the count the driver reports.
    let physical_device = match unsafe { instance.enumerate_physical_devices() } {
        Ok(devices) if !devices.is_empty() => devices[0],
        _ => return destroy_instance(instance),
    };
    let mut enable = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
    if device_address {
        // SAFETY: a property query on a live handle; it only reads.
        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        if props.api_version < vk::API_VERSION_1_2 {
            return destroy_instance(instance);
        }
        let mut bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        let mut feats = vk::PhysicalDeviceFeatures2::default().push_next(&mut bda);
        // SAFETY: a property query on a live handle; it only reads.
        unsafe { instance.get_physical_device_features2(physical_device, &mut feats) };
        if bda.buffer_device_address == 0 {
            return destroy_instance(instance);
        }
        enable = enable.buffer_device_address(true);
    }
    let queue_infos = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(0)
        .queue_priorities(&[1.0])];
    let mut device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_infos);
    if device_address {
        device_info = device_info.push_next(&mut enable);
    }
    // SAFETY: the create-info and every slice it borrows are live for the call, and each handle
    // it names belongs to this device.
    let Ok(device) = (unsafe { instance.create_device(physical_device, &device_info, None) })
    else {
        return destroy_instance(instance);
    };
    Some(RawGpu {
        device,
        instance,
        physical_device,
        entry,
        lease,
    })
}
