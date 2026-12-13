//! The machine the server runs on, as the page shows it: its OS, CPU and
//! memory, and the GPU a session would render on.

use std::sync::OnceLock;

use concinnity_core::platform::Platform;
use concinnity_engine::render::backend::{DeviceProbe, GpuVendor};
use concinnity_host::sys::{cpu, machine, memory};
use concinnity_runtime::platform;
use serde_json::{Value, json};

// What stays as it is while the server runs.
struct Machine {
    os: String,
    cpu: Option<String>,
    cores: usize,
    memory: Option<u64>,
}

// The machine, read once.
fn this_machine() -> &'static Machine {
    static MACHINE: OnceLock<Machine> = OnceLock::new();
    MACHINE.get_or_init(|| Machine {
        os: machine::os_name(),
        cpu: machine::cpu_name(),
        cores: cpu::available_cores(),
        memory: memory::total_physical_bytes(),
    })
}

/// What `host/info` answers. The GPU is the one the process's graphics API
/// renders on, or the native API's until a session has chosen one.
pub(super) fn info() -> Value {
    let machine = this_machine();
    let api = platform::chosen().or_else(|| platform::compiled().first().copied());
    let probe = api.and_then(platform::device);
    json!({
        "os": machine.os,
        "arch": std::env::consts::ARCH,
        "cpu": machine.cpu,
        "cores": machine.cores,
        "memory": machine.memory,
        "graphics_api": api.map(Platform::label),
        "graphics_apis": platform::compiled().iter().map(|api| api.label()).collect::<Vec<_>>(),
        "gpu": probe.as_ref().map(gpu),
    })
}

// A probed GPU. Its memory is dedicated VRAM, or the share of the machine's
// memory a unified GPU may use; `null` when the driver reports neither.
fn gpu(probe: &DeviceProbe) -> Value {
    let profile = &probe.profile;
    json!({
        "name": probe.name,
        "vendor": vendor(profile.vendor),
        "memory": (profile.memory_budget_bytes > 0).then_some(profile.memory_budget_bytes),
        "unified": profile.unified_memory,
        "ray_tracing": probe.capabilities.ray_tracing,
    })
}

fn vendor(vendor: GpuVendor) -> &'static str {
    match vendor {
        GpuVendor::Apple => "Apple",
        GpuVendor::Nvidia => "NVIDIA",
        GpuVendor::Amd => "AMD",
        GpuVendor::Intel => "Intel",
        GpuVendor::Other => "Other",
    }
}

#[cfg(test)]
mod tests {
    use concinnity_engine::render::backend::{DeviceCapabilities, GpuProfile, GpuTier};

    use super::*;

    #[test]
    fn a_probed_gpu_is_described() {
        let probe = DeviceProbe {
            name: "Apple M3 Max".to_string(),
            profile: GpuProfile {
                vendor: GpuVendor::Apple,
                tier: GpuTier::HighDiscrete,
                memory_budget_bytes: 48 << 30,
                unified_memory: true,
                discrete: false,
            },
            capabilities: DeviceCapabilities::ALL,
        };
        assert_eq!(
            gpu(&probe),
            json!({
                "name": "Apple M3 Max",
                "vendor": "Apple",
                "memory": 48u64 << 30,
                "unified": true,
                "ray_tracing": true,
            })
        );
    }

    #[test]
    fn a_gpu_that_reports_no_memory_has_none() {
        assert_eq!(gpu(&DeviceProbe::UNKNOWN)["memory"], Value::Null);
    }
}
