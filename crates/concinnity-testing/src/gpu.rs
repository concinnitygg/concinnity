//! The one lease on this machine's GPU for a test that opens a device.
//!
//! A test that creates a device, on any backend, holds a [`GpuLease`] for as
//! long as the device lives. Within one process the lease serializes those
//! tests, so threads of one `cargo test` binary never stand up devices at
//! once. Across processes it is nextest's `gpu` test group that bounds them,
//! and the lease refuses to be taken by a test nextest runs outside it. A
//! suite runs alone in the `suite` group, so it may hold the lease too.
//!
//! The lease is not reentrant, and it ranks below [`exclusive`](crate::exclusive):
//! a test that needs both takes `exclusive` first.

use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::suite::SUITE_TEST_GROUP;

/// The nextest test group every device-opening test runs in.
pub const GPU_TEST_GROUP: &str = "gpu";

// The variable nextest sets on each test process to the name of its group.
const NEXTEST_GROUP_VAR: &str = "NEXTEST_TEST_GROUP";

static GPU: Mutex<()> = Mutex::new(());

/// Permission to hold a GPU device in this process.
pub struct GpuLease {
    _guard: MutexGuard<'static, ()>,
}

impl GpuLease {
    /// Keep the lease for as long as `value`, the device or what owns it, lives.
    pub fn hold<T>(self, value: T) -> OnGpu<T> {
        OnGpu { value, lease: self }
    }
}

/// A device, or a value that owns one, with the lease it was opened under.
/// The value drops before the lease is given back.
pub struct OnGpu<T> {
    value: T,
    lease: GpuLease,
}

impl<T> OnGpu<T> {
    /// Turn the held value into what owns it next, keeping the same lease.
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> OnGpu<U> {
        OnGpu {
            value: f(self.value),
            lease: self.lease,
        }
    }
}

impl<T> std::ops::Deref for OnGpu<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> std::ops::DerefMut for OnGpu<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

/// Take the GPU lease, for a test about to open a device.
///
/// # Panics
///
/// Under nextest, when the test is in neither the [`GPU_TEST_GROUP`] group nor
/// the suite group, so a device test that escaped the group fails by name
/// instead of competing for the GPU with the rest of the run.
#[expect(
    clippy::disallowed_methods,
    reason = "nextest names each test process's group only in NEXTEST_TEST_GROUP"
)]
#[expect(
    clippy::panic,
    reason = "a device test outside the gpu group fails the test that opened it"
)]
pub fn gpu_lease() -> GpuLease {
    if let Err(message) = check_group(std::env::var(NEXTEST_GROUP_VAR).ok().as_deref()) {
        panic!("{message}");
    }
    lock()
}

// Poison is ignored for the same reason `exclusive` ignores it: the test that
// panicked holding the lease has already failed.
fn lock() -> GpuLease {
    GpuLease {
        _guard: GPU.lock().unwrap_or_else(PoisonError::into_inner),
    }
}

// `group` is the test's nextest group, or `None` outside nextest.
fn check_group(group: Option<&str>) -> Result<(), String> {
    match group {
        None | Some(GPU_TEST_GROUP | SUITE_TEST_GROUP) => Ok(()),
        Some(other) => Err(format!(
            "a test opened a GPU device in nextest test group `{other}`; end its name \
             with `_on_gpu` so .config/nextest.toml runs it in the `{GPU_TEST_GROUP}` group"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outside_nextest_and_inside_the_gpu_or_suite_group_the_lease_is_granted() {
        assert_eq!(check_group(None), Ok(()));
        assert_eq!(check_group(Some(GPU_TEST_GROUP)), Ok(()));
        assert_eq!(check_group(Some(SUITE_TEST_GROUP)), Ok(()));
    }

    #[test]
    fn another_group_is_refused_by_name() {
        let message = check_group(Some("@global")).unwrap_err();
        assert!(message.contains("`@global`"), "{message}");
        assert!(message.contains("`gpu`"), "{message}");
    }

    #[test]
    fn a_held_value_maps_under_the_same_lease() {
        let held = lock().hold(2).map(|n| n * 3);
        assert_eq!(*held, 6);
        assert!(
            matches!(GPU.try_lock(), Err(std::sync::TryLockError::WouldBlock)),
            "the mapped value still holds the lease"
        );
    }

    #[test]
    fn a_poisoned_lease_is_still_taken() {
        let panicked = std::panic::catch_unwind(|| {
            let _lease = lock();
            panic!("poison it");
        });
        assert!(panicked.is_err());
        drop(lock());
    }
}
