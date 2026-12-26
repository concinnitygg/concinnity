//! The clustered light cull's bindings.

use super::group::ThreadGroup;
use crate::gfx::render_types::CLUSTER_COUNT;

/// The cull's group.
pub const CLUSTER_GROUP: ThreadGroup = ThreadGroup::new(64, 1, 1);

// A group's threads wait for each other, so every one of them has a cluster.
const _: () = assert!(CLUSTER_COUNT.is_multiple_of(CLUSTER_GROUP.size[0]));

/// The DirectX registers.
pub mod dx {
    use crate::render::shader::programs::abi::register::{Cbv, Register, Srv, Uav};

    /// The cluster grid's parameters.
    pub const CLUSTER: Register<Cbv> = Register::new("cluster", 0);
    /// The scene's local lights.
    pub const LIGHTS: Register<Srv> = Register::new("lights", 0);
    /// The per-cluster lists the cull writes.
    pub const CLUSTER_LIST: Register<Uav> = Register::new("cluster_list", 0);
    /// The reflection-probe records it bins.
    pub const PROBE_RECORDS: Register<Srv> = Register::new("probe_records", 1);
    /// The decal records it bins.
    pub const DECAL_RECORDS: Register<Srv> = Register::new("decal_records", 2);
}

/// The Metal slots.
pub mod metal {
    use crate::render::shader::programs::abi::slot::{Buffer, Slot};

    /// The cluster grid's parameters.
    pub const CLUSTER: Slot<Buffer> = Slot::new("cluster", 0);
    /// The scene's local lights.
    pub const LIGHTS: Slot<Buffer> = Slot::new("lights", 1);
    /// The per-cluster lists the cull writes.
    pub const CLUSTER_LIST: Slot<Buffer> = Slot::new("cluster_list", 2);
    /// The reflection-probe records it bins.
    pub const PROBE_RECORDS: Slot<Buffer> = Slot::new("probe_records", 3);
    /// The decal records it bins.
    pub const DECAL_RECORDS: Slot<Buffer> = Slot::new("decal_records", 4);
}
