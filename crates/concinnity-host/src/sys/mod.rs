//! Readings of the machine and this process: physical and resident memory,
//! core count and CPU time, the room on a disk, and the OS and CPU by name. Each is best-effort
//! and `None` where the platform cannot answer.

pub mod cpu;
pub mod disk;
pub mod machine;
pub mod memory;
