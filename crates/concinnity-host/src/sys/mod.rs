//! Readings of the machine and this process: physical and resident memory,
//! core count and CPU time, and the OS and CPU by name. Each is best-effort
//! and `None` where the platform cannot answer.

pub mod cpu;
pub mod machine;
pub mod memory;
