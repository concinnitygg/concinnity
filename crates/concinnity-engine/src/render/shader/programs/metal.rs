//! Single-source engine shader programs for the Metal backend.
//!
//! Each program compiles a file under `src/render/shader/hlsl/` to its own metallib
//! through dxc's SPIR-V, spirv-cross and the Metal toolchain on first use,
//! cached in the content-addressed shader cache, unless an export shipped it.
//! Each library holds one entry point, so a variant binds only the resources it
//! reads, and its artifact name is the key an export files it under and the
//! renderer looks it up by.
//!
//! The sources' `CN_BACKEND_METAL` branches reproduce the engine's Metal
//! binding layout; the device's ABI tests lock the emitted slot assignment.
//!
//! Every depth-reading program reads the resolved single-sample depth here,
//! where Vulkan and DirectX read the multisampled original, so each compiles
//! once, under `USE_MSAA 0`.

use super::{Table, hiz_chain, shared};

/// Where each member of the bindless main pass's texture argument buffer
/// (`buffer(7)` in `main_bindless.hlsl`) sits, by `[[id(n)]]`. The fixed
/// members come first and the unsized texture pool last, so no fixed id depends
/// on the pool's length. The ids are the source's register numbers; the device
/// tests read each one back from the emitted MSL.
pub mod bindless_textures {
    /// The cascaded shadow map array.
    pub const SHADOW_MAP: usize = 0;
    /// The sky irradiance cube.
    pub const IRRADIANCE_CUBE: usize = 1;
    /// The sky prefilter cube.
    pub const PREFILTER_CUBE: usize = 2;
    /// The screen-space indirect light: the environment's visibility, and the
    /// bounce when screen-space GI is on.
    pub const SCREEN_INDIRECT: usize = 3;
    /// The reflection-probe cube array.
    pub const PROBE_CUBES: usize = 4;
    /// The spot shadow map array.
    pub const SPOT_SHADOW_MAP: usize = 5;
    /// The LTC matrix table.
    pub const LTC_MATRIX: usize = 6;
    /// The LTC magnitude table.
    pub const LTC_MAGNITUDE: usize = 7;
    /// The clouds' shadow map.
    pub const CLOUD_SHADOW: usize = 8;
    /// The far shadow map past the cascades.
    pub const FAR_SHADOW_MAP: usize = 9;
    /// Members ahead of the pool. A pass that reads only the pool binds the
    /// buffer at this many members' offset.
    pub const FIXED: usize = 10;

    /// The id of pool slot `slot`.
    pub const fn pool(slot: usize) -> usize {
        FIXED + slot
    }
}

/// Everything the Metal backend compiles.
pub static TABLE: Table = Table {
    programs: &[shared::ALL, hiz_chain::ALL],
    msaa: &[false],
};

#[cfg(test)]
mod tests {
    use super::*;

    // Every fixed member has its own id below the pool, so the pool's length
    // never moves one, and pool slot 0 is the first id past them.
    #[test]
    fn the_pool_follows_every_fixed_bindless_member() {
        use bindless_textures as b;
        let mut fixed = [
            b::SHADOW_MAP,
            b::IRRADIANCE_CUBE,
            b::PREFILTER_CUBE,
            b::SCREEN_INDIRECT,
            b::PROBE_CUBES,
            b::SPOT_SHADOW_MAP,
            b::LTC_MATRIX,
            b::LTC_MAGNITUDE,
            b::CLOUD_SHADOW,
            b::FAR_SHADOW_MAP,
        ];
        fixed.sort_unstable();
        assert_eq!(
            fixed,
            core::array::from_fn(|i| i),
            "fixed ids are 0..FIXED, gap-free"
        );
        assert_eq!(fixed.len(), b::FIXED);
        assert_eq!(b::pool(0), b::FIXED);
        assert_eq!(b::pool(1023), 1033);
    }
}
