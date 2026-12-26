//! Clustered binning compute pass. Once per frame, before the Main pass, bins
//! the scene's local lights (the `GpuLight` buffer bound at fragment buffer(8)) into
//! per-cluster light lists, the reflection probes' influence boxes into
//! per-cluster probe masks and the decals' boxes into per-cluster decal masks,
//! over a screen-tiled, exponential-depth froxel grid. The forward, SSR and
//! transparent passes then shade from only a fragment's cluster's lights and
//! blend only its cluster's probes, and the forward pass stamps only its
//! cluster's decals.
#![deny(unsafe_op_in_unsafe_fn)]

use concinnity_engine::gfx::render_types::{CLUSTER_COUNT, CLUSTER_LIST_LEN};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::shader::programs::abi::light_cull::CLUSTER_GROUP;
use concinnity_engine::render::shader::programs::abi::light_cull::metal as light_cull;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::ns_string;
use objc2_metal::{
    MTLCommandBuffer as _, MTLComputePipelineState, MTLDevice as _, MTLResourceOptions,
};

use super::builtin_shaders::compute_pipeline;
use super::context::MtlContext;
use super::dispatch::dispatch_threads;
use super::draw::main::ClusterGrid;
use super::encode::ComputeEncode;
use super::error::allocation_failed;
use super::scoped_encoder::ScopedEncoder;

// Clustered-lighting GPU state: the binning compute pipeline and the per-cluster
// light-list, probe-mask and decal-mask buffer it writes / the forward pass
// reads. Both always exist (the buffer is bound at fragment buffer(12) even for
// the brute-force fallback); the pipeline runs only on frames with a light, a
// probe or a decal to bin.
pub(crate) struct LightCullState {
    pub pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cluster_buffer: Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>,
}

impl MtlContext {
    // Bin each local light, probe and decal into `grid`'s clusters, one thread per
    // cluster, before the pass that reads the lists.
    pub(in crate::metal) fn encode_light_cull(
        &self,
        cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        grid: ClusterGrid<'_>,
        timer: Option<super::pass_timing::PassId>,
    ) -> RenderResult<u32> {
        let desc = objc2_metal::MTLComputePassDescriptor::new();
        if let (Some(t), Some(pass)) = (&self.diagnostics.pass_timing, timer) {
            t.attach_compute(&desc, pass);
        }
        let enc = ScopedEncoder::new(
            cmd_buf
                .computeCommandEncoderWithDescriptor(&desc)
                .ok_or_else(|| {
                    RenderError::Other("failed to get light-cull compute encoder".to_string())
                })?,
            ns_string!("clustered light cull"),
        );
        enc.set_pipeline(&self.light_cull.pipeline);

        enc.set_value(grid.params, light_cull::CLUSTER.index);
        enc.set_buffer(&self.scene.local_light_buffer, 0, light_cull::LIGHTS.index);
        enc.set_buffer(grid.lists, 0, light_cull::CLUSTER_LIST.index);
        // This frame's probe records, built before any pass encodes.
        if let Some(records) = self.probe.records_buf.as_deref() {
            enc.set_buffer(records, 0, light_cull::PROBE_RECORDS.index);
        }
        if let Some(records) = self.decal.records_buf.as_deref() {
            enc.set_buffer(records, 0, light_cull::DECAL_RECORDS.index);
        }

        // One thread per cluster; the kernel builds one cluster's list.
        dispatch_threads(&enc, [CLUSTER_COUNT, 1, 1], CLUSTER_GROUP);
        Ok(0)
    }
}

// Build the clustered binning compute pipeline from the single-source
// `light_cull.hlsl` (params buffer(0), lights buffer(1), list buffer(2), probe
// records buffer(3), decal records buffer(4) -- the same slots the encode above
// binds).
pub(super) fn build_light_cull_pipeline(
    device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
    hot_reload: bool,
) -> RenderResult<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    compute_pipeline(device, &super::builtin_shaders::LIGHT_CULL, hot_reload)
}

// Allocate a per-cluster list buffer: CLUSTER_LIST_LEN u32, every cluster's
// light list, then every cluster's probe masks, then every cluster's decal
// mask (see `cluster_types.hlsl`).
// Private storage: written only by the compute kernel, read only by shaders.
pub(in crate::metal) fn build_cluster_light_buffer(
    device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
) -> RenderResult<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>> {
    let len = CLUSTER_LIST_LEN as usize * size_of::<u32>();
    device
        .newBufferWithLength_options(len, MTLResourceOptions::StorageModePrivate)
        .ok_or_else(|| allocation_failed("cluster light buffer"))
}
