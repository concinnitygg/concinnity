//! Main HDR scene pass: two GPU-driven `ExecuteIndirect`s per shader bucket, the
//! static + instance + runtime prefix and the skinned tail. Renders linear-light
//! HDR into `hdr_color`; the composite pass tonemaps that down
//! onto the swapchain backbuffer. Ends by transitioning (or MSAA-resolving)
//! `hdr_color` to `PIXEL_SHADER_RESOURCE` so post-process passes can sample
//! it.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::render_types::SKINNED_STREAM;
use concinnity_engine::render::depth::DEPTH_CLEAR;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;

use crate::directx::com;
use crate::directx::context::DxContext;
use crate::directx::descriptor_slot::DescriptorTables;
use crate::directx::graph_exec::{FrameGpuBuffers, MainPassExtent};
use crate::directx::texture::{HDR_FORMAT, transition_barrier};

impl DxContext {
    // Bind the static per-scene side tables (spot shadows, area lights and their
    // LTC tables, cloud shadow) on the current root signature, so a new table
    // reaches every main-pass site at once.
    pub(in crate::directx) fn bind_local_light_tables(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        params: super::LocalLightParams,
    ) {
        let spot_gva = com::gpu_va(&self.spot_shadow.buffer);
        // SAFETY: the command list is recording, and the spot projection buffer is owned by
        // `self.spot_shadow` for the world's lifetime.
        unsafe { cmd.SetGraphicsRootShaderResourceView(params.spot_buffer, spot_gva) };
        // SAFETY: the spot depth array's SRV is a static slot in the bound CBV/SRV/UAV heap.
        unsafe { cmd.set_graphics_srv_table(params.spot_table, self.spot_shadow.srv_gpu) };
        let area_gva = com::gpu_va(&self.scene.area_light.buffer);
        // SAFETY: the area-light table is owned by `self.scene` for the world's lifetime.
        unsafe { cmd.SetGraphicsRootShaderResourceView(params.area_buffer, area_gva) };
        let ltc = self.scene.area_light.ltc_table_gpu;
        // SAFETY: the LTC lookups' SRVs are static slots in the bound CBV/SRV/UAV heap.
        unsafe { cmd.set_graphics_srv_table(params.ltc_table, ltc) };
        // SAFETY: the clouds' shadow map SRV (or its stand-in) is a static slot in the bound heap.
        unsafe { cmd.set_graphics_srv_table(params.cloud_shadow_table, self.cloud_shadow_srv()) };
        // SAFETY: the far shadow map's SRV (null without one) is a static slot in the bound heap.
        unsafe { cmd.set_graphics_srv_table(params.far_shadow_table, self.shadow.far_srv_gpu) };
    }

    // Size the viewport and scissor to the full `width` x `height` target.
    fn set_full_viewport(cmd: &ID3D12GraphicsCommandList, width: u32, height: u32) {
        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: width as f32,
            Height: height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let scissor = RECT {
            left: 0,
            top: 0,
            right: i32::saturating_from(width),
            bottom: i32::saturating_from(height),
        };
        // SAFETY: the caller's command list is recording, and the viewport slice outlives the call.
        unsafe { cmd.RSSetViewports(&[vp]) };
        // SAFETY: the scissor slice is a local that outlives the call.
        unsafe { cmd.RSSetScissorRects(&[scissor]) };
    }

    // Pipeline-independent main-pass state: topology, the static geometry
    // buffers and the shader-visible descriptor heaps.
    fn bind_main_geometry(&self, cmd: &ID3D12GraphicsCommandList) {
        // SAFETY: setting the topology only needs the caller's recording command list.
        unsafe {
            cmd.IASetPrimitiveTopology(
                windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            );
        }
        let geometry = &self.scene.geometry;
        // SAFETY: the static vertex buffer is owned by `self.scene` and outlives the frame.
        unsafe { cmd.IASetVertexBuffers(0, Some(&[geometry.vertex_buffer_view])) };
        // SAFETY: the static index buffer is owned by `self.scene`; the view is read in the call.
        unsafe { cmd.IASetIndexBuffer(Some(&raw const geometry.index_buffer_view)) };
        // SAFETY: both heaps are owned by `self.descriptors` and outlive the frame.
        unsafe {
            cmd.SetDescriptorHeaps(&[
                Some(self.descriptors.srv_heap.clone()),
                Some(self.descriptors.sampler_heap.clone()),
            ]);
        }
    }

    // Bind every root argument the bindless main root signature declares, on a
    // list that already has that root signature and the descriptor heaps set.
    fn bind_main_root_args(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        frame_idx: usize,
        gpu: FrameGpuBuffers,
        object_gva: u64,
    ) {
        // SAFETY: `view_gva` addresses this frame's live view constant buffer.
        unsafe { cmd.SetGraphicsRootConstantBufferView(1, gpu.view_gva) };
        // SAFETY: `light_gva` addresses this frame's live light constant buffer.
        unsafe { cmd.SetGraphicsRootConstantBufferView(2, gpu.light_gva) };
        // [12] root SRV: per-scene GpuLight storage buffer (t1).
        // SAFETY: the per-scene light list is static for the world's lifetime.
        unsafe { cmd.SetGraphicsRootShaderResourceView(12, gpu.local_lights_gva) };
        // [13] ClusterParams (b5) + [14] the per-cluster light lists
        // (t2). The main camera shades from its cluster's binned lights.
        let cluster_params = self.cluster_params_gva(frame_idx, true);
        // SAFETY: the cluster params for `frame_idx` live in a buffer the light cull owns.
        unsafe { cmd.SetGraphicsRootConstantBufferView(13, cluster_params) };
        let cluster_list = self.cluster_list_gva();
        // SAFETY: the per-cluster light lists live in a buffer the light cull owns.
        unsafe { cmd.SetGraphicsRootShaderResourceView(14, cluster_list) };
        let decal_records = self.decal.gpu_va(frame_idx);
        // SAFETY: the frame's decal records live in a buffer the decal state owns.
        unsafe {
            cmd.SetGraphicsRootShaderResourceView(
                crate::directx::decal::MAIN_DECAL_RECORDS_PARAM,
                decal_records,
            );
        };
        self.bind_local_light_tables(cmd, super::LocalLightParams::BINDLESS);
        // SAFETY: `shadow_ubo_gva` addresses this frame's live shadow constant buffer.
        unsafe { cmd.SetGraphicsRootConstantBufferView(3, gpu.shadow_ubo_gva) };
        // SAFETY: the shadow map SRV is a slot in the bound CBV/SRV/UAV heap.
        unsafe { cmd.set_graphics_srv_table(4, self.shadow.srv_gpu) };
        // [5] is the bindless texture pool (per-object SRV region base).
        let pool = self.cull.bindless_pool_gpu[self.current_frame];
        // SAFETY: the current frame's bindless pool region lives in the bound heap.
        unsafe { cmd.set_graphics_srv_table(5, pool) };
        // SAFETY: the shadow comparison sampler lives in the bound sampler heap.
        unsafe { cmd.set_graphics_sampler_table(6, self.descriptors.shadow_sampler_gpu) };
        // SAFETY: the linear sampler lives in the bound sampler heap.
        unsafe { cmd.set_graphics_sampler_table(7, self.descriptors.linear_sampler_gpu) };
        // [8] root SRV: this frame's StructuredBuffer<GpuObjectData>.
        // SAFETY: `object_gva` addresses this frame's live object buffer.
        unsafe { cmd.SetGraphicsRootShaderResourceView(8, object_gva) };
        let vertices_gva = com::gpu_va(&self.scene.geometry.vertex_buffer);
        // SAFETY: the shared vertex stream is owned by `self.scene` and outlives the frame.
        unsafe {
            cmd.SetGraphicsRootShaderResourceView(super::MAIN_MESH_VERTICES_PARAM, vertices_gva);
        }
        let material_gva = self.material_params_gva(frame_idx);
        // SAFETY: the material params for `frame_idx` live in a buffer the context owns.
        unsafe {
            cmd.SetGraphicsRootShaderResourceView(
                crate::directx::material_params::MATERIAL_PARAMS_ROOT_PARAM,
                material_gva,
            );
        }
        let canopy_gva = self.canopy.gpu_va(frame_idx);
        // SAFETY: the canopy constants for `frame_idx` live in a buffer `self.canopy` owns.
        unsafe {
            cmd.SetGraphicsRootConstantBufferView(
                crate::directx::canopy::CANOPY_ROOT_PARAM,
                canopy_gva,
            );
        }
        let canopy_tables_gva = self.canopy.tables_gpu_va(frame_idx);
        // SAFETY: the canopy tables for `frame_idx` live in a buffer `self.canopy` owns.
        unsafe {
            cmd.SetGraphicsRootShaderResourceView(
                crate::directx::canopy::CANOPY_TABLES_ROOT_PARAM,
                canopy_tables_gva,
            );
        }
        // [9] descriptor table: the screen-space indirect light (SSGI's
        // visibility and bounce, SSAO's occlusion, or 1x1 white).
        let indirect_light = self.screen_indirect_srv_gpu();
        // SAFETY: the screen-space indirect light, or its white fallback, is a slot in the heap.
        unsafe { cmd.set_graphics_srv_table(9, indirect_light) };
        // [10] reflection-probe cube array + [11] the live count + [19]
        // this frame's boxes. The forward shader box-projects + blends them
        // for the specular reflection; count 0 keeps the sky.
        let probes = self.probe_bindings(frame_idx);
        self.bind_main_probe_set(cmd, probes.set_cbv, probes.records);
    }

    // Encode the GPU-driven main pass: the static + instance + runtime prefix,
    // then the skinned tail, per shader bucket, then resolve the HDR target.
    pub(in crate::directx) fn encode_main_pass(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        frame_idx: usize,
        extent: MainPassExtent,
        gpu: FrameGpuBuffers,
        world_hidden: bool,
        grass: Option<&crate::directx::grass::GrassFrame>,
    ) {
        let MainPassExtent { width, height } = extent;
        let view_gva = gpu.view_gva;
        let depth_dsv = self.targets.depth.dsv;

        // SAFETY: the command list is recording, and the HDR color and depth views are owned by
        // `self.targets` and sit in their writable states for this pass.
        unsafe {
            cmd.OMSetRenderTargets(
                1,
                Some(&raw const self.targets.hdr.color_rtv),
                false,
                Some(&raw const depth_dsv),
            );
        }
        let clear_color = self.pre_exposure.clear_color(self.state.view.clear_color);
        // SAFETY: the HDR color RTV is live and bound above; the clear color is a local.
        unsafe { cmd.ClearRenderTargetView(self.targets.hdr.color_rtv, &clear_color, None) };
        // SAFETY: the depth DSV is live and bound above, and no rects are passed.
        unsafe {
            cmd.ClearDepthStencilView(depth_dsv, D3D12_CLEAR_FLAG_DEPTH, DEPTH_CLEAR, 0, None);
        }
        Self::set_full_viewport(cmd, width, height);

        // Opaque menu backdrop: the render target was just cleared; skip every
        // draw so nothing of the world renders behind the menu (the bindless
        // ExecuteIndirect below would otherwise consume a stale indirect-command
        // buffer, since the per-frame rebuild + cull were skipped this frame).
        if world_hidden {
            return;
        }

        // Pipeline-independent main-pass state survives root-signature
        // changes, so it is set once before either sub-pass binds its pipeline.
        self.bind_main_geometry(cmd);

        // Build-time static objects draw through the bindless pipeline from the
        // GPU-culled indirect lists, one `ExecuteIndirect` per stream by its
        // GPU-written count. The object id is the b0 root constant; everything else
        // comes from the object buffer and the texture pool.
        let use_bindless =
            self.cull.main_bindless_pso.is_some() && self.state.draw.record_count() > 0;
        if use_bindless {
            let bindless_pso = self.wireframe_or(
                self.cull
                    .main_bindless_pso
                    .as_ref()
                    .expect("bindless PSO is live"),
                self.wireframe.bindless.as_ref(),
            );
            let bindless_root = self
                .cull
                .main_bindless_root_sig
                .as_ref()
                .expect("bindless root signature is live alongside its PSO");
            let cull_sig = self
                .cull
                .cull_command_signature
                .as_ref()
                .expect("cull command signature is live alongside the bindless PSO");
            let indirect = &self.cull.indirect_cmd_buffers[frame_idx];
            let object_gva = com::gpu_va(&self.cull.object_buffer_resources[frame_idx]);

            // Main bindless pass: issue the GPU-culled command buffer. The b0
            // object-id root constant is set per command by the command
            // signature, so it is not bound here.
            // SAFETY: the command list is recording, and the bindless PSO is owned by `self.cull`.
            unsafe { cmd.SetPipelineState(bindless_pso) };
            // SAFETY: the bindless root signature is owned by `self.cull` alongside its PSO.
            unsafe { cmd.SetGraphicsRootSignature(bindless_root) };
            self.bind_main_root_args(cmd, frame_idx, gpu, object_gva);
            // `ExecuteIndirect` 1: the static + instance prefix, once per shader bucket
            // under its pipeline; the cull puts every record in exactly one bucket. Counted
            // as one host-side draw.
            self.inc_draw_calls(self.execute_main_stream(cmd, cull_sig, indirect, 0));
            self.inc_draw_calls(self.execute_bucket_regions(cmd, cull_sig, indirect, frame_idx));
            // Restore the default bindless pipeline for the sub-paths below.
            if self.shader_bucket_count() > 1 {
                // SAFETY: the command list is in the recording state, and every resource,
                // descriptor and slice these commands name is live for the call.
                unsafe { cmd.SetPipelineState(bindless_pso) };
            }
        }

        // `ExecuteIndirect` 2: the skinned tail over this frame's deformed buffer,
        // already posed by `encode_skin`.
        if use_bindless
            && self.state.draw.n_skinned > 0
            && let (Some(bindless_pso), Some(bindless_root), Some(cull_sig), Some(deformed_vbv)) = (
                self.cull.main_bindless_pso.as_ref(),
                self.cull.main_bindless_root_sig.as_ref(),
                self.cull.cull_command_signature.as_ref(),
                self.skinned.deformed_vbvs.get(frame_idx),
            )
        {
            let indirect = &self.cull.indirect_cmd_buffers[frame_idx];
            let bindless_pso = self.wireframe_or(bindless_pso, self.wireframe.bindless.as_ref());
            let object_gva = com::gpu_va(&self.cull.object_buffer_resources[frame_idx]);
            // SAFETY: the command list is recording, and the bindless PSO is owned by `self.cull`.
            unsafe { cmd.SetPipelineState(bindless_pso) };
            // SAFETY: the bindless root signature is owned by `self.cull` alongside its PSO.
            unsafe { cmd.SetGraphicsRootSignature(bindless_root) };
            // SAFETY: setting the topology only needs a recording command list.
            unsafe {
                cmd.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
                );
            }
            // SAFETY: the skin pass left this frame's deformed buffer in
            // VERTEX_AND_CONSTANT_BUFFER, and `self.skinned` owns it.
            unsafe { cmd.IASetVertexBuffers(0, Some(&[*deformed_vbv])) };
            // SAFETY: the skinned index buffer is owned by `self.skinned` and outlives the frame.
            unsafe { cmd.IASetIndexBuffer(Some(&raw const self.skinned.index_buffer_view)) };
            // SAFETY: both heaps are owned by `self.descriptors` and outlive the frame.
            unsafe {
                cmd.SetDescriptorHeaps(&[
                    Some(self.descriptors.srv_heap.clone()),
                    Some(self.descriptors.sampler_heap.clone()),
                ]);
            }
            self.bind_main_root_args(cmd, frame_idx, gpu, object_gva);
            // ExecuteIndirect #2: skinned tail
            // `[skinned_record_base(), record_count())`, byte-offset into the
            // same indirect command buffer.
            self.inc_draw_calls(self.execute_main_stream(cmd, cull_sig, indirect, SKINNED_STREAM));
        }

        // The blades shade on the lights, shadows and environment the surfaces
        // just bound under the main root signature.
        if let (Some(frame), true) = (grass, use_bindless) {
            self.encode_grass_main(cmd, frame_idx, frame);
        }

        // The sky lands behind the early pass's geometry. Under two-pass occlusion
        // `MainLate` then draws the disoccluded rest over it, which wins the depth
        // test because the sky writes none.
        if self.draws_sky(self.state.view.mode) {
            self.encode_main_sky(cmd, frame_idx, view_gva);
        }

        // Under two-pass occlusion `MainLate` resolves the combined scene instead.
        if !self.two_pass_occlusion_active() {
            self.finish_hdr_target(cmd);
        }
    }

    // Resolve the MSAA `hdr_color` into the spine `hdr_resolve`; a no-op without
    // MSAA. Both start and end in RENDER_TARGET.
    pub(in crate::directx) fn finish_hdr_target(&self, cmd: &ID3D12GraphicsCommandList) {
        let Some(hdr_resolve) = &self.targets.hdr.resolve else {
            return;
        };
        let color_to_src = transition_barrier(
            &self.targets.hdr.color,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        );
        let resolve_to_dst = transition_barrier(
            self.hdr_scene_target(),
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
        );
        // SAFETY: the command list is recording, and both targets sit in RENDER_TARGET here.
        unsafe { cmd.ResourceBarrier(&[color_to_src, resolve_to_dst]) };
        // SAFETY: the barrier above put the color in RESOLVE_SOURCE and the resolve target in
        // RESOLVE_DEST; both share `HDR_FORMAT`.
        unsafe { cmd.ResolveSubresource(hdr_resolve, 0, &self.targets.hdr.color, 0, HDR_FORMAT) };
        let resolve_to_rt = transition_barrier(
            self.hdr_scene_target(),
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let color_to_rt = transition_barrier(
            &self.targets.hdr.color,
            D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        // SAFETY: the command list is in the recording state, and every resource, descriptor and
        // slice these commands name is live for the call.
        unsafe { cmd.ResourceBarrier(&[resolve_to_rt, color_to_rt]) };
    }

    // Late main pass for two-pass occlusion: load the early color and depth, draw
    // what the late cull kept (static + instance, then skinned), and resolve the
    // HDR target the early pass deferred.
    pub(in crate::directx) fn encode_main_pass_late(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        frame_idx: usize,
        width: u32,
        height: u32,
        gpu: FrameGpuBuffers,
    ) {
        let depth_dsv = self.targets.depth.dsv;

        // Load (do not clear) the early color + depth: MainLate composites the
        // disoccluded geometry on top.
        // SAFETY: the command list is recording, and the early pass left the HDR color and depth these
        // views name in their writable states.
        unsafe {
            cmd.OMSetRenderTargets(
                1,
                Some(&raw const self.targets.hdr.color_rtv),
                false,
                Some(&raw const depth_dsv),
            );
        }
        Self::set_full_viewport(cmd, width, height);
        self.bind_main_geometry(cmd);

        // Re-issue the bindless pass over the late indirect buffer. Same
        // bindings + the same static-prefix / skinned-tail split as the phase-1
        // bindless branch.
        if let (Some(bindless_pso), Some(bindless_root), Some(cull_sig), Some(indirect)) = (
            self.cull.main_bindless_pso.as_ref(),
            self.cull.main_bindless_root_sig.as_ref(),
            self.cull.cull_command_signature.as_ref(),
            self.cull.indirect_cmd_buffers_late.get(frame_idx),
        ) && self.state.draw.record_count() > 0
        {
            let bindless_pso = self.wireframe_or(bindless_pso, self.wireframe.bindless.as_ref());
            let object_gva = com::gpu_va(&self.cull.object_buffer_resources[frame_idx]);
            // SAFETY: the command list is recording, and the bindless PSO is owned by `self.cull`.
            unsafe { cmd.SetPipelineState(bindless_pso) };
            // SAFETY: the bindless root signature is owned by `self.cull` alongside its PSO.
            unsafe { cmd.SetGraphicsRootSignature(bindless_root) };
            self.bind_main_root_args(cmd, frame_idx, gpu, object_gva);
            // ExecuteIndirect #1: static + instance prefix against the static
            // VB/IB (bound above), once per shader bucket.
            self.inc_draw_calls(self.execute_main_stream(cmd, cull_sig, indirect, 0));
            self.inc_draw_calls(self.execute_bucket_regions(cmd, cull_sig, indirect, frame_idx));

            // ExecuteIndirect #2: skinned tail against the deformed VB + skinned
            // IB. The root signature + root descriptors set above persist, so only
            // the pipeline (a bucket may have replaced it) and the vertex/index
            // buffers rebind. Skinned draws always render bucket 0.
            if self.state.draw.n_skinned > 0
                && let Some(deformed_vbv) = self.skinned.deformed_vbvs.get(frame_idx)
            {
                // SAFETY: the command list is recording, and the bindless PSO is owned by
                // `self.cull`.
                unsafe { cmd.SetPipelineState(bindless_pso) };
                // SAFETY: the skin pass left this frame's deformed buffer in
                // VERTEX_AND_CONSTANT_BUFFER, and `self.skinned` owns it.
                unsafe { cmd.IASetVertexBuffers(0, Some(&[*deformed_vbv])) };
                // SAFETY: the skinned index buffer is owned by `self.skinned` and outlives the
                // frame.
                unsafe { cmd.IASetIndexBuffer(Some(&raw const self.skinned.index_buffer_view)) };
                self.inc_draw_calls(self.execute_main_stream(
                    cmd,
                    cull_sig,
                    indirect,
                    SKINNED_STREAM,
                ));
            }
        }

        // Resolve the combined early + late scene (the resolve the early pass
        // deferred). Always runs, even with nothing disoccluded, so the post
        // stack always reads a resolved target.
        self.finish_hdr_target(cmd);
    }
}
