//! Skinned-mesh resources for `DxContext`: the skinned geometry upload (built
//! lazily by `upload_skinned` the first time a `SkinnedMesh` is uploaded), and
//! the per-frame joint / morph-weight uploads.
//! The per-slot CPU records these uploads read live in the scene's
//! `SkinnedSlots`.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::mesh_payload;
use concinnity_engine::gfx::mesh_payload::{SkinnedVertex, Vertex};
use concinnity_engine::gfx::render_types::{MAX_JOINTS, SkinnedDrawObject, SkinnedIndex};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::backend::{RenderBackend, SkinnedDraws};
use concinnity_engine::render::{rt_accel::geom, slots::geometry_repack};
use concinnity_engine::transform::IDENTITY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::super::allocator::PooledBuffer;
use super::super::com;
use super::super::context::DxContext;
use super::super::error::map_hresult;
use super::super::texture::{
    create_uav_buffer, one_shot_submit, transition_barrier, upload_buffer, upload_buffer_padded,
};

impl DxContext {
    // One deformed buffer per frame in flight, covering `vertex_count` skinned
    // vertices, each with its vertex buffer view. The ring starts unposed, so the
    // G-buffer velocity treats the previous buffer as the current one until a
    // full frame has primed it.
    pub(super) fn build_deformed_ring(&mut self, vertex_count: usize) -> RenderResult<()> {
        let bytes = geom::deformed_vertex_buffer_bytes(vertex_count) as u64;
        let frames = self.hw.frames();
        let mut deformed_buffers: Vec<ID3D12Resource> = Vec::with_capacity(frames);
        let mut deformed_vbvs: Vec<D3D12_VERTEX_BUFFER_VIEW> = Vec::with_capacity(frames);
        for _ in 0..frames {
            let buf = create_uav_buffer(&self.hw.device, bytes)?;
            deformed_vbvs.push(D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: com::gpu_va(&buf),
                SizeInBytes: u32::saturating_from(bytes),
                StrideInBytes: u32::saturating_from(size_of::<Vertex>()),
            });
            deformed_buffers.push(buf);
        }
        // Move COMMON -> VERTEX_AND_CONSTANT_BUFFER so the per-frame skin pass's
        // VERTEX -> UAV -> VERTEX transition cycle is valid from its first frame.
        one_shot_submit(&self.hw.device, &self.hw.command_queue, |cmd| {
            let barriers: Vec<D3D12_RESOURCE_BARRIER> = deformed_buffers
                .iter()
                .map(|b| {
                    transition_barrier(
                        b,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
                    )
                })
                .collect();
            // SAFETY: the one-shot list is recording, and every deformed buffer is a live
            // local the fence-waited submit outlives.
            unsafe { cmd.ResourceBarrier(&barriers) };
        })?;
        self.skinned.deformed_buffers = deformed_buffers;
        self.skinned.deformed_vbvs = deformed_vbvs;
        self.skinned
            .deformed_primed
            .store(false, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}

// Skinned (skeletally animated) mesh rendering. All `None` / empty until
// `upload_skinned` runs; with no `SkinnedMesh` in the world every skinned pass
// is skipped. Every pass draws the skin fold's deformed vertices.
pub(in crate::directx) struct SkinnedState {
    // Shared skinned vertex/index buffers. Kept alive for the GPU; referenced
    // through `vertex_buffer_view` / `index_buffer_view`.
    pub vertex_buffer: Option<PooledBuffer>,
    pub index_buffer: Option<PooledBuffer>,
    pub vertex_buffer_view: D3D12_VERTEX_BUFFER_VIEW,
    pub index_buffer_view: D3D12_INDEX_BUFFER_VIEW,
    // Per-frame, per-object joint-matrix upload buffers, indexed
    // [frame_idx][skinned_idx]. Each holds MAX_JOINTS float4x4 matrices,
    // persistently mapped; rewritten each frame from the scene's joint matrices.
    pub joint_buffers: Vec<Vec<PooledBuffer>>,
    pub joint_ptrs: Vec<Vec<*mut u8>>,
    // GPU-driven skinning: the `rt_skin` pipeline deforming into one buffer per
    // frame in flight, which rests in VERTEX_AND_CONSTANT_BUFFER for the main
    // pass's second `ExecuteIndirect`, and the matching vertex-buffer views. Empty
    // until `upload_skinned`.
    pub skin_pipeline: Option<crate::directx::raytrace::SkinPipeline>,
    pub deformed_buffers: Vec<ID3D12Resource>,
    pub deformed_vbvs: Vec<D3D12_VERTEX_BUFFER_VIEW>,
    // Morph targets, parallel to the scene's skinned slots: each mesh's packed delta
    // buffer (`None` without morphs) and target count, and per-frame mapped weight
    // buffers, empty when no skinned object morphs.
    pub morph_delta_buffers: Vec<Option<PooledBuffer>>,
    pub morph_target_counts: Vec<u32>,
    pub morph_weight_buffers: Vec<Vec<PooledBuffer>>,
    pub morph_weight_ptrs: Vec<Vec<*mut u8>>,
    // `false` until the deformed ring has been posed a full frame; until then the
    // G-buffer velocity reads the current buffer as the previous one. Atomic
    // because the G-buffer pass encodes on a job-pool worker.
    pub deformed_primed: std::sync::atomic::AtomicBool,
}

impl SkinnedState {
    pub(in crate::directx) fn new() -> Self {
        Self {
            vertex_buffer: None,
            index_buffer: None,
            vertex_buffer_view: D3D12_VERTEX_BUFFER_VIEW::default(),
            index_buffer_view: D3D12_INDEX_BUFFER_VIEW::default(),
            joint_buffers: Vec::new(),
            joint_ptrs: Vec::new(),
            skin_pipeline: None,
            deformed_primed: std::sync::atomic::AtomicBool::new(false),
            deformed_buffers: Vec::new(),
            deformed_vbvs: Vec::new(),
            morph_delta_buffers: Vec::new(),
            morph_target_counts: Vec::new(),
            morph_weight_buffers: Vec::new(),
            morph_weight_ptrs: Vec::new(),
        }
    }
}
impl DxContext {
    // Copy this frame's skinning matrices into the per-frame joint buffers.
    // Called from `record_frame` before the skin fold reads them.
    pub(in crate::directx) fn upload_joint_matrices(&self, frame_idx: usize) {
        let Some(frame_ptrs) = self.skinned.joint_ptrs.get(frame_idx) else {
            return;
        };
        for (i, mats) in self.state.skinned.joint_matrices.iter().enumerate() {
            let Some(&dst) = frame_ptrs.get(i) else {
                continue;
            };
            let n = mats.len().min(MAX_JOINTS);
            // SAFETY: the mapping covers an UPLOAD-heap buffer created to hold this payload, and
            // the source is a separate allocation, so the ranges cannot overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    mats.as_ptr().cast::<u8>(),
                    dst,
                    n * size_of::<[[f32; 4]; 4]>(),
                );
            }
        }
    }

    // GPU virtual address of skinned object `i`'s joint buffer for `frame_idx`.
    pub(in crate::directx) fn skinned_joint_gva(&self, frame_idx: usize, i: usize) -> u64 {
        com::gpu_va(&self.skinned.joint_buffers[frame_idx][i])
    }

    // Copy this frame's morph weights into the per-frame weight buffers. Called
    // from `record_frame` alongside `upload_joint_matrices`. A no-op when no
    // object carries morphs (the buffers are empty).
    pub(in crate::directx) fn upload_morph_weights(&self, frame_idx: usize) {
        let Some(frame_ptrs) = self.skinned.morph_weight_ptrs.get(frame_idx) else {
            return;
        };
        for (i, w) in self.state.skinned.morph_weights.iter().enumerate() {
            let (Some(&dst), false) = (frame_ptrs.get(i), w.is_empty()) else {
                continue;
            };
            // SAFETY: the mapping covers an UPLOAD-heap buffer created to hold this payload, and
            // the source is a separate allocation, so the ranges cannot overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    w.as_ptr().cast::<u8>(),
                    dst,
                    w.len() * size_of::<f32>(),
                );
            }
        }
    }

    // GPU virtual address of skinned object `i`'s morph weight buffer for
    // `frame_idx`, or `None` when no weight buffers are allocated.
    pub(in crate::directx) fn morph_weight_gva(&self, frame_idx: usize, i: usize) -> Option<u64> {
        let buf = self.skinned.morph_weight_buffers.get(frame_idx)?.get(i)?;
        Some(com::gpu_va(buf))
    }
}

impl SkinnedDraws for DxContext {
    // Upload skinned-mesh geometry and build the skin fold, once at init when the
    // world declares a `SkinnedMesh`.
    fn upload_skinned(
        &mut self,
        vertices: &[SkinnedVertex],
        indices: &[u32],
        draw_objects: Vec<SkinnedDrawObject>,
    ) -> RenderResult<()> {
        if draw_objects.is_empty() || vertices.is_empty() || indices.is_empty() {
            return Ok(());
        }
        self.wait_idle();

        // Shared skinned vertex/index buffers (DEFAULT heap, GPU-copied once).
        let vtx_bytes = bytemuck::cast_slice(vertices);
        let idx_bytes = bytemuck::cast_slice(indices);
        // GENERIC_READ so the buffers bind as vertex / index buffers and as the RT
        // passes' raw SRVs with no transitions.
        let skinned_vertex_buffer =
            upload_buffer(&self.hw.alloc, vtx_bytes, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        // Never zero-length: the ray-traced hit path binds this buffer as a raw
        // word array and no backend accepts a zero-length binding.
        let skinned_index_buffer = upload_buffer_padded(
            &self.hw.alloc,
            idx_bytes,
            geom::skinned_index_buffer_bytes(indices.len()) as u64,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        self.skinned.vertex_buffer_view = D3D12_VERTEX_BUFFER_VIEW {
            BufferLocation: com::gpu_va(&skinned_vertex_buffer),
            SizeInBytes: u32::saturating_from(vtx_bytes.len()),
            StrideInBytes: u32::saturating_from(size_of::<SkinnedVertex>()),
        };
        self.skinned.index_buffer_view = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: com::gpu_va(&skinned_index_buffer),
            SizeInBytes: u32::saturating_from(idx_bytes.len()),
            Format: DXGI_FORMAT_R32_UINT,
        };

        // Per-(frame, object) joint buffers of `MAX_JOINTS` matrices, persistently
        // mapped and seeded with identity: joints past the live pose stay identity, so
        // a stray index gives bind pose, not garbage, and frame 0 shows bind pose.
        let joint_buf_bytes = (MAX_JOINTS * size_of::<[[f32; 4]; 4]>()) as u64;
        let identity_seed: Vec<[[f32; 4]; 4]> = vec![IDENTITY; MAX_JOINTS];
        let frames = self.hw.frames();
        let mut joint_buffers: Vec<Vec<PooledBuffer>> = Vec::with_capacity(frames);
        let mut joint_ptrs: Vec<Vec<*mut u8>> = Vec::with_capacity(frames);
        for _ in 0..frames {
            let mut frame_bufs: Vec<PooledBuffer> = Vec::with_capacity(draw_objects.len());
            let mut frame_ptrs: Vec<*mut u8> = Vec::with_capacity(draw_objects.len());
            for _ in 0..draw_objects.len() {
                let buf = self
                    .hw
                    .alloc
                    .alloc_buffer(
                        joint_buf_bytes,
                        D3D12_HEAP_TYPE_UPLOAD,
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                    )
                    .map_err(|e| e.context("skinned joint buf"))?;
                let mut ptr = std::ptr::null_mut::<std::ffi::c_void>();
                // SAFETY: `buf` is a live UPLOAD-heap buffer, and `ptr` is a live local that
                // receives the persistent mapping.
                unsafe { buf.Map(0, None, Some(&raw mut ptr)) }
                    .map_err(|e| map_hresult(e.code(), "map skinned joint buf"))?;
                // SAFETY: `ptr` maps the `joint_buf_bytes` buffer from the call above, and the
                // identity seed is a separate allocation, so the ranges cannot overlap.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        identity_seed.as_ptr().cast::<u8>(),
                        ptr.cast::<u8>(),
                        usize::saturating_from(joint_buf_bytes),
                    );
                }
                frame_bufs.push(buf);
                frame_ptrs.push(ptr.cast::<u8>());
            }
            joint_buffers.push(frame_bufs);
            joint_ptrs.push(frame_ptrs);
        }

        // Seed each object's joint matrices to identity (bind pose) so the mesh
        // renders undeformed until the first `update_skinned_pose`.
        self.state.skinned.joint_matrices = draw_objects
            .iter()
            .map(|o| vec![IDENTITY; o.joint_count.max(1)])
            .collect();

        self.skinned.vertex_buffer = Some(skinned_vertex_buffer);
        self.skinned.index_buffer = Some(skinned_index_buffer);
        self.skinned.joint_buffers = joint_buffers;
        self.skinned.joint_ptrs = joint_ptrs;
        self.state.skinned.draw_objects = draw_objects;
        // A whole new skinned set: nothing in the model-history ring was written
        // for these records.
        let n_cull = self.state.draw.record_count();
        self.state.model_history.get_mut().reset(n_cull);

        // Morph targets are attached by a later `upload_skinned_morphs`; until
        // then every object is morphless (a re-upload / hot-reload resets here).
        let n_objects = self.state.skinned.draw_objects.len();
        self.skinned.morph_delta_buffers = (0..n_objects).map(|_| None).collect();
        self.skinned.morph_target_counts = vec![0; n_objects];
        self.state.skinned.morph_weights = vec![Vec::new(); n_objects];
        self.skinned.morph_weight_buffers = Vec::new();
        self.skinned.morph_weight_ptrs = Vec::new();

        // GPU-driven skinning, which every skinned draw rides, so a failure is a
        // startup error.
        let skin = super::super::raytrace::build_rt_skin_pipeline(
            &self.hw.device,
            self.hot_reload.enabled,
        )
        .map_err(|e| e.context("skinned: main-pass skin fold build failed"))?;
        self.skinned.skin_pipeline = Some(skin);
        self.build_deformed_ring(vertices.len())?;
        self.state.draw.n_skinned = self.state.skinned.draw_objects.len();

        Ok(())
    }

    // Attach morph-target buffers to the skinned draws, one GPU buffer per unique
    // set, plus per-frame weight buffers. Called once after `upload_skinned`.
    fn upload_skinned_morphs(
        &mut self,
        morphs: &[Option<std::sync::Arc<mesh_payload::PayloadMorphs>>],
    ) -> RenderResult<()> {
        use std::collections::HashMap;

        let n = self.state.skinned.draw_objects.len();
        let mut delta_buffers: Vec<Option<PooledBuffer>> = Vec::with_capacity(n);
        let mut target_counts: Vec<u32> = Vec::with_capacity(n);
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut by_source: HashMap<usize, (PooledBuffer, u32)> = HashMap::new();

        for m in morphs.iter().take(n) {
            match m {
                None => {
                    delta_buffers.push(None);
                    target_counts.push(0);
                    weights.push(Vec::new());
                }
                Some(data) => {
                    let key = std::sync::Arc::as_ptr(data) as usize;
                    let (buf, count) = if let Some(entry) = by_source.get(&key) {
                        entry.clone()
                    } else {
                        let words = data.packed_words();
                        let bytes: &[u8] = bytemuck::cast_slice(&words);
                        let buf = upload_buffer(
                            &self.hw.alloc,
                            bytes,
                            D3D12_RESOURCE_STATE_GENERIC_READ,
                        )?;
                        let count = u32::saturating_from(data.target_count());
                        by_source.insert(key, (buf.clone(), count));
                        (buf, count)
                    };
                    delta_buffers.push(Some(buf));
                    weights.push(vec![0.0; count as usize]);
                    target_counts.push(count);
                }
            }
        }
        // Pad the tail morphless if `morphs` was shorter than `draw.objects`.
        while delta_buffers.len() < n {
            delta_buffers.push(None);
            target_counts.push(0);
            weights.push(Vec::new());
        }

        // Per-(frame, object) weight upload buffers, one f32 per target (>= 1 so
        // every slot has a valid GVA), persistently mapped and zero-seeded. Only
        // allocated when some object carries morphs.
        let (mut weight_buffers, mut weight_ptrs) = (Vec::new(), Vec::new());
        if target_counts.iter().any(|&c| c > 0) {
            for _ in 0..self.hw.frames() {
                let mut frame_bufs: Vec<PooledBuffer> = Vec::with_capacity(n);
                let mut frame_ptrs: Vec<*mut u8> = Vec::with_capacity(n);
                for count in &target_counts {
                    let bytes = u64::from((*count).max(1)) * size_of::<f32>() as u64;
                    let buf = self
                        .hw
                        .alloc
                        .alloc_buffer(
                            bytes,
                            D3D12_HEAP_TYPE_UPLOAD,
                            D3D12_RESOURCE_STATE_GENERIC_READ,
                        )
                        .map_err(|e| e.context("morph weight buf"))?;
                    let mut ptr = std::ptr::null_mut::<std::ffi::c_void>();
                    // SAFETY: `buf` is a live UPLOAD-heap buffer, and `ptr` is a live local that
                    // receives the persistent mapping.
                    unsafe { buf.Map(0, None, Some(&raw mut ptr)) }
                        .map_err(|e| map_hresult(e.code(), "map morph weight buf"))?;
                    // SAFETY: `ptr` maps the `bytes`-long buffer from the call above.
                    unsafe {
                        std::ptr::write_bytes(ptr.cast::<u8>(), 0, usize::saturating_from(bytes));
                    }
                    frame_bufs.push(buf);
                    frame_ptrs.push(ptr.cast::<u8>());
                }
                weight_buffers.push(frame_bufs);
                weight_ptrs.push(frame_ptrs);
            }
        }

        self.skinned.morph_delta_buffers = delta_buffers;
        self.skinned.morph_target_counts = target_counts;
        self.state.skinned.morph_weights = weights;
        self.skinned.morph_weight_buffers = weight_buffers;
        self.skinned.morph_weight_ptrs = weight_ptrs;
        Ok(())
    }

    // Replace a `SkinnedMesh` slot's vertices and indices in place on hot reload.
    // Indices are rebased onto `vertex_base` and must match the init count;
    // resizes go through `rebuild_skinned_geometry`.
    fn update_skinned_mesh_geometry(
        &mut self,
        skinned_index: SkinnedIndex,
        vertex_base: u32,
        vertices: &[SkinnedVertex],
        indices: &[u16],
    ) -> RenderResult<()> {
        let v_buf = self.skinned.vertex_buffer.clone().ok_or_else(|| {
            RenderError::Other(
                "update_skinned_mesh_geometry: no skinned vertex buffer (was upload_skinned called?)"
                    .into(),
            )
        })?;
        let i_buf = self.skinned.index_buffer.clone().ok_or_else(|| {
            RenderError::Other(
                "update_skinned_mesh_geometry: no skinned index buffer (was upload_skinned called?)"
                    .into(),
            )
        })?;
        let write = geometry_repack::place_skinned_update(
            &self.state.skinned.draw_objects,
            skinned_index,
            vertex_base,
            vertices.len(),
            indices,
            self.skinned.vertex_buffer_view.SizeInBytes as usize,
        )?;

        self.wait_idle();

        self.write_geometry_region(
            &v_buf,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            write.vertex_offset,
            bytemuck::cast_slice(vertices),
        )?;
        self.write_geometry_region(
            &i_buf,
            D3D12_RESOURCE_STATE_INDEX_BUFFER,
            write.index_offset,
            bytemuck::cast_slice(&write.indices),
        )?;
        Ok(())
    }
}
