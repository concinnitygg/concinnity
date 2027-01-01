//! The prop reflection probe on DirectX: the six cube faces of the scene seen
//! from the prop, rendered every frame on the frame's command list from the
//! frame's own records like a planar mirror, and their convolution into the
//! probe's cube of the probe array. The faces leave the sky out, which the
//! probe's readers add behind what the faces cover. The record and the plan
//! are the shared `probe::prop`, and the faces, their layout and the order of
//! the steps the shared `probe::prop_capture`; this module owns the capture and
//! records each step. Mirrors `metal::prop_probe`.
//!
//! Each face culls into its own region of the frame's indirect buffer, so the
//! six culls share their barriers.

use concinnity_core::math::{narrow_f32, saturating_u32};
use concinnity_engine::render::backend::RenderBackend;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::planar_reflection::PixelRect;
use concinnity_engine::render::probe::bake::CAPTURE_FACES;
use concinnity_engine::render::probe::book::ProbeBook;
use concinnity_engine::render::probe::capture::PrefilterPlan;
use concinnity_engine::render::probe::prop::prop_probe_plan;
use concinnity_engine::render::probe::prop_capture::{
    PropAtlas, PropFaces, PropProbePass, face_ring_index,
};
use concinnity_engine::render::probe::prop_schedule::{PropProbeHost, PropProbeSchedule};
use concinnity_engine::render::probe::radiance::FaceStorage;
use windows::Win32::Graphics::Direct3D12::*;

use super::allocator::PooledBuffer;
use super::com;
use super::compact::DrawLists;
use super::context::{DxContext, align256};
use super::cull::{RegionCull, RegionPacking};
use super::draw::ViewUniforms;
use super::error::map_hresult;
use super::graph_exec::GraphFrameParams;
use super::probe::{
    FaceDraw, FaceProbes, FaceScene, FaceTargets, create_bake_depth, create_dsv_heap,
    create_rtv_heap,
};
use super::probe_prefilter::{CaptureSetup, PROBE_MAX_MIPS, PrefilterGpu, PrefilterSlots};
use super::texture::{
    HDR_FORMAT, create_hdr_color_target, create_rt_resource, create_uav_buffer, transition_barrier,
};

/// Descriptors the prop probe's convolution reserves in the SRV heap.
pub(in crate::directx) const PROP_PROBE_SLOTS: usize =
    PrefilterSlots::span(saturating_u32(PROBE_MAX_MIPS));

// The state the capture rests in between frames: where the last GGX dispatch
// read it.
const CAPTURE_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

// The world's prop probe: where it captures this frame, and the capture it
// renders into. `None` capture until the first frame that rides one.
#[derive(Default)]
pub(in crate::directx) struct PropProbe {
    // Where this frame captures, and whether building the capture failed.
    pub(in crate::directx) schedule: PropProbeSchedule,
    gpu: Option<PropProbeGpu>,
}

// What the capture is built against; a change rebuilds it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct CaptureKey {
    resolution: u32,
    cubes: usize,
    samples: u32,
}

// The capture and the convolution into the probe's cube, the atlas targets,
// and per frame in flight the face views and the six regions they cull into.
struct PropProbeGpu {
    key: CaptureKey,
    plan: PrefilterPlan,
    prefilter: PrefilterGpu,
    // The color and depth every face renders into, a tile each, and under MSAA
    // the image that color resolves into. The copies into the capture read the
    // single-sample one. Between frames the color rests in RENDER_TARGET and
    // the resolve in COPY_SOURCE.
    _rtv_heap: ID3D12DescriptorHeap,
    _dsv_heap: ID3D12DescriptorHeap,
    color: ID3D12Resource,
    resolve: Option<ID3D12Resource>,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    _depth: ID3D12Resource,
    dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
    frames: usize,
    // Per face and frame, at `face_ring_index`: the face's mapped view block.
    _view_cbvs: Vec<PooledBuffer>,
    view_ptrs: Vec<*mut u8>,
    view_gvas: Vec<u64>,
    // Per frame: six regions of `records` commands, their status and group
    // counts.
    records: usize,
    indirect: Vec<ID3D12Resource>,
    status: Vec<ID3D12Resource>,
    group_counts: Vec<ID3D12Resource>,
}

// SAFETY: the raw pointers are the mappings of upload buffers the struct also
// owns, so they stay valid for as long as it does and may move with it.
unsafe impl Send for PropProbeGpu {}
// SAFETY: the only writes through a shared reference are the face views,
// recorded by the one `PropProbe` pass a frame encodes. Each lands in its own
// `face_ring_index` entry, which the GPU last read a frames-in-flight
// fence ago.
unsafe impl Sync for PropProbeGpu {}

impl PropProbeGpu {
    // Where frame `frame`'s regions pack each face's draws.
    fn packing(&self, frame: usize) -> RegionPacking<'_> {
        RegionPacking {
            group_counts: &self.group_counts[frame],
            group_stride: super::compact::group_count_bytes(self.records),
            status: &self.status[frame],
            status_stride: status_stride(self.records),
            lists_stride: super::compact::indirect_buffer_bytes(self.records),
        }
    }

    // Face `face`'s lists in frame `frame`'s indirect buffer.
    fn lists(&self, face: usize, frame: usize) -> DrawLists<'_> {
        DrawLists {
            buffer: &self.indirect[frame],
            base: face as u64 * super::compact::indirect_buffer_bytes(self.records),
            commands: self.records,
        }
    }
}

// Bytes of one face's cull status: a word per record.
fn status_stride(records: usize) -> u64 {
    align256((records * size_of::<u32>()) as u64).max(256)
}

impl PropProbeHost for DxContext {
    // Whether this backend can capture the world's prop probe: the bindless
    // cull it draws through, the convolution kernels, and a cube for it.
    fn prop_probe_supported(&self) -> bool {
        self.cull.main_bindless_pso.is_some()
            && self.cull.cull_kernels.is_some()
            && self.probe.prefilter.is_some()
            && self.probe.gpu.cubes.is_some()
            && self.probe.prop.schedule.available(&self.state.probes)
    }

    fn prop_probe_schedule(&mut self) -> (&mut PropProbeSchedule, &mut ProbeBook) {
        (&mut self.probe.prop.schedule, &mut self.state.probes)
    }

    // Build the capture for faces of `resolution` texels, unless the one held
    // already matches. Replacing one idles the GPU first, since a command list
    // does not keep the resources it recorded alive.
    fn ensure_prop_capture(&mut self, resolution: u32) -> RenderResult<()> {
        let cubes =
            self.probe.gpu.cubes.as_ref().ok_or_else(|| {
                RenderError::Other("probe: no cube array for the prop probe".into())
            })?;
        let key = CaptureKey {
            resolution,
            cubes: windows::core::Interface::as_raw(cubes.resource()) as usize,
            samples: self.targets.hdr.msaa_samples.max(1),
        };
        if self.probe.prop.gpu.as_ref().is_some_and(|g| g.key == key) {
            return Ok(());
        }
        if self.probe.prop.gpu.is_some() {
            self.wait_idle();
        }
        self.probe.prop.gpu = None;
        self.probe.prop.gpu = Some(PropProbeGpu::new(self, key)?);
        Ok(())
    }

    fn drop_prop_capture(&mut self) {
        self.probe.prop.gpu = None;
    }
}

impl DxContext {
    // The `PropProbe` node, whose steps the shared `PropProbePass` orders.
    pub(in crate::directx) fn encode_prop_probe(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        params: &GraphFrameParams<'_>,
    ) -> RenderResult<()> {
        let (Some(frame), Some(gpu)) = (
            self.probe.prop.schedule.frame(),
            self.probe.prop.gpu.as_ref(),
        ) else {
            return Ok(());
        };
        let shading = self.face_shading(
            narrow_f32(params.frame.elapsed),
            FaceStorage::PROBE,
            &self.state.view.daylight,
        );
        DxPropPass {
            ctx: self,
            cmd,
            params,
            gpu,
            frame: params.frame_idx % gpu.frames,
        }
        .encode(&frame.faces(&shading))
    }
}

// One frame's recording of the node: the list it goes on, the frame's records
// and lighting, and the capture it fills.
struct DxPropPass<'a> {
    ctx: &'a DxContext,
    cmd: &'a ID3D12GraphicsCommandList,
    params: &'a GraphFrameParams<'a>,
    gpu: &'a PropProbeGpu,
    frame: usize,
}

impl PropProbePass for DxPropPass<'_> {
    fn cull_faces(&self, faces: &PropFaces) -> RenderResult<()> {
        let gpu = self.gpu;
        let culls: [_; CAPTURE_FACES] = std::array::from_fn(|i| {
            let face = &faces.faces[i];
            // SAFETY: the entry is this frame's own, sized for a `ViewUniforms`, and
            // written before the GPU reads it later on this list.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (&raw const face.view).cast::<u8>(),
                    gpu.view_ptrs[face_ring_index(i, gpu.frames, self.frame)],
                    size_of::<ViewUniforms>(),
                );
            }
            RegionCull {
                region: i,
                frustum: face.frustum,
                eye: faces.eye,
                exclude: faces.exclude,
                capture_tiles: self.ctx.state.placement.capture_tiles,
                ..RegionCull::EMPTY
            }
        });
        self.ctx.encode_planar_culls(
            self.cmd,
            self.params.frame_idx,
            &culls,
            &gpu.indirect[self.frame],
            gpu.records,
            gpu.packing(self.frame),
        );
        Ok(())
    }

    fn draw_faces(&self, faces: &PropFaces) -> RenderResult<()> {
        let (ctx, gpu, params) = (self.ctx, self.gpu, self.params);
        let atlas = PropAtlas::new(gpu.plan.face_size());
        DxContext::open_face_targets(
            self.cmd,
            FaceTargets {
                rtv: gpu.rtv,
                dsv: gpu.dsv,
            },
            PropAtlas::CLEAR,
            PixelRect {
                x: 0,
                y: 0,
                width: atlas.width(),
                height: atlas.height(),
            },
        );
        ctx.bind_face_scene(
            self.cmd,
            FaceScene {
                light_gva: params.light_gva,
                shadow_ubo_gva: params.probe_shadow_ubo_gva,
                shadow_table: ctx.shadow.srv_gpu,
                canopy_gva: ctx.canopy.gpu_va(params.frame_idx),
                canopy_tables_gva: ctx.canopy.tables_gpu_va(params.frame_idx),
                clusters: None,
                probes: Some(FaceProbes {
                    set_cbv: com::gpu_va(&ctx.uniforms.probe_set_cbvs[params.frame_idx]),
                    records: ctx.probe.gpu.records[params.frame_idx].gpu_va(),
                }),
                object_gva: com::gpu_va(&ctx.cull.object_buffer_resources[params.frame_idx]),
                material_params_gva: ctx.material_params_gva(params.frame_idx),
            },
        );
        for (i, face) in faces.faces.iter().enumerate() {
            ctx.draw_face(
                self.cmd,
                FaceDraw {
                    view_gva: gpu.view_gvas[face_ring_index(i, gpu.frames, self.frame)],
                    lists: gpu.lists(i, self.frame),
                    target: face.tile,
                    clip: face.tile,
                },
            );
        }
        Ok(())
    }

    fn copy_faces(&self, faces: &PropFaces) -> RenderResult<()> {
        let (cmd, gpu) = (self.cmd, self.gpu);
        let capture = gpu.prefilter.capture();
        let refill = transition_barrier(capture, CAPTURE_REST, D3D12_RESOURCE_STATE_COPY_DEST);
        let atlas = if let Some(resolve) = &gpu.resolve {
            let into_resolve = [
                transition_barrier(
                    &gpu.color,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
                ),
                transition_barrier(
                    resolve,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RESOLVE_DEST,
                ),
            ];
            // SAFETY: the command list is recording; between frames the color rests in
            // RENDER_TARGET and the resolve in COPY_SOURCE.
            unsafe { cmd.ResourceBarrier(&into_resolve) };
            // SAFETY: both images are `HDR_FORMAT` and one size, in the states the
            // barriers above put them in.
            unsafe { cmd.ResolveSubresource(resolve, 0, &gpu.color, 0, HDR_FORMAT) };
            let into_copy = [
                transition_barrier(
                    &gpu.color,
                    D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                ),
                transition_barrier(
                    resolve,
                    D3D12_RESOURCE_STATE_RESOLVE_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
                refill,
            ];
            // SAFETY: as above; the capture rests in `CAPTURE_REST`.
            unsafe { cmd.ResourceBarrier(&into_copy) };
            resolve
        } else {
            let into_copy = [
                transition_barrier(
                    &gpu.color,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
                refill,
            ];
            // SAFETY: the command list is recording; the color rests in RENDER_TARGET
            // and the capture in `CAPTURE_REST`.
            unsafe { cmd.ResourceBarrier(&into_copy) };
            &gpu.color
        };
        let src = subresource_location(atlas, 0);
        for (layer, face) in (0u32..).zip(&faces.faces) {
            let dst = subresource_location(capture, layer * gpu.plan.mips());
            let tile = D3D12_BOX {
                left: face.tile.x,
                top: face.tile.y,
                front: 0,
                right: face.tile.x + face.tile.width,
                bottom: face.tile.y + face.tile.height,
                back: 1,
            };
            // SAFETY: the atlas is in COPY_SOURCE and the capture in COPY_DEST; the tile lies
            // inside the atlas and is the size of the capture's top mip, which `dst` names
            // for this face.
            unsafe {
                cmd.CopyTextureRegion(
                    &raw const dst,
                    0,
                    0,
                    0,
                    &raw const src,
                    Some(&raw const tile),
                );
            }
        }
        if gpu.resolve.is_none() {
            // SAFETY: the command list is recording; the copies above read the color in
            // COPY_SOURCE.
            unsafe {
                cmd.ResourceBarrier(&[transition_barrier(
                    &gpu.color,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
            }
        }
        Ok(())
    }

    fn convolve(&self) -> RenderResult<()> {
        let (ctx, cmd, gpu) = (self.ctx, self.cmd, self.gpu);
        ctx.encode_probe_pyramid(cmd, &gpu.prefilter, &gpu.plan)?;
        for mip in 1..gpu.plan.mips() {
            ctx.encode_probe_ggx_mip(cmd, &gpu.prefilter, &gpu.plan, mip)?;
        }
        let barriers = ctx.probe.gpu.bound_cubes().cube_barriers(
            gpu.prefilter.cube(),
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            super::probe_set::PROBE_CUBES_STATE,
        );
        // SAFETY: the command list is recording; the pyramid build moved the cube to
        // UNORDERED_ACCESS and left the capture in `CAPTURE_REST`.
        unsafe { cmd.ResourceBarrier(&barriers) };
        Ok(())
    }
}

// One subresource of `resource`, as a copy's source or destination.
fn subresource_location(resource: &ID3D12Resource, index: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: com::borrowed(resource),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    }
}

impl PropProbeGpu {
    fn new(ctx: &DxContext, key: CaptureKey) -> RenderResult<Self> {
        let device = &ctx.hw.device;
        let alloc = &ctx.hw.alloc;
        let missing =
            |what: &str| RenderError::Other(format!("probe: no {what} for the prop probe"));
        let cubes = ctx
            .probe
            .gpu
            .cubes
            .as_ref()
            .ok_or_else(|| missing("cube array"))?;
        let cube = ctx
            .state
            .probes
            .prop_cube()
            .ok_or_else(|| missing("cube"))?;
        let plan = prop_probe_plan(key.resolution);
        let prefilter = PrefilterGpu::new(
            ctx,
            &plan,
            cubes,
            cube,
            CaptureSetup {
                slots: PrefilterSlots::block(
                    ctx.descriptors.layout.prop_probe_base_slot,
                    plan.mips(),
                ),
                initial: CAPTURE_REST,
            },
        )?;

        let rtv_heap = create_rtv_heap(device, 1)?;
        let dsv_heap = create_dsv_heap(device, 1)?;
        // SAFETY: a property query on a live descriptor heap; it only reads.
        let rtv = unsafe { rtv_heap.GetCPUDescriptorHandleForHeapStart() };
        // SAFETY: a property query on a live descriptor heap; it only reads.
        let dsv = unsafe { dsv_heap.GetCPUDescriptorHandleForHeapStart() };
        let atlas = PropAtlas::new(plan.face_size());
        let (width, height) = (atlas.width(), atlas.height());
        let color =
            create_hdr_color_target(device, width, height, key.samples, rtv, PropAtlas::CLEAR)?;
        let resolve = (key.samples > 1)
            .then(|| {
                create_rt_resource(
                    device,
                    (width, height, 1),
                    HDR_FORMAT,
                    PropAtlas::CLEAR,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )
            })
            .transpose()?;
        let depth = create_bake_depth(device, [width, height], key.samples, dsv)?;

        let frames = alloc.frames_in_flight();
        let ring = CAPTURE_FACES * frames;
        let mut view_cbvs = Vec::with_capacity(ring);
        let mut view_ptrs = Vec::with_capacity(ring);
        let mut view_gvas = Vec::with_capacity(ring);
        for _ in 0..ring {
            let cbv = alloc.alloc_buffer(
                align256(size_of::<ViewUniforms>() as u64),
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )?;
            let mut ptr = std::ptr::null_mut::<std::ffi::c_void>();
            // SAFETY: the resource is a live CPU-visible buffer, and the out-parameter is a
            // live local that receives the mapping.
            unsafe { cbv.Map(0, None, Some(&raw mut ptr)) }
                .map_err(|e| map_hresult(e.code(), "prop probe: map view cbv"))?;
            view_gvas.push(com::gpu_va(&cbv));
            view_ptrs.push(ptr.cast::<u8>());
            view_cbvs.push(cbv);
        }

        // Six regions per frame, created in COMMON like the mirror culls'.
        let records = ctx.cull.bucket_stride;
        let faces = CAPTURE_FACES as u64;
        let mut indirect = Vec::with_capacity(frames);
        let mut status = Vec::with_capacity(frames);
        let mut group_counts = Vec::with_capacity(frames);
        for _ in 0..frames {
            indirect.push(create_uav_buffer(
                device,
                faces * super::compact::indirect_buffer_bytes(records),
            )?);
            status.push(create_uav_buffer(device, faces * status_stride(records))?);
            group_counts.push(create_uav_buffer(
                device,
                faces * super::compact::group_count_bytes(records),
            )?);
        }

        Ok(Self {
            key,
            plan,
            prefilter,
            _rtv_heap: rtv_heap,
            _dsv_heap: dsv_heap,
            color,
            resolve,
            rtv,
            _depth: depth,
            dsv,
            frames,
            _view_cbvs: view_cbvs,
            view_ptrs,
            view_gvas,
            records,
            indirect,
            status,
            group_counts,
        })
    }
}
