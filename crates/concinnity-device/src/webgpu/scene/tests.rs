use super::cull::COMMAND_BYTES;
use super::*;
use concinnity_engine::gfx::frustum::Frustum;
use concinnity_engine::gfx::mesh_payload::Vertex;
use concinnity_engine::gfx::projection::look_at;
use concinnity_engine::gfx::render_types::{
    DrawObject, FarFieldTint, GpuCullVariants, GpuMaterialParams, LightUniforms, MaterialUniforms,
    StreamLayout, region_commands,
};
use concinnity_engine::render::backend::init::SceneData;
use concinnity_engine::render::decal::DecalSet;
use concinnity_engine::render::depth::camera_projection;
use concinnity_engine::render::environment::volumetric_fog::SceneFog;
use concinnity_engine::render::light::state::LightState;
use concinnity_engine::render::material_params::MaterialParamTable;
use concinnity_engine::render::scene_state::{DrawList, SceneState};
use concinnity_engine::render::shader::world_pipelines::WorldPipelines;
use concinnity_engine::render::temporal::model_history::HistoryMode;
use concinnity_engine::render::uniforms::DaylightBlock;
use concinnity_engine::transform::mat4_mul;

// A triangle's draw at `x` along the view's right, one unit across.
fn object(x: f32, visible: bool) -> DrawObject {
    DrawObject {
        vertex_offset: 0,
        vertex_count: 3,
        index_offset: 0,
        index_count: 3,
        planet_tile: None,
        base_vertex: 0,
        geometry_generation: 0,
        model: concinnity_engine::transform::IDENTITY,
        texture_slot: 0,
        normal_map_slot: 0,
        material: MaterialUniforms {
            far_field: FarFieldTint::NONE,
            ..MaterialUniforms::DEFAULT
        },
        shader_bucket: 0,
        visible,
        resident: true,
        bb_min: [x - 0.5, -0.5, -0.5],
        bb_max: [x + 0.5, 0.5, 0.5],
        local_bounds: None,
        cull_distance: 0.0,
        lod_alternates: Vec::new(),
    }
}

fn vertex() -> Vertex {
    Vertex {
        pos: [0.0; 3],
        normal: [0.0, 0.0, 1.0],
        tangent: [1.0, 0.0, 0.0],
        color: [1.0; 3],
        uv: [0.0; 2],
    }
}

// Four draws: two in view, one beside it, one hidden.
fn draws() -> Vec<DrawObject> {
    vec![
        object(0.0, true),
        object(1.0, true),
        object(500.0, true),
        object(-1.0, false),
    ]
}

// The camera on the +z axis looking at the origin.
fn frustum() -> Frustum {
    let view = look_at([0.0, 0.0, 10.0], [0.0; 3], [0.0, 1.0, 0.0]);
    Frustum::from_camera(mat4_mul(camera_projection(1.0, 1.0, 0.1), view), None)
}

// A culled scene of `draws()`: its buffers, the cull and the device.
struct Culled {
    buffers: SceneBuffers,
    cull: CullPass,
    state: SceneState,
    variants: GpuCullVariants,
    commands: usize,
    gpu: crate::webgpu::TestGpu,
}

impl Culled {
    // `None` on a host without Tint or a GPU.
    fn new() -> Option<Self> {
        if !crate::webgpu::compilers_or_skip() {
            return None;
        }
        let gpu = crate::webgpu::headless_or_skip()?;
        let vertices = [vertex(); 3];
        let indices = [0u32, 1, 2];
        let scene = SceneData {
            vertices: &vertices,
            indices: &indices,
            draw_objects: draws(),
            instanced_clusters: Vec::new(),
            n_skinned: 0,
            n_chunk_max: 0,
            material_params: vec![GpuMaterialParams::default()],
        };
        let pipelines = WorldPipelines::<()>::default();
        let mut variants = scene.cull_variants(&pipelines);
        variants.set_view(0.0, &DaylightBlock::OFF.variant_sky());
        let commands = region_commands(&variants.regions, pipelines.bucket_count());
        let buffers = SceneBuffers::new(&gpu.device, &scene, 1).expect("the buffers");
        assert!(buffers.vertices.size() >= size_of_val(&vertices) as u64);
        let programs = CullPrograms::load(&gpu.device, crate::webgpu::shipped_artifact, None)
            .expect("the cull was shipped");
        let cull = CullPass::new(&gpu.device, &programs, &buffers, commands).expect("the cull");
        let state = SceneState::new(
            DrawList::with_runtime_reserve(draws(), 0, 0),
            [0.0; 4],
            LightState::new(LightUniforms::DEFAULT, &[], 1),
            MaterialParamTable::new(Vec::new(), 1),
            SceneFog::default(),
            DecalSet::new(0, 1),
        );
        Some(Self {
            buffers,
            cull,
            state,
            variants,
            commands,
            gpu,
        })
    }

    // Pack and cull one frame, recording it on `encoder`.
    fn encode(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let frame = RecordFrame {
            state: &self.state,
            routes: WorldPipelines::<()>::default().routes(),
            variants: &self.variants,
            cam_pos: [0.0, 0.0, 10.0],
            history: HistoryMode::Untracked,
            lod_clusters: None,
        };
        self.buffers.upload(&self.gpu.queue, &frame);
        let records = concinnity_core::math::saturating_u32(self.buffers.records());
        self.cull.encode(
            &self.gpu.queue,
            encoder,
            CullFrame {
                frustum: frustum(),
                cam_pos: [0.0, 0.0, 10.0],
                buckets: 1,
                skinned_base: records,
            },
        );
    }

    // Where the default stream's commands sit.
    fn slots(&self) -> concinnity_engine::gfx::render_types::StreamSlots {
        let records = concinnity_core::math::saturating_u32(self.buffers.records());
        StreamLayout {
            regions: &self.variants.regions,
            bucket_count: 1,
            skinned_base: records,
            records,
        }
        .slots(0)
    }

    fn device(&self) -> &wgpu::Device {
        &self.gpu.device
    }

    // `size` bytes of `buffer`, read back after `encoder`'s work.
    fn read(&self, encoder: wgpu::CommandEncoder, buffer: &wgpu::Buffer, size: u64) -> Vec<u8> {
        crate::webgpu::read_back(
            &self.gpu,
            encoder,
            |encoder, readback| encoder.copy_buffer_to_buffer(buffer, 0, readback, 0, size),
            size,
        )
    }
}

// The cull keeps the two draws in view, in record order, each carrying its
// record as the first instance; every other slot draws nothing, however
// stale it was.
#[test]
fn the_cull_lists_what_the_view_sees() {
    let Some(mut culled) = Culled::new() else {
        return;
    };
    let scope = culled
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let stale = vec![0xAB_u8; culled.commands * size_of::<[u32; 5]>()];
    let bytes = culled.commands as u64 * COMMAND_BYTES;
    culled
        .gpu
        .queue
        .write_buffer(culled.cull.lists(), 0, &stale);
    let mut encoder = culled
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    culled.encode(&mut encoder);
    let bytes = culled.read(encoder, culled.cull.lists(), bytes);
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "{error:?}");
    let commands: &[[u32; 5]] = bytemuck::cast_slice(&bytes);
    assert_eq!(commands[0], [3, 1, 0, 0, 0]);
    assert_eq!(commands[1], [3, 1, 0, 0, 1]);
    assert!(commands[2..].iter().all(|c| *c == [0; 5]), "{commands:?}");
}

// A target `WIDTH` columns wide, one row tall.
const WIDTH: u32 = 64;
const ROW: u32 = 256;

// Each draw lights the column its first instance names.
const COLUMNS: &str = "
@vertex
fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> @builtin(position) vec4<f32> {
    let left = -1.0 + 2.0 * f32(i) / 64.0;
    let x = select(left, left + 1.8 * 2.0 / 64.0, v == 1u);
    let y = select(-1.0, 1.0, v == 2u);
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}
";

// Draw the culled lists into a fresh target, straight into the pass or
// through a replayed bundle, and return the target's row.
fn draw(culled: &mut Culled, bundled: bool) -> Vec<u8> {
    let device = culled.device();
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("columns"),
        source: wgpu::ShaderSource::Wgsl(COLUMNS.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("columns"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(format.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("columns"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    culled.encode(&mut encoder);
    let slots = culled.slots();
    let device = culled.device();
    let lists = culled.cull.lists();
    let indices = &culled.buffers.indices;
    let bundle = bundled.then(|| {
        let mut bundle =
            device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                label: Some("columns"),
                color_formats: &[Some(format)],
                depth_stencil: None,
                sample_count: 1,
                multiview: None,
            });
        bundle.set_pipeline(&pipeline);
        bundle.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
        draw_slots(&mut bundle, lists, slots);
        bundle.finish(&wgpu::RenderBundleDescriptor::default())
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("columns"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(bundle) = &bundle {
            pass.execute_bundles([bundle]);
        } else {
            pass.set_pipeline(&pipeline);
            pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
            draw_slots(&mut pass, lists, slots);
        }
    }
    crate::webgpu::read_back(
        &culled.gpu,
        encoder,
        |encoder, readback| {
            encoder.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(ROW),
                        rows_per_image: Some(1),
                    },
                },
                target.size(),
            );
        },
        u64::from(ROW),
    )
}

// Drawn straight or from a bundle, every slot of the list draws what the cull
// kept, in the column its record names, and nothing else.
#[test]
fn the_lists_draw_the_same_straight_or_bundled() {
    let Some(mut culled) = Culled::new() else {
        return;
    };
    let scope = culled
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let direct = draw(&mut culled, false);
    let bundled = draw(&mut culled, true);
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "{error:?}");
    assert_eq!(direct, bundled);
    let lit: Vec<usize> = direct
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .filter(|(_, texel)| texel[0] == 255)
        .map(|(column, _)| column)
        .collect();
    assert_eq!(lit, [0, 1]);
}

// Two instances, the second five units along x, of a mesh at indices 30..39
// with `lod_alternates`.
fn cluster(
    lod_alternates: Vec<concinnity_engine::gfx::render_types::LodSlice>,
) -> concinnity_engine::gfx::render_types::InstancedCluster {
    let mut instances = vec![concinnity_engine::transform::IDENTITY; 2];
    instances[1][3][0] = 5.0;
    concinnity_engine::gfx::render_types::InstancedCluster {
        vertex_offset: 0,
        vertex_count: 3,
        index_offset: 30,
        index_count: 9,
        texture_slot: 0,
        normal_map_slot: 0,
        material: MaterialUniforms::DEFAULT,
        cluster_bb_min: [-1.0; 3],
        cluster_bb_max: [6.0, 1.0, 1.0],
        local_bb_min: [-1.0; 3],
        local_bb_max: [1.0; 3],
        cull_distance: 0.0,
        instances,
        lod_alternates,
    }
}

// The instance tail sits past the static draws, each instance's record and
// draw args written once from its cluster.
#[test]
fn the_instance_tail_follows_the_static_draws() {
    let Some(gpu) = crate::webgpu::headless_or_skip() else {
        return;
    };
    let vertices = [vertex(); 3];
    let indices = [0u32, 1, 2];
    let cluster = cluster(Vec::new());
    let scene = SceneData {
        vertices: &vertices,
        indices: &indices,
        draw_objects: draws(),
        instanced_clusters: vec![cluster],
        n_skinned: 0,
        n_chunk_max: 0,
        material_params: vec![GpuMaterialParams::default()],
    };
    let buffers = SceneBuffers::new(&gpu.device, &scene, 1).expect("the buffers");
    let (records, args) = buffers.packed();
    let tail = draws().len();
    assert_eq!(records.len(), scene.cull_records());
    for arg in &args[tail..tail + 2] {
        assert_eq!((arg.index_offset, arg.index_count), (30, 9));
    }
    assert_eq!(
        args[tail - 1].index_count,
        0,
        "a static draw is packed per frame"
    );
    assert_ne!(records[tail].model, records[tail + 1].model);
}

// Each frame writes the static draws and the runtime and skinned tail; the
// instance tail keeps what init wrote until clusters pick LOD slices.
#[test]
fn an_upload_writes_what_changes_and_keeps_the_instance_tail() {
    use concinnity_engine::gfx::render_types::{GpuDrawArgs, LodSlice};
    let Some(gpu) = crate::webgpu::headless_or_skip() else {
        return;
    };
    let vertices = [vertex(); 3];
    let indices = [0u32, 1, 2];
    let far = LodSlice {
        index_offset: 60,
        index_count: 3,
        switch_distance: 1.0,
    };
    let scene = SceneData {
        vertices: &vertices,
        indices: &indices,
        draw_objects: draws(),
        instanced_clusters: vec![cluster(vec![far])],
        n_skinned: 0,
        n_chunk_max: 0,
        material_params: vec![GpuMaterialParams::default()],
    };
    let mut buffers = SceneBuffers::new(&gpu.device, &scene, 1).expect("the buffers");
    let mut state = SceneState::new(
        DrawList::with_runtime_reserve(draws(), 2, 0),
        [0.0; 4],
        LightState::new(LightUniforms::DEFAULT, &[], 1),
        MaterialParamTable::new(Vec::new(), 1),
        SceneFog::default(),
        DecalSet::new(0, 1),
    );
    let mut clone = object(2.0, true);
    clone.index_count = 6;
    state.draw.objects.push(clone);
    let pipelines = WorldPipelines::<()>::default();
    let variants = scene.cull_variants(&pipelines);
    let args_after = |buffers: &mut SceneBuffers, lod_clusters| {
        let frame = RecordFrame {
            state: &state,
            routes: pipelines.routes(),
            variants: &variants,
            cam_pos: [0.0, 0.0, 10.0],
            history: HistoryMode::Untracked,
            lod_clusters,
        };
        buffers.upload(&gpu.queue, &frame);
        let size = buffers.draw_args.size();
        let encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let bytes = crate::webgpu::read_back(
            &gpu,
            encoder,
            |encoder, readback| {
                encoder.copy_buffer_to_buffer(&buffers.draw_args, 0, readback, 0, size);
            },
            size,
        );
        bytemuck::cast_slice::<u8, [u32; 4]>(&bytes).to_vec()
    };
    let tail = draws().len();
    let runtime = state.draw.runtime_record_base();
    // A mark in the instance tail on the GPU, which a frame without LOD
    // clusters leaves alone.
    let mark = [[7u32; 4]; 2];
    let at = (tail * size_of::<GpuDrawArgs>()) as u64;
    gpu.queue
        .write_buffer(&buffers.draw_args, at, bytemuck::cast_slice(&mark));
    let kept = args_after(&mut buffers, None);
    let packed: &[[u32; 4]] = bytemuck::cast_slice(buffers.packed().1);
    assert_eq!(kept[..tail], packed[..tail], "the static draws");
    assert_eq!(kept[tail..tail + 2], mark, "the instance tail left alone");
    assert_eq!(kept[runtime][0], 6, "the clone in the reserve");
    let picked = args_after(&mut buffers, Some(&scene.instanced_clusters));
    assert_eq!(picked[tail][..2], [3, 60], "the far LOD slice");
}
