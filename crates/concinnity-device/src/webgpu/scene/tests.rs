use super::buffers::{RecordFrame, SceneBuffers};
use super::cull::{COMMAND_BYTES, CullFrame, CullPass, CullPrograms, CullShape, CullViews};
use super::indirect::draw_slots;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::bake::texture::TextureImage;
use concinnity_engine::components::ShadowUpdate;
use concinnity_engine::gfx::frustum::Frustum;
use concinnity_engine::gfx::mesh_payload::Vertex;
use concinnity_engine::gfx::projection::look_at;
use concinnity_engine::gfx::render_types::{
    DrawObject, FarFieldTint, GpuCullVariants, GpuLight, GpuMaterialParams, LightUniforms,
    MaterialUniforms, StreamLayout, region_commands,
};
use concinnity_engine::gfx::view_modes::ViewMode;
use concinnity_engine::render::backend::init::{SceneData, ShadowCadence, ShadowParams};
use concinnity_engine::render::decal::DecalSet;
use concinnity_engine::render::depth::camera_projection;
use concinnity_engine::render::environment::volumetric_fog::SceneFog;
use concinnity_engine::render::light::capacity::LightCapacity;
use concinnity_engine::render::light::lights::LightData;
use concinnity_engine::render::light::state::LightState;
use concinnity_engine::render::material_params::MaterialParamTable;
use concinnity_engine::render::scene_state::{DrawList, SceneState};
use concinnity_engine::render::shader::world_pipelines::WorldPipelines;
use concinnity_engine::render::temporal::model_history::HistoryMode;
use concinnity_engine::render::uniforms::DaylightBlock;
use concinnity_engine::render::uniforms::cull::CullHiz;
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

// The camera on the +z axis looking at the origin: its view-projection.
fn view_proj() -> [[f32; 4]; 4] {
    let view = look_at([0.0, 0.0, 10.0], [0.0; 3], [0.0, 1.0, 0.0]);
    mat4_mul(camera_projection(1.0, 1.0, 0.1), view)
}

// The camera's frustum.
fn frustum() -> Frustum {
    Frustum::from_camera(view_proj(), None)
}

// A culled scene of `draws()`: its buffers, the cull and the device.
struct Culled {
    buffers: SceneBuffers,
    cull: CullPass,
    state: SceneState,
    variants: GpuCullVariants,
    commands: usize,
    // A one-texel depth pyramid, and how the cull tests against it.
    pyramid: wgpu::Texture,
    hiz: CullHiz,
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
            skinned_reserve: 0,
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
        let shape = CullShape {
            commands,
            buckets: 1,
            skinned_base: concinnity_core::math::saturating_u32(buffers.records()),
        };
        let pyramid = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pyramid"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let views = CullViews {
            pyramid: &pyramid.create_view(&wgpu::TextureViewDescriptor::default()),
            shadow_views: 2,
        };
        let cull = CullPass::new(&gpu.device, &gpu.queue, &programs, &buffers, shape, views)
            .expect("the cull");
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
            pyramid,
            hiz: CullHiz::default(),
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
        self.cull.encode(
            &self.gpu.queue,
            encoder,
            CullFrame {
                frustum: frustum(),
                cam_pos: [0.0, 0.0, 10.0],
                hiz: self.hiz,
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
fn the_cull_lists_what_the_view_sees_on_gpu() {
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

// The camera's lists after a cull against a pyramid holding `depth`
// everywhere, through the camera's own view.
fn culled_behind(depth: f32) -> Option<Vec<[u32; 5]>> {
    let mut culled = Culled::new()?;
    culled.gpu.queue.write_texture(
        culled.pyramid.as_image_copy(),
        bytemuck::bytes_of(&depth),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        culled.pyramid.size(),
    );
    culled.hiz = CullHiz {
        prev_view_proj: view_proj(),
        hiz_size: [1.0, 1.0],
        hiz_mip_count: 1,
        hiz_enabled: 1,
    };
    let mut encoder = culled
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    culled.encode(&mut encoder);
    let bytes = culled.commands as u64 * COMMAND_BYTES;
    let bytes = culled.read(encoder, culled.cull.lists(), bytes);
    Some(bytemuck::cast_slice(&bytes).to_vec())
}

// A pyramid whose depth is nearer than every record leaves them all out; one
// at the far plane keeps what the frustum keeps.
#[test]
fn the_pyramid_leaves_out_what_lies_behind_it_on_gpu() {
    use concinnity_engine::render::depth::{DEPTH_FAR, DEPTH_NEAR};
    let (Some(open), Some(walled)) = (culled_behind(DEPTH_FAR), culled_behind(DEPTH_NEAR)) else {
        return;
    };
    assert_eq!(open[..2], [[3, 1, 0, 0, 0], [3, 1, 0, 0, 1]]);
    assert!(walled.iter().all(|c| *c == [0; 5]), "{walled:?}");
}

// A shadow view culled against a light frustum lists every record in it, in
// order and in one stream, past the camera's view too; a view not culled this
// frame keeps its lists.
#[test]
fn a_shadow_view_lists_what_the_light_sees_on_gpu() {
    use concinnity_engine::gfx::render_types::NUM_SHADOW_CASCADES;
    let Some(mut culled) = Culled::new() else {
        return;
    };
    let scope = culled
        .device()
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let records = draws().len();
    let mark = vec![0xAB_u8; records * size_of::<[u32; 5]>()];
    let kept = culled.cull.shadow_lists(1).expect("a second shadow view");
    culled.gpu.queue.write_buffer(kept, 0, &mark);
    let lookup = |culled: &Culled, view| {
        culled
            .cull
            .shadow_lists(view)
            .expect("a shadow view")
            .clone()
    };
    let light = look_at([0.0, 0.0, 1000.0], [0.0; 3], [0.0, 1.0, 0.0]);
    let wide = Frustum::from_camera(mat4_mul(camera_projection(1.0, 1.0, 0.1), light), None);
    let mut frusta = [None; NUM_SHADOW_CASCADES];
    frusta[0] = Some(wide);
    let mut encoder = culled
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    culled.encode(&mut encoder);
    culled
        .cull
        .encode_shadow_views(&culled.gpu.queue, &mut encoder, &frusta);
    let bytes = (records as u64) * COMMAND_BYTES;
    let first = culled.read(encoder, &lookup(&culled, 0), bytes);
    let encoder = culled
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let second = culled.read(encoder, &lookup(&culled, 1), bytes);
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "{error:?}");
    let commands: &[[u32; 5]] = bytemuck::cast_slice(&first);
    assert_eq!(
        commands[..3],
        [[3, 1, 0, 0, 0], [3, 1, 0, 0, 1], [3, 1, 0, 0, 2]]
    );
    assert_eq!(commands[3], [0; 5], "the hidden draw");
    assert_eq!(second, mark);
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
        texture_binding_view_dimension: None,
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
fn the_lists_draw_the_same_straight_or_bundled_on_gpu() {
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
fn the_instance_tail_follows_the_static_draws_on_gpu() {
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
        skinned_reserve: 0,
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
fn an_upload_writes_what_changes_and_keeps_the_instance_tail_on_gpu() {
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
        skinned_reserve: 0,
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

// A square two units across facing the camera, untextured.
fn square() -> (Vec<Vertex>, Vec<u32>, DrawObject) {
    use concinnity_engine::gfx::render_types::{NO_ALBEDO_SLOT, NO_NORMAL_MAP_SLOT};
    let vertices = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
        .map(|[x, y]| Vertex {
            pos: [x, y, 0.0],
            ..vertex()
        })
        .to_vec();
    let mut draw = object(0.0, true);
    draw.vertex_count = 4;
    draw.index_count = 6;
    draw.texture_slot = NO_ALBEDO_SLOT;
    draw.normal_map_slot = NO_NORMAL_MAP_SLOT;
    draw.bb_min = [-1.0, -1.0, -0.1];
    draw.bb_max = [1.0, 1.0, 0.1];
    (vertices, vec![0, 1, 2, 0, 2, 3], draw)
}

// The side of the target the square is drawn into.
const SIDE: u32 = 16;

// The square at `z`, glowing `emissive`.
fn square_at(z: f32, emissive: [f32; 3]) -> DrawObject {
    let mut draw = square().2;
    draw.model[3][2] = z;
    draw.bb_min[2] += z;
    draw.bb_max[2] += z;
    draw.material.emissive = emissive;
    draw
}

// What a test scene draws: the square's draws, lit by `lights`.
struct Shot {
    draws: Vec<DrawObject>,
    textures: Vec<TextureImage>,
    lights: Vec<GpuLight>,
    spot_shadows: Vec<concinnity_engine::gfx::render_types::SpotShadowData>,
    moved: Option<LightData>,
    // Room in the light tables past the lights above.
    headroom: LightCapacity,
    earlier_frames: u32,
    frames_after_resize: Option<u32>,
    hidden_before_resize: bool,
    shadows: ShadowParams,
    environment: Option<Vec<u8>>,
    mode: ViewMode,
    sun: [f32; 3],
    path: super::renderer::DrawPath,
    world_hidden: bool,
}

impl Shot {
    // `draws`, bundled, unhidden and with no local lights.
    fn of(draws: Vec<DrawObject>) -> Self {
        Self {
            draws,
            textures: Vec::new(),
            lights: Vec::new(),
            spot_shadows: Vec::new(),
            moved: None,
            headroom: LightCapacity::default(),
            earlier_frames: 0,
            frames_after_resize: None,
            hidden_before_resize: false,
            shadows: ShadowParams {
                map_size: 0,
                far_map_size: 0,
                cadence: cadence(),
            },
            environment: None,
            mode: ViewMode::Lit,
            sun: LightUniforms::DEFAULT.directional[0].direction,
            path: super::renderer::DrawPath::Bundle,
            world_hidden: false,
        }
    }
}

// `shot` drawn through the scene renderer into a `SIDE` square target and
// read back row by row, its lights moved to `moved` after a first frame if
// given, or `None` without the compilers or a GPU. The renderer's depth
// starts a texel across, so each render also draws after a resize.
fn render(shot: Shot) -> Option<Vec<u8>> {
    rendered(shot).map(|(texels, _)| texels)
}

// `shot` as `render` draws it, with the camera's indirect commands for the
// frame read back.
fn rendered(shot: Shot) -> Option<(Vec<u8>, Vec<[u32; 5]>)> {
    use super::renderer::{SceneInit, ScenePlan, ScenePrograms, SceneRenderer};
    use concinnity_engine::render::frame::plan::CameraInputs;
    if !crate::webgpu::compilers_or_skip() {
        return None;
    }
    let gpu = crate::webgpu::headless_or_skip()?;
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let (vertices, indices, _) = square();
    let mut scene = SceneData {
        vertices: &vertices,
        indices: &indices,
        draw_objects: shot.draws,
        instanced_clusters: Vec::new(),
        n_skinned: 0,
        skinned_reserve: 0,
        n_chunk_max: 0,
        material_params: vec![GpuMaterialParams::default()],
    };
    let format = crate::webgpu::frame::SCENE_FORMAT;
    let programs = ScenePrograms::load(&gpu.device, crate::webgpu::shipped_artifact, None)
        .expect("the scene programs were shipped");
    let mut renderer = SceneRenderer::new(
        &gpu.device,
        &gpu.queue,
        SceneInit {
            scene: &mut scene,
            textures: &shot.textures,
            light_uniforms: {
                let mut uniforms = LightUniforms {
                    num_local_lights: i32::saturating_from(shot.lights.len()),
                    ..LightUniforms::DEFAULT
                };
                uniforms.directional[0].direction = shot.sun;
                uniforms
            },
            local_lights: &shot.lights,
            spot_shadows: &shot.spot_shadows,
            area_lights: &[],
            light_capacity: LightCapacity {
                local: shot.lights.len(),
                area: 0,
                spot_slices: shot.spot_shadows.len(),
            }
            .grown_by(shot.headroom),
            background: [0.0, 0.0, 0.0, 1.0],
            environment: shot.environment.as_deref(),
            sky: shot.environment.is_some(),
            shadows: shot.shadows,
            undrawn: Vec::new(),
        },
        &programs,
        (format, shot.path),
    )
    .expect("the scene");
    renderer.resize(&gpu.device, &gpu.queue, (SIDE, SIDE));
    let frame_with = |world_hidden| ScenePlan {
        camera: CameraInputs {
            view: look_at([0.0, 0.0, 5.0], [0.0; 3], [0.0, 1.0, 0.0]),
            position: [0.0, 0.0, 5.0],
            fov_y_radians: 1.0,
            near: 0.1,
            view_distance: None,
            ground: None,
        },
        elapsed: 0.0,
        size: [SIDE, SIDE],
        world_hidden,
    };
    let frame = frame_with(shot.world_hidden);
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scene"),
        size: wgpu::Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    // A frame drawn and closed ahead of the one read back, as the frame
    // driver closes each.
    let earlier_frame = |renderer: &mut SceneRenderer, world_hidden: bool| {
        let plan = renderer
            .plan(&frame_with(world_hidden))
            .expect("an earlier plan");
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        renderer.record(&gpu.queue, &mut encoder, &view, &plan);
        gpu.queue.submit([encoder.finish()]);
        renderer.state_mut().planner.finish(plan);
    };
    for _ in 0..shot.earlier_frames {
        earlier_frame(&mut renderer, shot.hidden_before_resize);
    }
    if let Some(frames) = shot.frames_after_resize {
        renderer.resize(&gpu.device, &gpu.queue, (SIDE, SIDE));
        for _ in 0..frames {
            earlier_frame(&mut renderer, shot.world_hidden);
        }
    }
    // A move lands between two frames, as the engine moves lights: a frame
    // drawn with the lights as built, then the rewrite and a fresh spot
    // schedule.
    if let Some(data) = shot.moved {
        earlier_frame(&mut renderer, shot.world_hidden);
        renderer
            .rewrite_lights(&gpu.queue, &data)
            .expect("room for the lights");
        let state = renderer.state_mut();
        state.planner.shadow.reset_spots();
        state.lights.set_local(&data, &LightUniforms::DEFAULT);
    }
    renderer.state_mut().view.mode = shot.mode;
    let plan = renderer.plan(&frame).expect("the plan");
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    renderer.record(&gpu.queue, &mut encoder, &view, &plan);
    let texels = crate::webgpu::read_back(
        &gpu,
        encoder,
        |encoder, readback| {
            encoder.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(ROW),
                        rows_per_image: Some(SIDE),
                    },
                },
                target.size(),
            );
        },
        u64::from(ROW * SIDE),
    );
    let lists = renderer.camera_lists();
    let size = lists.size();
    let encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let commands = crate::webgpu::read_back(
        &gpu,
        encoder,
        |encoder, readback| encoder.copy_buffer_to_buffer(lists, 0, readback, 0, size),
        size,
    );
    let error = pollster::block_on(scope.pop());
    assert!(error.is_none(), "{error:?}");
    let commands = commands
        .as_chunks::<{ size_of::<[u32; 5]>() }>()
        .0
        .iter()
        .map(|command| bytemuck::pod_read_unaligned(command))
        .collect();
    Some((texels, commands))
}

// The Rgba16Float texel at `x`, `y` of a target `render` read back.
fn texel(texels: &[u8], x: u32, y: u32) -> &[u8] {
    let at = (y * ROW + x * 8) as usize;
    &texels[at..at + 8]
}

// The square shades the middle of the view and leaves the corners to the
// background, the same whether its draws are bundled or issued directly.
#[test]
fn the_scene_draws_the_square_bundled_or_direct_on_gpu() {
    use super::renderer::DrawPath;
    let (Some(bundled), Some(direct)) = (
        render(Shot::of(vec![square().2])),
        render(Shot {
            path: DrawPath::Direct,
            ..Shot::of(vec![square().2])
        }),
    ) else {
        return;
    };
    assert_eq!(bundled, direct);
    let background = texel(&bundled, 0, 0);
    assert_eq!(background, texel(&bundled, SIDE - 1, SIDE - 1));
    assert_ne!(
        texel(&bundled, SIDE / 2, SIDE / 2),
        background,
        "the square is drawn"
    );
}

// The records the camera's lists draw this frame: each kept command's first
// instance, in list order.
fn listed(commands: &[[u32; 5]]) -> Vec<u32> {
    commands
        .iter()
        .filter(|command| command[1] > 0)
        .map(|command| command[4])
        .collect()
}

// A wall and the square it hides, drawn after `earlier_frames` closed
// frames, with the world hidden where `hidden_before_resize`, and, where
// given, a resize and that many more.
fn occluded(
    earlier_frames: u32,
    frames_after_resize: Option<u32>,
    hidden_before_resize: bool,
) -> Option<(Vec<u8>, Vec<u32>)> {
    // A wall filling the view, and a small square behind its middle, so every
    // pyramid texel the square's bounds reach holds the wall.
    let mut wall = square_at(1.0, [1.0, 0.0, 0.0]);
    wall.model[0][0] = 8.0;
    wall.model[1][1] = 8.0;
    wall.bb_min = [-8.0, -8.0, 0.9];
    wall.bb_max = [8.0, 8.0, 1.1];
    let mut hidden = square_at(-1.0, [0.0, 1.0, 0.0]);
    hidden.model[0][0] = 0.25;
    hidden.model[1][1] = 0.25;
    hidden.bb_min = [-0.25, -0.25, -1.1];
    hidden.bb_max = [0.25, 0.25, -0.9];
    rendered(Shot {
        earlier_frames,
        frames_after_resize,
        hidden_before_resize,
        ..Shot::of(vec![wall, hidden])
    })
    .map(|(texels, commands)| (texels, listed(&commands)))
}

// Occlusion culling across frames: the first frame lists both squares, later
// frames cull the hidden one, and a resize drops the history and rebuilds it.
#[test]
fn a_later_frame_culls_what_the_pyramid_hides_on_gpu() {
    let (Some(first), Some(later), Some(resized), Some(rebuilt)) = (
        occluded(0, None, false),
        occluded(2, None, false),
        occluded(2, Some(0), false),
        occluded(2, Some(2), true),
    ) else {
        return;
    };
    assert_eq!(first.1, [0, 1], "no pyramid yet");
    assert_eq!(later.1, [0], "the hidden square is culled");
    assert_eq!(later.0, first.0, "the same image");
    assert_eq!(resized.1, [0, 1], "the history dropped on resize");
    assert_eq!(rebuilt.1, [0], "culled against the rebuilt pyramid");
}

// The nearer of two squares covers the farther, whichever draws first.
#[test]
fn the_nearer_square_wins_in_either_order_on_gpu() {
    let near = || square_at(1.0, [1.0, 0.0, 0.0]);
    let far = || square_at(-1.0, [0.0, 1.0, 0.0]);
    let middle = |draws| render(Shot::of(draws)).map(|t| texel(&t, SIDE / 2, SIDE / 2).to_vec());
    let (Some(near_alone), Some(far_alone), Some(near_first), Some(far_first)) = (
        middle(vec![near()]),
        middle(vec![far()]),
        middle(vec![near(), far()]),
        middle(vec![far(), near()]),
    ) else {
        return;
    };
    assert_ne!(near_alone, far_alone);
    assert_eq!(near_first, near_alone);
    assert_eq!(far_first, near_alone);
}

// A hidden world draws nothing over the background.
#[test]
fn a_hidden_world_leaves_the_background_on_gpu() {
    let Some(texels) = render(Shot {
        world_hidden: true,
        ..Shot::of(vec![square().2])
    }) else {
        return;
    };
    let background = texel(&texels, 0, 0);
    assert_eq!(texel(&texels, SIDE / 2, SIDE / 2), background);
}

// An sRGB texture shows its color in linear light: mid-gray 128 as the linear
// 55, which a linear 128 stays clear of.
#[test]
fn an_srgb_texture_is_decoded_as_it_is_sampled_on_gpu() {
    let unlit = |gray: u8, srgb| {
        let texels = [gray, gray, gray, 255].repeat(512 * 512);
        let mut draw = square().2;
        draw.texture_slot = 0;
        render(Shot {
            textures: vec![
                TextureImage::rgba8(512, 512, texels)
                    .with_srgb(srgb)
                    .with_mip_chain(),
            ],
            mode: ViewMode::Unlit,
            ..Shot::of(vec![draw])
        })
        .map(|t| {
            let red = texel(&t, SIDE / 2, SIDE / 2);
            i32::from(u16::from_le_bytes([red[0], red[1]]))
        })
    };
    let (Some(decoded), Some(linear), Some(encoded)) =
        (unlit(128, true), unlit(55, false), unlit(128, false))
    else {
        return;
    };
    // Half-float bits, whose steps here are about 0.0001.
    assert!((decoded - linear).abs() < 8, "{decoded} is not {linear}");
    assert!((encoded - linear).abs() > 1000, "{encoded} is {linear}");
}

// A local light in front of the square brightens its middle, and lights it
// the same when moved there from out of reach.
#[test]
fn a_local_light_lights_the_square_on_gpu() {
    let lamp = GpuLight {
        position: [0.0, 0.0, 1.0],
        range: 4.0,
        color: [1.0, 0.0, 0.0],
        intensity: 50.0,
        ..GpuLight::ZERO
    };
    let away = GpuLight {
        position: [0.0, 0.0, 50.0],
        ..lamp
    };
    let middle = |lights, moved| {
        render(Shot {
            lights,
            moved,
            ..Shot::of(vec![square().2])
        })
        .map(|t| texel(&t, SIDE / 2, SIDE / 2).to_vec())
    };
    let (Some(dark), Some(lit), Some(out_of_reach), Some(moved)) = (
        middle(Vec::new(), None),
        middle(vec![lamp], None),
        middle(vec![away], None),
        middle(
            vec![away],
            Some(LightData {
                lights: vec![lamp],
                spot_shadows: Vec::new(),
                area_lights: Vec::new(),
            }),
        ),
    ) else {
        return;
    };
    assert_ne!(dark, lit);
    assert_eq!(out_of_reach, dark);
    assert_eq!(moved, lit);
}

// Every cascade redrawn each frame, out to 50 units.
fn cadence() -> ShadowCadence {
    ShadowCadence {
        update: ShadowUpdate::EveryFrame,
        distance: 50,
        cascades: 4,
        far_distance: 0,
        far_refresh_frames: 1,
    }
}

// The middle of the square lit by a sun behind the camera, with a caster
// between them at `caster`, drawn bundled or direct; `None` without the
// compilers or a GPU.
fn shadowed_middle(caster: Option<[f32; 3]>, path: super::renderer::DrawPath) -> Option<Vec<u8>> {
    let shot = Shot {
        shadows: ShadowParams {
            map_size: 256,
            ..Shot::of(Vec::new()).shadows
        },
        sun: [0.0, 0.0, 1.0],
        path,
        ..Shot::of(with_caster(caster))
    };
    render(shot).map(|t| texel(&t, SIDE / 2, SIDE / 2).to_vec())
}

// A caster behind the camera, out of its view, shades the square through the
// cascades, bundled or direct alike; one off to the side does not.
#[test]
fn a_caster_out_of_view_shades_the_square_on_gpu() {
    use super::renderer::DrawPath;
    let behind = [0.0, 0.0, 8.0];
    let (Some(lit), Some(aside), Some(shaded), Some(direct)) = (
        shadowed_middle(None, DrawPath::Bundle),
        shadowed_middle(Some([40.0, 0.0, 8.0]), DrawPath::Bundle),
        shadowed_middle(Some(behind), DrawPath::Bundle),
        shadowed_middle(Some(behind), DrawPath::Direct),
    ) else {
        return;
    };
    assert_eq!(aside, lit);
    assert_ne!(shaded, lit);
    assert_eq!(direct, shaded);
}

// The square, with a caster at `caster` if given.
fn with_caster(caster: Option<[f32; 3]>) -> Vec<DrawObject> {
    let mut draws = vec![square().2];
    if let Some([x, y, z]) = caster {
        let mut blocker = square_at(z, [0.0; 3]);
        blocker.model[3][0] = x;
        blocker.model[3][1] = y;
        blocker.bb_min = [x - 1.0, y - 1.0, z - 0.1];
        blocker.bb_max = [x + 1.0, y + 1.0, z + 0.1];
        draws.push(blocker);
    }
    draws
}

// A shadowed spot at `at` behind the camera, aimed down the view at the
// square.
fn spot_at(at: [f32; 3]) -> LightData {
    let spot = concinnity_engine::components::SpotLight {
        position: at,
        direction: [0.0, 0.0, -1.0],
        color: [1.0; 3],
        intensity: 400.0,
        range: 20.0,
        ..concinnity_engine::components::SpotLight::default()
    };
    concinnity_engine::render::light::lights::build_light_data(&[], &[spot], &[])
}

// The middle of the square lit by `spot`, with a caster at `caster`, drawn
// through `path`, the spot moved to `moved` first if given; `None` without
// the compilers or a GPU.
fn spot_middle(
    spot: LightData,
    caster: Option<[f32; 3]>,
    path: super::renderer::DrawPath,
    moved: Option<LightData>,
) -> Option<Vec<u8>> {
    let shot = Shot {
        lights: spot.lights,
        spot_shadows: spot.spot_shadows,
        moved,
        path,
        ..Shot::of(with_caster(caster))
    };
    render(shot).map(|t| texel(&t, SIDE / 2, SIDE / 2).to_vec())
}

// A caster behind the camera shades the square from a shadowed spot, with no
// sun cascades built, bundled or direct alike; one off to the side does not.
#[test]
fn a_caster_out_of_view_shades_the_square_from_a_spot_on_gpu() {
    use super::renderer::DrawPath;
    let behind = Some([0.0, 0.0, 7.0]);
    let spot = || spot_at([0.0, 0.0, 9.0]);
    let (Some(lit), Some(aside), Some(shaded), Some(direct)) = (
        spot_middle(spot(), None, DrawPath::Bundle, None),
        spot_middle(spot(), Some([30.0, 0.0, 7.0]), DrawPath::Bundle, None),
        spot_middle(spot(), behind, DrawPath::Bundle, None),
        spot_middle(spot(), behind, DrawPath::Direct, None),
    ) else {
        return;
    };
    assert_eq!(aside, lit);
    assert_ne!(shaded, lit);
    assert_eq!(direct, shaded);
}

// A spot moved past its caster casts from where it moved: the shadow follows
// the rewritten projection, matching a spot built there.
#[test]
fn a_moved_spot_casts_from_where_it_moved_on_gpu() {
    use super::renderer::DrawPath;
    let behind = Some([0.0, 0.0, 7.0]);
    // Between the caster and the square, the spot is not blocked.
    let past = || spot_at([0.0, 0.0, 6.0]);
    let (Some(built_past), Some(moved_past), Some(shaded)) = (
        spot_middle(past(), behind, DrawPath::Bundle, None),
        spot_middle(
            spot_at([0.0, 0.0, 9.0]),
            behind,
            DrawPath::Bundle,
            Some(past()),
        ),
        spot_middle(spot_at([0.0, 0.0, 9.0]), behind, DrawPath::Bundle, None),
    ) else {
        return;
    };
    assert_eq!(moved_past, built_past);
    assert_ne!(moved_past, shaded);
}

// A shadowed spot added to a scene that started with no local light, in the
// room its tables left, lights and shades as one the scene was built with.
#[test]
fn a_spot_added_in_the_headroom_draws_like_one_built_in_on_gpu() {
    use super::renderer::DrawPath;
    let spot = || spot_at([0.0, 0.0, 9.0]);
    for path in [DrawPath::Bundle, DrawPath::Direct] {
        for caster in [None, Some([0.0, 0.0, 7.0])] {
            let draws = || with_caster(caster);
            let built = spot();
            let (Some(built), Some(added), Some(dark)) = (
                render(Shot {
                    lights: built.lights,
                    spot_shadows: built.spot_shadows,
                    path,
                    ..Shot::of(draws())
                }),
                render(Shot {
                    moved: Some(spot()),
                    headroom: LightCapacity {
                        local: 2,
                        area: 1,
                        spot_slices: 2,
                    },
                    path,
                    ..Shot::of(draws())
                }),
                render(Shot {
                    path,
                    ..Shot::of(draws())
                }),
            ) else {
                return;
            };
            assert!(added == built, "caster {caster:?}");
            // The caster blocks all of the spot's light.
            assert_eq!(added == dark, caster.is_some(), "caster {caster:?}");
        }
    }
}

// An `EnvironmentMap` payload whose every texel is `color`: a one-texel
// irradiance cube and a two-mip prefiltered cube.
fn environment(color: [f32; 4]) -> Vec<u8> {
    let faces = |edge: usize| std::array::from_fn(|_| color.repeat(edge * edge));
    concinnity_engine::bake::environment_map::serialize_payload(
        1,
        2,
        2,
        &faces(1),
        &[faces(2), faces(1)],
    )
}

// The square under `environment`, if any, viewed in `mode`, read back.
fn lit_by(environment: Option<Vec<u8>>, mode: ViewMode) -> Option<Vec<u8>> {
    render(Shot {
        environment,
        mode,
        ..Shot::of(vec![square().2])
    })
}

// A world's environment map is drawn where no surface is, and lights the
// square through its cubes; without one, the background stays the clear
// color and the square takes the dim fallback light.
#[test]
fn the_environment_lights_the_square_and_fills_the_background_on_gpu() {
    let (Some(plain), Some(bright), Some(blue)) = (
        lit_by(None, ViewMode::Lit),
        lit_by(Some(environment([4.0, 4.0, 4.0, 1.0])), ViewMode::Lit),
        lit_by(Some(environment([0.0, 0.0, 4.0, 1.0])), ViewMode::Lit),
    ) else {
        return;
    };
    let corner = |texels: &[u8]| texel(texels, 0, 0).to_vec();
    let middle = |texels: &[u8]| texel(texels, SIDE / 2, SIDE / 2).to_vec();
    assert_ne!(corner(&bright), corner(&plain), "the sky is drawn");
    assert_ne!(corner(&bright), corner(&blue), "from the map");
    assert_ne!(
        middle(&bright),
        middle(&plain),
        "the square takes its light"
    );
    assert_ne!(middle(&bright), middle(&blue), "by the map's light");
    assert_ne!(
        middle(&bright),
        corner(&bright),
        "the square is not the sky"
    );
}

// A wireframe view leaves the background at the clear color.
#[test]
fn a_wireframe_view_draws_no_sky_on_gpu() {
    let bright = || Some(environment([4.0, 4.0, 4.0, 1.0]));
    let (Some(plain), Some(wireframe)) = (
        lit_by(None, ViewMode::Lit),
        lit_by(bright(), ViewMode::Wireframe),
    ) else {
        return;
    };
    assert_eq!(texel(&wireframe, 0, 0), texel(&plain, 0, 0));
}

// A payload that is not an environment map is refused by name.
#[test]
fn a_malformed_environment_is_refused_on_gpu() {
    use super::environment::{Environment, SkyInit};
    use concinnity_engine::render::shader::programs::shared;
    if !crate::webgpu::compilers_or_skip() {
        return;
    }
    let Some(gpu) = crate::webgpu::headless_or_skip() else {
        return;
    };
    let module = |program| {
        crate::webgpu::programs::shipped_module(
            &gpu.device,
            program,
            &crate::webgpu::shipped_artifact,
            None,
        )
        .expect("the sky was shipped")
    };
    let (vertex, fragment) = (module(&shared::SKY_VERT), module(&shared::SKY_FRAG));
    let view = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 1024,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    let sky = SkyInit {
        vertex: &vertex,
        fragment: &fragment,
        view: &view,
        format: crate::webgpu::frame::SCENE_FORMAT,
    };
    let error = Environment::new(&gpu.device, &gpu.queue, Some(&[1, 2, 3]), true, &sky)
        .err()
        .expect("refused");
    assert!(error.to_string().contains("EnvironmentMap"), "{error}");
}

// Each comparison maps to its own, and the scene writes reversed depth.
#[test]
fn each_depth_compare_maps_to_its_function() {
    use concinnity_engine::render::depth::{DEPTH_WRITE_COMPARE, DepthCompare};
    use wgpu::CompareFunction as F;
    assert_eq!(super::scene_compare(DepthCompare::Less), F::Less);
    assert_eq!(super::scene_compare(DepthCompare::LessEqual), F::LessEqual);
    assert_eq!(super::scene_compare(DepthCompare::Greater), F::Greater);
    assert_eq!(
        super::scene_compare(DepthCompare::GreaterEqual),
        F::GreaterEqual
    );
    assert_eq!(super::scene_compare(DEPTH_WRITE_COMPARE), F::Greater);
}
