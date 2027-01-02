// The raymarched SDF volume pass: three families of proxy-cube draw over one
// authored distance field.
//
// A volume rasterizes a face of its world-space bounding box and the fragment
// sphere-traces the field inside it. The world's `SdfVolume` supplies
// the field itself, spliced at SDF_BODY between the helpers that forward-declare
// it and the entry points that call it, so this source is only complete once a
// world is loaded.
//
// RAYMARCH_SURFACE, RAYMARCH_VOLUMETRIC, RAYMARCH_SHADOW and RAYMARCH_PREPASS
// select the family: an opaque surface writing color and depth, a participating
// medium blended over the scene, a depth-only caster marched from the light
// side, and the surface's share of the G-buffer pre-pass.
//
// CN_BACKEND_METAL / CN_BACKEND_DIRECTX select the host's binding layout. These
// slots are private between this file and the encoders: an authored shader defines
// `map`, `shade` or `sampleVolume` and never names a binding, so unlike the main
// pass there is no published contract pinning them.
//
// Every resource takes its Metal index from the number on its `register()`, in
// the class its kind implies. The constant buffers agree on every host. The
// textures do not: Metal binds the scene depth the other two never bind, and it
// leads, so Metal declares its own texture block. The samplers agree again.

{RAYMARCH_TYPES}
{DEPTH_CONVENTION}
{PROBE_TYPES}
{CLUSTER_TYPES}

// The cascade index is a push constant on Vulkan, root constants on the shadow
// family's D3D signature, and a plain buffer on Metal.
[[vk::binding(0, 0)]] ConstantBuffer<RaymarchView> view_cb : register(b0);
[[vk::binding(0, 1)]] ConstantBuffer<SdfVolumeUniforms> vol_cb : register(b1);
[[vk::binding(1, 0)]] ConstantBuffer<LightUniforms> lights_cb : register(b2);
[[vk::binding(2, 0)]] ConstantBuffer<ShadowUniforms> shadow_cb : register(b3);
CN_PUSH_CONSTANT ConstantBuffer<RaymarchShadowCascade> cascade_cb : register(b4);

#ifdef RAYMARCH_PREPASS

// The pre-pass binds the three constant buffers and no texture: it runs before
// the shadow maps and the scene it would sample exist. `shade` still runs for
// its roughness, so whatever it reads through these resolves to a neutral value,
// and the hardware depth test against the pre-pass's own depth is the clip.
float shadow_map_cmp(float3 uv_layer, float ref) { return 1.0; }
float2 shadow_map_size() { return float2(1.0, 1.0); }
float3 irradiance_sample(float3 d) { return (float3)(0.0); }
float3 prefilter_sample_lod(float3 d, float lod) { return (float3)(0.0); }
float3 scene_sample(float2 uv) { return (float3)(0.0); }

#elif defined(CN_BACKEND_METAL)

[[vk::binding(11, 0)]] Texture2D<float> main_depth : register(t0);
[[vk::binding(3, 0)]] Texture2DArray<float> shadow_map : register(t1);
[[vk::binding(4, 0)]] TextureCube<float4> irradiance_cube : register(t2);
[[vk::binding(5, 0)]] TextureCube<float4> prefilter_cube : register(t3);
[[vk::binding(6, 0)]] Texture2D<float4> scene_color : register(t4);
[[vk::binding(7, 0)]] Texture2D<float> far_shadow_map : register(t5);

// Metal is the one host that binds the main pass's depth, so it is the one that
// can clip the march to the rasterized surface instead of paying for a march
// the depth test would discard. The other two return a distance past any
// `max_distance`, which makes the clip a no-op there.
//
// The bound texture is a single-sample copy of the scene depth, not the Main
// pass's attachment: the pass writes the canonical depth target, so the read
// needs a texture the write cannot alias. That is a copy either way -- with
// multisampling the resolve is a second texture only because the resolve step
// produces one -- so the host blits one at the head of the pass and this
// declaration stays single-sample whatever the frame's sample count is.
float rasterized_distance(float2 px, float3 cam, float4 sv_pos)
{
    float depth_ndc = main_depth.Load(int3(int2(px), 0));
    float2 ndc_xy = (sv_pos.xy / view_cb.viewport) * 2.0 - 1.0;
    // Pixel rows count down from the top while NDC's Y points up.
    ndc_xy.y = -ndc_xy.y;
    float3 world;
    if (!depth_reconstruct(view_cb.inv_vp, ndc_xy, depth_ndc, world))
    {
        return 1e30;
    }
    return length(world - cam);
}

#else

// Root parameters 0..3 are CBVs as root descriptors, 4 a five-SRV table, 5 a
// three-sampler table; the shadow family's signature is 0..3 plus b4 as 32-bit
// root constants. Vulkan binds the same five textures in set 0, the scene-wide
// set; set 1 is the per-volume block.
[[vk::binding(3, 0)]] Texture2DArray<float> shadow_map : register(t0);
[[vk::binding(4, 0)]] TextureCube<float4> irradiance_cube : register(t1);
[[vk::binding(5, 0)]] TextureCube<float4> prefilter_cube : register(t2);
[[vk::binding(6, 0)]] Texture2D<float4> scene_color : register(t3);
[[vk::binding(7, 0)]] Texture2D<float> far_shadow_map : register(t4);

// No scene depth is bound here: the hardware depth test against the writable
// depth attachment is what composites this pass against rasterized geometry.
float rasterized_distance(float2 px, float3 cam, float4 sv_pos) { return 1e30; }

#endif

#ifndef RAYMARCH_PREPASS

[[vk::binding(8, 0)]] SamplerComparisonState shadow_samp : register(s0);
[[vk::binding(9, 0)]] SamplerState cube_samp : register(s1);
[[vk::binding(10, 0)]] SamplerState scene_samp : register(s2);

#if defined(CN_BACKEND_METAL) || defined(CN_BACKEND_DIRECTX)

float shadow_map_cmp(float3 uv_layer, float ref)
{
    return shadow_map.SampleCmpLevelZero(shadow_samp, uv_layer, ref);
}
float3 irradiance_sample(float3 d) { return irradiance_cube.Sample(cube_samp, d).rgb; }
float3 prefilter_sample_lod(float3 d, float lod)
{
    return prefilter_cube.SampleLevel(cube_samp, d, lod).rgb * exp2(-view_cb.sky_rot[0].w);
}
float3 scene_sample(float2 uv)
{
    return scene_color.SampleLevel(scene_samp, uv, 0.0).rgb / view_cb.pre_exposure;
}

#else

float shadow_map_cmp(float3 uv_layer, float ref)
{
    return shadow_map.SampleCmp(shadow_samp, uv_layer, ref);
}
float3 irradiance_sample(float3 d)
{
    return irradiance_cube.SampleLevel(cube_samp, d, 0.0).rgb;
}
float3 prefilter_sample_lod(float3 d, float lod)
{
    return prefilter_cube.SampleLevel(cube_samp, d, lod).rgb * exp2(-view_cb.sky_rot[0].w);
}
float3 scene_sample(float2 uv)
{
    return scene_color.SampleLevel(scene_samp, uv, 0.0).rgb / view_cb.pre_exposure;
}

#endif

float2 shadow_map_size()
{
    uint w, h, e;
    shadow_map.GetDimensions(w, h, e);
    return float2(float(w), float(h));
}
float far_shadow_cmp(float2 uv, float ref)
{
    return far_shadow_map.SampleCmpLevelZero(shadow_samp, uv, ref);
}
#define FAR_SHADOW_TAP(uv, ref) far_shadow_cmp((uv), (ref))

#endif // RAYMARCH_PREPASS

#define VIEW view_cb
#define VOL vol_cb
#define LIGHTS lights_cb
#define SHADOW_UNI shadow_cb

// A world direction in the environment cubemaps' own frame, so the ambient fill
// turns with the sky exactly as the main pass's does.
#define RM_SKY_DIR(d) float3(dot(VIEW.sky_rot[0].xyz, (d)), \
                             dot(VIEW.sky_rot[1].xyz, (d)), \
                             dot(VIEW.sky_rot[2].xyz, (d)))

// The reflection probes and the main camera's cluster grid that bins them, read
// by the surface family alone. On Vulkan they are the forward global set's own
// bindings, bound as set 2. The probe cubes take the cubes' sampler.
#ifdef RAYMARCH_SURFACE
[[vk::binding(7, 2)]] ConstantBuffer<ProbeSet> probe_set : register(b5);
[[vk::binding(10, 2)]] ConstantBuffer<ClusterParams> cluster : register(b6);
[[vk::binding(8, 2)]] TextureCubeArray<float4> probe_cubes : register(t6);
[[vk::binding(17, 2)]] StructuredBuffer<ProbeUniforms> probe_records : register(t7);
[[vk::binding(11, 2)]] StructuredBuffer<uint> cluster_list : register(t8);
#define probe_cube_sampler cube_samp
#define PROBE_SET probe_set
#define PROBE_RECORDS probe_records
#define CLUSTER cluster
#define CLUSTER_LIST cluster_list

float3 prefilter_level(float3 dir, float lod) { return prefilter_sample_lod(RM_SKY_DIR(dir), lod); }

{PROBE_COMMON}

{ENV_ALONG}
#endif

{RAYMARCH_COMMON}

// The world's own distance field.
{SDF_BODY}

// The proxy geometry is a unit cube at +/-1 in the engine's 56-byte vertex
// layout; only position is fetched. Scaling by the volume's extent and offsetting
// by its center lands it on the bounding box. A camera clear of the box draws its
// front faces, so a hit only moves depth farther and a volume behind nearer
// geometry is rejected before it marches; a camera in or at the box draws its
// back faces, which cover every pixel the box does. Either way each covered
// pixel takes one fragment, and the slab test below finds the entry and exit
// from the camera whichever face rasterized.
struct RaymarchVertexIn
{
    float3 pos : POSITION;
};

struct RaymarchVertexOut
{
    // A pixel shader that writes a conservative depth without running at sample
    // frequency must declare its position input centroid; DXIL validation
    // rejects the plain one. The position is already non-perspective, so
    // `centroid` alone is what validates. WGSL takes no interpolation on a
    // built-in.
#ifdef CN_BACKEND_WEBGPU
    float4 sv_pos : SV_Position;
#else
    centroid float4 sv_pos : SV_Position;
#endif
    float3 world_pos : WORLDPOS;
};

float3 proxy_world_pos(float3 pos) { return pos * VOL.extent.xyz + VOL.center.xyz; }

#if defined(RAYMARCH_SURFACE) || defined(RAYMARCH_VOLUMETRIC) || defined(RAYMARCH_PREPASS)

RaymarchVertexOut raymarch_proxy(RaymarchVertexIn v)
{
    float3 wp = proxy_world_pos(v.pos);
    RaymarchVertexOut o;
    o.sv_pos = mul(VIEW.vp, float4(wp, 1.0));
    o.world_pos = wp;
    return o;
}

#endif

#ifdef RAYMARCH_SURFACE

[shader("vertex")]
RaymarchVertexOut raymarch_vertex(RaymarchVertexIn v) { return raymarch_proxy(v); }

// Marches the surface family's ray through this pixel, giving the lit color and
// the hit's depth, or discards the pixel.
void raymarch_surface(RaymarchVertexOut input, out float4 color, out float depth)
{
    float3 cam = VIEW.cam_pos.xyz;
    float3 ray_dir = normalize(input.world_pos - cam);

    float3 box_min = VOL.center.xyz - VOL.extent.xyz;
    float3 box_max = VOL.center.xyz + VOL.extent.xyz;
    float2 box_t = rayBox(cam, ray_dir, box_min, box_max);
    if (box_t.y < max(box_t.x, 0.0)) discard;
    float t_enter = max(box_t.x, 0.001);

    float t_raster = rasterized_distance(input.sv_pos.xy, cam, input.sv_pos);
    float t_max = min(box_t.y, min(t_raster, VOL.max_distance));
    if (t_enter >= t_max) discard;

    RayHit hit = coneRaymarch(cam, ray_dir, t_enter, t_max, VIEW.time);
    if (!hit.hit) discard;

    float3 hit_pos = cam + ray_dir * hit.t;
    float3 normal = sdfNormal(hit_pos, VOL.params, VIEW.time, 0.001);
    float2 frag_uv = input.sv_pos.xy / VIEW.viewport;
    SdfSurface surf = shade(hit_pos, normal, VOL.params, VIEW.time, frag_uv);

    // Reprojecting through the same matrix the proxy rasterized with puts the
    // hit in the rasterized geometry's depth space exactly; its w is the hit's
    // view depth.
    float4 hit_clip = mul(VIEW.vp, float4(hit_pos, 1.0));

    float3 view_dir = -ray_dir;
    float3 lit = shadeAmbientIbl(surf, hit_pos, normal, view_dir, frag_uv);
    if (LIGHTS.num_dir > 0)
    {
        float shadow_factor = 1.0;
        if (VOL.receive_shadows != 0)
        {
            shadow_factor = cascade_shadow(hit_pos, hit_clip.w, input.sv_pos.xy);
        }
        lit += shadePbrSun(surf, normal, view_dir, LIGHTS.dir[0], shadow_factor);
    }
    // Whatever the authored shader wants to show through, already attenuated.
    lit += surf.transmitted;

    color = float4(hdr_store_cap(lit * VIEW.pre_exposure), 1.0);
    depth = hit_clip.z / max(hit_clip.w, 1e-6);
}

// The hit lies between the box's front and back faces, so it is never farther
// than a back face nor nearer than a front one. A hit on the face itself can
// round to the wrong side, so each entry clamps to its rasterized depth to keep
// the side it promises.
struct RaymarchBackOut
{
    float4 color : SV_Target;
    float depth : DEPTH_CONSERVATIVE_NEARER;
};

struct RaymarchFrontOut
{
    float4 color : SV_Target;
    float depth : DEPTH_CONSERVATIVE_FARTHER;
};

[shader("pixel")]
RaymarchBackOut raymarch_fragment(RaymarchVertexOut input)
{
    RaymarchBackOut o;
    raymarch_surface(input, o.color, o.depth);
    o.depth = depth_closer(o.depth, input.sv_pos.z);
    return o;
}

[shader("pixel")]
RaymarchFrontOut raymarch_front_fragment(RaymarchVertexOut input)
{
    RaymarchFrontOut o;
    raymarch_surface(input, o.color, o.depth);
    o.depth = depth_farther(o.depth, input.sv_pos.z);
    return o;
}

#endif

#ifdef RAYMARCH_VOLUMETRIC

[shader("vertex")]
RaymarchVertexOut raymarch_volumetric_vertex(RaymarchVertexIn v) { return raymarch_proxy(v); }

// Linear march from box entry to exit accumulating Beer-Lambert transmittance
// front to back, adding in-scattered sun light and emission per slab. The result
// is alpha-blended over the scene and writes no depth.
//
// The medium is not self-shadowed and the march is not clamped to scene depth,
// so a volume is sized not to intersect geometry it should render behind.
[shader("pixel")]
float4 raymarch_volumetric_fragment(RaymarchVertexOut input) : SV_Target
{
    float3 cam = VIEW.cam_pos.xyz;
    float3 ray_dir = normalize(input.world_pos - cam);

    float3 box_min = VOL.center.xyz - VOL.extent.xyz;
    float3 box_max = VOL.center.xyz + VOL.extent.xyz;
    float2 box_t = rayBox(cam, ray_dir, box_min, box_max);
    if (box_t.y < max(box_t.x, 0.0)) discard;
    float t_enter = max(box_t.x, 0.001);
    float t_exit = min(box_t.y, VOL.max_distance);
    if (t_enter >= t_exit) discard;

    uint step_count = uint(max(VOL.max_steps, 1));
    float step_size = (t_exit - t_enter) / float(step_count);

    float3 sun_radiance = float3(0.0, 0.0, 0.0);
    if (LIGHTS.num_dir > 0)
    {
        sun_radiance = LIGHTS.dir[0].col.xyz * LIGHTS.dir[0].dir_i.w;
    }

    float transmittance = 1.0;
    float3 luminance = float3(0.0, 0.0, 0.0);
    for (uint i = 0u; i < step_count; ++i)
    {
        float t = t_enter + (float(i) + 0.5) * step_size;
        VolumeSample vs = sampleVolume(cam + ray_dir * t, VOL.params, VIEW.time);
        if (vs.density <= 0.0) continue;

        float step_T = exp(-vs.density * step_size);
        // Energy in-scattered inside this slab is (1 - step_T) times the
        // radiance: single-scatter from the sun, plus self-emission.
        float3 step_radiance = sun_radiance * vs.scattering + vs.emission;
        luminance += transmittance * step_radiance * (1.0 - step_T);
        transmittance *= step_T;
        if (transmittance < 0.005) break;
    }

    float alpha = 1.0 - transmittance;
    if (alpha < 0.005) discard;
    return float4(hdr_store_cap(luminance * VIEW.pre_exposure), alpha);
}

#endif

#ifdef RAYMARCH_SHADOW

// The caster draws once per cascade into that cascade's slice, projected through
// the light rather than the camera. The slice's depth test composites it with
// the rasterized casters already there: the nearer occluder wins per texel.
[shader("vertex")]
RaymarchVertexOut raymarch_shadow_vertex(RaymarchVertexIn v)
{
    float3 wp = proxy_world_pos(v.pos);
    RaymarchVertexOut o;
    o.sv_pos = mul(SHADOW_UNI.light_vps[cascade_cb.cascade_idx], float4(wp, 1.0));
    o.world_pos = wp;
    return o;
}

[shader("pixel")]
float raymarch_shadow_fragment(RaymarchVertexOut input) : DEPTH_CONSERVATIVE_NEARER
{
    // `dir_i.xyz` is L, surface to light, which is what `shadePbrSun` reads from
    // the same field; incoming light travels along -L, so the shadow ray does.
    float3 ray_dir = -normalize(LIGHTS.dir[0].dir_i.xyz);

    // `world_pos` is on the box face farthest from the light, the proxy drawing
    // its back faces. Stepping back by the bounding-sphere diameter lets the
    // slab test pick up the true front-face entry from outside the box.
    float3 origin = input.world_pos - ray_dir * (length(VOL.extent.xyz) * 2.5);
    float3 box_min = VOL.center.xyz - VOL.extent.xyz;
    float3 box_max = VOL.center.xyz + VOL.extent.xyz;
    float2 box_t = rayBox(origin, ray_dir, box_min, box_max);
    if (box_t.y < max(box_t.x, 0.0)) discard;
    float t_enter = max(box_t.x, 0.001);
    float t_max = min(box_t.y, VOL.max_distance);
    if (t_enter >= t_max) discard;

    RayHit hit = coneRaymarch(origin, ray_dir, t_enter, t_max, VIEW.time);
    if (!hit.hit) discard;

    // Reprojecting through the same cascade matrix the vertex rasterized with
    // shares the rasterized casters' depth space in this slice. The march is
    // bounded by the box exit, so the hit is never behind the back face; the
    // clamp keeps a hit on that face from rounding past it.
    float3 hit_pos = origin + ray_dir * hit.t;
    float4 hit_clip = mul(SHADOW_UNI.light_vps[cascade_cb.cascade_idx], float4(hit_pos, 1.0));
    return depth_closer(hit_clip.z / max(hit_clip.w, 1e-6), input.sv_pos.z);
}

#endif

#ifdef RAYMARCH_PREPASS

{GBUFFER_COMMON}

[shader("vertex")]
RaymarchVertexOut raymarch_prepass_vertex(RaymarchVertexIn v) { return raymarch_proxy(v); }

// The surface family's march, writing what the G-buffer pre-pass writes for a
// rasterized surface: view normal and linear depth, the roughness `shade`
// returns, and motion. A volume does not move, so the hit reprojects through
// the previous view alone; a field animated by `time` changes shape with no
// motion to show for it.
GbFragmentOut raymarch_prepass(RaymarchVertexOut input, out float depth)
{
    float3 cam = VIEW.cam_pos.xyz;
    float3 ray_dir = normalize(input.world_pos - cam);

    float3 box_min = VOL.center.xyz - VOL.extent.xyz;
    float3 box_max = VOL.center.xyz + VOL.extent.xyz;
    float2 box_t = rayBox(cam, ray_dir, box_min, box_max);
    float t_enter = max(box_t.x, 0.001);
    float t_max = min(box_t.y, VOL.max_distance);

    RayHit hit = coneRaymarch(cam, ray_dir, t_enter, max(t_max, t_enter), VIEW.time);
    bool covered = hit.hit && box_t.y >= max(box_t.x, 0.0) && t_enter < t_max;

    float3 hit_pos = cam + ray_dir * (hit.hit ? hit.t : t_enter);
    float3 normal = sdfNormal(hit_pos, VOL.params, VIEW.time, 0.001);
    float2 frag_uv = input.sv_pos.xy / VIEW.viewport;
    SdfSurface surf = shade(hit_pos, normal, VOL.params, VIEW.time, frag_uv);
    if (!covered) discard;

    float4 hit_clip = mul(VIEW.vp, float4(hit_pos, 1.0));
    float view_depth = -mul(VIEW.view_mat, float4(hit_pos, 1.0)).z;
    GbFragmentOut o;
    o.nd    = float4(normalize(mul((float3x3)VIEW.view_mat, normal)), view_depth);
    o.spec  = gb_spec_metallic(saturate(surf.roughness), surf.albedo, saturate(surf.metallic));
    o.vel   = gb_motion(mul(VIEW.cur_vp, float4(hit_pos, 1.0)),
                        mul(VIEW.prev_vp, float4(hit_pos, 1.0)));
    depth = hit_clip.z / max(hit_clip.w, 1e-6);
    return o;
}

struct RaymarchPrepassBackOut
{
    float4 nd    : SV_Target0;
    float4 spec  : SV_Target1;
    float2 vel   : SV_Target2;
    float  depth : DEPTH_CONSERVATIVE_NEARER;
};

struct RaymarchPrepassFrontOut
{
    float4 nd    : SV_Target0;
    float4 spec  : SV_Target1;
    float2 vel   : SV_Target2;
    float  depth : DEPTH_CONSERVATIVE_FARTHER;
};

[shader("pixel")]
RaymarchPrepassBackOut raymarch_prepass_fragment(RaymarchVertexOut input)
{
    RaymarchPrepassBackOut o;
    GbFragmentOut g = raymarch_prepass(input, o.depth);
    o.depth = depth_closer(o.depth, input.sv_pos.z);
    o.nd = g.nd;
    o.spec = g.spec;
    o.vel = g.vel;
    return o;
}

[shader("pixel")]
RaymarchPrepassFrontOut raymarch_prepass_front_fragment(RaymarchVertexOut input)
{
    RaymarchPrepassFrontOut o;
    GbFragmentOut g = raymarch_prepass(input, o.depth);
    o.depth = depth_farther(o.depth, input.sv_pos.z);
    o.nd = g.nd;
    o.spec = g.spec;
    o.vel = g.vel;
    return o;
}

#endif
