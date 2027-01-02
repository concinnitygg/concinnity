// The inline ray-query reflection trace, spliced into a shader at its RT_TRACE
// marker (see shader_source.rs). The second half of the ray-tracing splice:
// RT_TYPES declares the records ahead of a shader's bindings, this traverses
// them. One traversal loop for every target -- `RayQuery` lowers to
// `raytracing::intersection_query` on Metal, `SPV_KHR_ray_query` on Vulkan and
// SM 6.5 DXIL on DirectX. Nothing here may spell either marker.
//
// Hooks the including shader must provide, because each differs per binding
// model or per pass:
//   rt_params, scene_tlas, geom     - the bound params / TLAS / geometry table
//   verts / sverts                  - the static / deformed vertex stream
//   indices / sidx                  - the static / skinned index buffer
//   prefilter_level(dir, lod)       - the IBL prefilter cube at an explicit mip
//   PROBE_COMMON and ENV_ALONG      - the reflection probes, over that cube
//   tex_pool / pool_sampler         - the bindless pool (RT_TEXTURED)
//   LEVEL_WAVE_SLOPES / _SAMPLER    - the waves' slope cascades, when the pass
//                                     binds them; without, a shell is drawn
//                                     at its distant roughness
//   LEVEL_LAYER_FLOOR               - defined where a level surface shows the
//                                     floor through its shallows; without,
//                                     its water is deep throughout
// The streams are `ByteAddressBuffer`s on DirectX and structured buffers of
// `float` / `uint` elsewhere.

// Dielectric base reflectance for the Fresnel.
static const float RT_F0 = 0.04;
// The Lambert normalization the main pass divides a diffuse albedo by.
static const float RT_INV_PI = 0.31830988618;
// Floats per `Vertex` (56-byte stride): position, normal, tangent, color, uv,
// and the float each attribute the trace reads starts at.
static const uint VERTEX_FLOATS = 14u;
static const uint VERTEX_NORMAL_FLOAT = 3u;
static const uint VERTEX_TANGENT_FLOAT = 6u;
static const uint VERTEX_COLOR_FLOAT = 9u;
static const uint VERTEX_UV_FLOAT = 12u;
// Skinned objects flag bit 31 of `normal_index`; the trace then fetches the hit
// triangle from the deformed-vertex / skinned index buffers, which mirror
// the static layout. The flag is masked off before the pool sample, so skinned
// hits shade textured like static ones. Matches render_types::RT_SKINNED_FLAG.
static const uint RT_SKINNED_FLAG = 0x80000000u;

// One float of the static / deformed stream, one u32 of the static / skinned
// index buffer.
#ifdef CN_BACKEND_DIRECTX
float vert_float(uint i) { return asfloat(verts.Load(i * 4u)); }
float svert_float(uint i) { return asfloat(sverts.Load(i * 4u)); }
uint index_at(uint o) { return indices.Load(o * 4u); }
uint skinned_index_word(uint w) { return sidx.Load(w * 4u); }
#else
float vert_float(uint i) { return verts[i]; }
float svert_float(uint i) { return sverts[i]; }
uint index_at(uint o) { return indices[o]; }
uint skinned_index_word(uint w) { return sidx[w]; }
#endif

#ifdef RT_TEXTURED
float3 pool_sample_level0(uint idx, float2 uv)
{
    return tex_pool[NonUniformResourceIndex(idx)].SampleLevel(pool_sampler, uv, 0.0).rgb;
}
#endif

// Attribute fetchers into the shared 14-float `Vertex`, addressed by absolute
// vertex index `vi`. The `skinned` set reads the deformed buffer, which carries
// the identical layout.
float3 rt_vertex_normal(uint vi)
{
    uint b = vi * VERTEX_FLOATS + VERTEX_NORMAL_FLOAT;
    return float3(vert_float(b), vert_float(b + 1u), vert_float(b + 2u));
}
float3 rt_vertex_tangent(uint vi)
{
    uint b = vi * VERTEX_FLOATS + VERTEX_TANGENT_FLOAT;
    return float3(vert_float(b), vert_float(b + 1u), vert_float(b + 2u));
}
float3 rt_vertex_color(uint vi)
{
    uint b = vi * VERTEX_FLOATS + VERTEX_COLOR_FLOAT;
    return float3(vert_float(b), vert_float(b + 1u), vert_float(b + 2u));
}
float2 rt_vertex_uv(uint vi)
{
    uint b = vi * VERTEX_FLOATS + VERTEX_UV_FLOAT;
    return float2(vert_float(b), vert_float(b + 1u));
}
float3 rt_skinned_normal(uint vi)
{
    uint b = vi * VERTEX_FLOATS + VERTEX_NORMAL_FLOAT;
    return float3(svert_float(b), svert_float(b + 1u), svert_float(b + 2u));
}
float3 rt_skinned_tangent(uint vi)
{
    uint b = vi * VERTEX_FLOATS + VERTEX_TANGENT_FLOAT;
    return float3(svert_float(b), svert_float(b + 1u), svert_float(b + 2u));
}
float2 rt_skinned_uv(uint vi)
{
    uint b = vi * VERTEX_FLOATS + VERTEX_UV_FLOAT;
    return float2(svert_float(b), svert_float(b + 1u));
}

// One index from the skinned index buffer. The skinned BLAS bakes absolute
// indices, so no base_vertex is added.
uint rt_skinned_index(uint o)
{
    return skinned_index_word(o);
}

// Decode a tangent-space normal map texel. Only X and Y are read; Z is
// reconstructed from them, so a two-channel source (BC5) decodes the same as an
// RGBA8 one and normal maps can ship as BC5 blocks.
float3 decode_normal_map(float2 encoded)
{
    float2 nxy = encoded * 2.0 - 1.0;
    return float3(nxy, sqrt(saturate(1.0 - dot(nxy, nxy))));
}

// True when anything lies along the ray, as an inline query.
bool rt_occluded(RaytracingAccelerationStructure tlas, float3 origin, float3 dir, float tmin, float tmax)
{
    RayDesc r;
    r.Origin = origin;
    r.Direction = dir;
    r.TMin = tmin;
    r.TMax = tmax;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, r);
    // Drained rather than stepped once: with the opacity forced there is no
    // non-opaque candidate to resolve.
    while (q.Proceed()) {}
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

// Sun visibility at a hit: 0 where a second ray toward the sun is occluded (a
// cast shadow inside the reflection), 1 where the sun is visible or the
// shadow ray is switched off, by the settings or by the caller (`shadowed`).
float rt_shadow(float3 hp, float3 n, bool shadowed)
{
    if (!shadowed || rt_params.sun_shadows < 0.5)
    {
        return 1.0;
    }
    float3 origin = hp + n * 0.02;
    float3 dir = normalize(rt_params.sun_dir.xyz);
    return rt_occluded(scene_tlas, origin, dir, 0.001, rt_params.max_distance) ? 0.0 : 1.0;
}

// The soft light (irradiance over pi) a hit at `p` facing `n` takes: the
// reflection probes', the sky's past them, and a small constant where no
// EnvironmentMap is bound. A hit may lie off screen, where no cluster holds its
// probes, so it looks through all of them.
float3 rt_soft_light(float3 p, float3 n, bool ibl, float max_mip)
{
    float3 sky = ibl ? prefilter_level(n, max_mip) : (float3)(0.03);
    float sky_share;
    float3 soft = probe_mask_soft_light(probe_mask_all(), p, n, sky_share);
    return soft + sky * sky_share;
}

// What a hit at `p` of `roughness` reflects along `dir`, from the same sources.
float3 rt_environment(float3 p, float3 dir, float roughness, bool ibl, float max_mip)
{
    return env_along(probe_mask_all(), p, dir, 0.0, roughness, ibl ? max_mip + 1.0 : 0.0,
                     (float3)(0.03));
}

// A hit rougher than this that reflects less than RT_SOFT_SPECULAR_F0 mirrors
// the soft light it already took rather than look through the probes again for a
// faint blur of the same room.
static const float RT_SOFT_SPECULAR_ROUGHNESS = 0.5;
static const float RT_SOFT_SPECULAR_F0 = 0.1;

// Metallic/roughness shading of a hit at `p`: split IBL -- the soft light along
// N, and the environment along the onward reflection, tinted by F0 -- with the
// material's self-emission on top, so glowing surfaces light up in reflections;
// and in `sun` the sun's diffuse term (dielectric only), unshadowed. Metals drop
// the diffuse terms and tint the reflected environment by their albedo.
float3 rt_shade_hit(float3 p, float3 n, float3 albedo, float hit_rough, float metallic,
                    float3 emissive, float3 dir, bool ibl, float max_mip, out float3 sun)
{
    float3 f0 = lerp((float3)(RT_F0), albedo, metallic);
    float3 diff_a = albedo * (1.0 - metallic);
    float ndl = saturate(dot(n, rt_params.sun_dir.xyz));
    sun = diff_a * RT_INV_PI * rt_params.sun_color.xyz * ndl;
    float3 soft = rt_soft_light(p, n, ibl, max_mip);
    bool faint = max(f0.x, max(f0.y, f0.z)) < RT_SOFT_SPECULAR_F0;
    float3 spec = faint && hit_rough > RT_SOFT_SPECULAR_ROUGHNESS
        ? soft
        : rt_environment(p, reflect(dir, n), hit_rough, ibl, max_mip);
    return soft * diff_a + spec * f0 + emissive;
}

// A reflection ray's footprint: how wide it is where it leaves the surface,
// in meters, and how fast it widens, in radians: the pixel's own angle plus
// the turn the reflector's curvature adds across it.
struct RtCone
{
    float width;
    float spread;
};

#ifdef LEVEL_WAVE_SLOPES
// The surface of `waves` at `p` with radial up `up`, met by a ray along `dir`
// whose footprint there is `width` meters across: the normal its resolved
// slopes tilt, and in `alpha2` the slope variance left unresolved, the finest
// waves' included. The footprint stretches along the ray's track over the
// surface by how grazing the ray is, and each cascade is read through it as
// the water reads a pixel's. Past the tiles' reach the slopes fade into the
// variance.
float3 rt_layer_waves(LevelWaves waves, float3 p, float3 up, float3 dir, float width, out float alpha2)
{
    float texels = float(waves.layers.z);
    uint cascades = min(waves.layers.x, LEVEL_WAVE_CASCADES);
    float top = log2(max(texels, 1.0));
    // Every slope each whole tile carries, the same on every face.
    float total = 0.0;
    for (uint c = 0u; c < cascades; c++)
    {
        float layer = float(waves.layers.y + c);
        float4 whole = LEVEL_WAVE_SLOPES.SampleLevel(LEVEL_WAVE_SAMPLER, float3((float2)0.5, layer), top);
        total += max(whole.z - whole.x * whole.x, 0.0) + max(whole.w - whole.y * whole.y, 0.0);
    }
    float3 rest = p - waves.anchor.xyz;
    float near = 1.0 - smoothstep(0.75, 1.0, length(rest) / max(waves.shape.z, 1e-3));
    if (near <= 0.0)
    {
        alpha2 = waves.shape.w + total;
        return up;
    }

    float3 track = dir - up * dot(dir, up);
    float track_len = length(track);
    float3 side = abs(up.x) < 0.9 ? float3(1.0, 0.0, 0.0) : float3(0.0, 0.0, 1.0);
    float3 along = track_len > 1e-4 ? track / track_len : normalize(cross(up, side));
    float3 across = cross(up, along);
    float3 step_along = along * (width / max(abs(dot(dir, up)), 0.05));
    float3 step_across = across * width;

    float inv_radius = waves.shape.x;
    float4 rows[LEVEL_WAVE_FACES][3];
    float3 shares;
    [unroll]
    for (uint f = 0u; f < LEVEL_WAVE_FACES; f++)
    {
        [unroll]
        for (uint r = 0u; r < 3u; r++)
        {
            rows[f][r] = waves.face_rows[f * 3u + r];
        }
        shares[f] = wave_face_share(rows[f], inv_radius, waves.shape.y, rest);
    }
    shares = wave_face_shares(shares);
    float3 slope = (float3)0.0;
    float removed = 0.0;
    [unroll]
    for (uint f = 0u; f < LEVEL_WAVE_FACES; f++)
    {
        if (shares[f] <= 0.0)
        {
            continue;
        }
        WaveFacePoint at = wave_face_point(rows[f], inv_radius, rest);
        float2 dx = at.stretch * float2(dot(step_along, at.tu), dot(step_along, at.tv));
        float2 dy = at.stretch * float2(dot(step_across, at.tu), dot(step_across, at.tv));
        float4 offsets[2] = { waves.face_offsets[f * 2u], waves.face_offsets[f * 2u + 1u] };
        float2 rise = (float2)0.0;
        for (uint c = 0u; c < cascades; c++)
        {
            float inv_length = waves.inv_lengths[c];
            float layer = float(waves.layers.y + c);
            float2 uv = wave_cascade_uv(at.s, inv_length, wave_cascade_offset(offsets, c), texels);
            float4 m = LEVEL_WAVE_SLOPES.SampleGrad(LEVEL_WAVE_SAMPLER, float3(uv, layer),
                                                    dx * inv_length, dy * inv_length);
            rise += m.xy;
            removed += shares[f] * shares[f] * (max(m.z - m.x * m.x, 0.0) + max(m.w - m.y * m.y, 0.0));
        }
        slope += shares[f] * at.stretch * (rise.x * at.tu + rise.y * at.tv);
    }
    alpha2 = waves.shape.w + lerp(total, removed, near);
    return normalize(up - slope * near);
}
#endif

#ifdef RT_CANOPY
// A hit at `p` on ground growing grass, shaded as the main pass shades the far
// field: the sky through the open canopy and the ground's share lit by the sky that
// reaches it under the grass; and in `sun` the sun on the blades through the
// leaf above them and on the ground under them, unshadowed.
float3 rt_shade_canopy(CanopyShade c, float3 p, float3 n, float3 dir, bool ibl, float max_mip,
                       out float3 sun)
{
    float3 L = normalize(rt_params.sun_dir.xyz);
    float3 light = rt_params.sun_color.xyz;
    CanopyShade lit = c;
    canopy_add_light(lit, -dir, L, light, rt_params.pre_exposure);
    float3 under = light * RT_INV_PI * saturate(dot(n, L)) * canopy_transmit(c, L);
    sun = lit.light - c.light + c.ground * (c.ground_albedo * under);
    float3 sky = rt_soft_light(p, c.along, ibl, max_mip);
    float3 ground_sky = rt_soft_light(p, n, ibl, max_mip);
    return canopy_radiance(c, sky, c.ground_albedo * ground_sky * c.ground_sky);
}
#endif

// Where a ray met a triangle: the instance, the triangle, its barycentrics
// and the distance along the ray.
struct RtHit
{
    // The instance's position in the TLAS instance array, which every host
    // builds in geometry-table order (CommittedInstanceIndex). Not the user
    // instance id, which Metal reads from a descriptor field only
    // MTLAccelerationStructureUserIDInstanceDescriptor carries, and the engine
    // builds Default descriptors.
    uint inst;
    uint tri;
    float2 b;
    float t;
    // How far the light travelled before the ray that met the triangle: the
    // distance to the level surface a floor is seen through.
    float before;
};

// Shade `hit`, met by a ray from `origin` along `dir`: its light without the
// sun, and in `sun` the sun's share, through its shadow ray only when
// `shadowed`. The sun lights only a surface's front: a ray that meets a back
// face, as one leaving from under the ground does, sees no sun there.
float3 rt_shade_instance(RtHit hit, float3 origin, float3 dir, bool ibl, float max_mip, bool shadowed,
                         out float3 sun)
{
    float2 b = hit.b;
    float hit_t = hit.t;

    RtGeomEntry e = geom[hit.inst];
    bool skin = (e.normal_index & RT_SKINNED_FLAG) != 0u;
    uint nidx = e.normal_index & ~RT_SKINNED_FLAG;
    uint o = e.index_offset + hit.tri * 3u;
    float w0 = 1.0 - b.x - b.y;

    float3 nl, tl;
    float2 huv;
    float3 hcolor = (float3)(1.0);
    if (skin)
    {
        uint i0 = rt_skinned_index(o);
        uint i1 = rt_skinned_index(o + 1u);
        uint i2 = rt_skinned_index(o + 2u);
        nl = rt_skinned_normal(i0) * w0 + rt_skinned_normal(i1) * b.x + rt_skinned_normal(i2) * b.y;
        tl = rt_skinned_tangent(i0) * w0 + rt_skinned_tangent(i1) * b.x + rt_skinned_tangent(i2) * b.y;
        huv = rt_skinned_uv(i0) * w0 + rt_skinned_uv(i1) * b.x + rt_skinned_uv(i2) * b.y;
    }
    else
    {
        uint i0 = index_at(o) + e.base_vertex;
        uint i1 = index_at(o + 1u) + e.base_vertex;
        uint i2 = index_at(o + 2u) + e.base_vertex;
        nl = rt_vertex_normal(i0) * w0 + rt_vertex_normal(i1) * b.x + rt_vertex_normal(i2) * b.y;
        tl = rt_vertex_tangent(i0) * w0 + rt_vertex_tangent(i1) * b.x + rt_vertex_tangent(i2) * b.y;
        huv = rt_vertex_uv(i0) * w0 + rt_vertex_uv(i1) * b.x + rt_vertex_uv(i2) * b.y;
        hcolor = rt_vertex_color(i0) * w0 + rt_vertex_color(i1) * b.x + rt_vertex_color(i2) * b.y;
    }

    float3x3 m3 = (float3x3)e.model;
    float3 hit_n = normalize(mul(m3, nl));
    bool back = dot(hit_n, dir) > 0.0;
    if (back)
    {
        hit_n = -hit_n;
    }
    float3 hit_tan = mul(m3, tl);

    float3 tint = float3(e.tint_r, e.tint_g, e.tint_b);
    float3 emissive = float3(e.emissive_r, e.emissive_g, e.emissive_b);
    float3 hit_p = origin + dir * hit_t;
    float shadow = back ? 0.0 : rt_shadow(hit_p, hit_n, shadowed);
    float2 roughness_metallic = float2(e.roughness, e.metallic);

#ifdef RT_TEXTURED
    // Explicit level 0: a reflected ray's screen-space UV gradients are
    // unstable (neighboring pixels hit unrelated triangles), so sampling the
    // base mip avoids gradient-driven mip thrash. Skinned hits take the same
    // path -- their textures live in the same pool and the geometry entry
    // carries the real indices.
    float3 albedo = tint * pool_sample_level0(e.albedo_index, huv);
    // Perturb the geometric normal by the tangent-space normal map. The
    // flat-normal fallback decodes to (0, 0, 1) so N is unchanged when an object
    // has no map; a degenerate tangent (procedural meshes may carry none) skips
    // it and keeps the geometric normal.
    float3 n = hit_n;
    float tlen = length(hit_tan);
    if (tlen > 1e-4)
    {
        float3 nm = decode_normal_map(pool_sample_level0(nidx, huv).xy);
        float3 t = hit_tan / tlen;
        t = normalize(t - n * dot(n, t));  // Gram-Schmidt
        float3 bt = cross(n, t);
        n = normalize(t * nm.x + bt * nm.y + n * nm.z);
    }
    // Color the self-emission by the emissive map (the bistro string lights),
    // mirroring the main bindless pass. Gated on a non-zero pool index; the flat
    // variant has no pool and keeps the scalar emissive.
    if (e.emissive_map_index != 0u)
    {
        emissive *= pool_sample_level0(e.emissive_map_index, huv);
    }
    if (e.orm_map_index != 0u)
    {
        roughness_metallic *= pool_sample_level0(e.orm_map_index, huv).yz;
    }
#ifdef RT_CANOPY
    // Ground growing grass reflects as the meadow over it: no acceleration
    // structure holds the blades, so the hit is shaded as the far field past
    // them, its covers and canopy seen back along the ray.
    if (e.far_canopy != 0u)
    {
        float footprint = (hit.before + hit_t) * RT_CANOPY_SPREAD;
        GroundPlace place = (GroundPlace)0;
        if (canopy_on_planet(e.far_canopy))
        {
            place = ground_place(hit_p, hit_n, footprint, canopy_layers(e.far_canopy));
            GroundTaps taps = ground_taps(huv, (float2)(0.0), (float2)(0.0), GROUND_HEX_FAR);
            GroundSurface surface = ground_surface_at(place, nidx, tint, taps);
            place.covered = 1.0 - surface.keep;
            albedo = surface.layer.albedo;
        }
        CanopyShade canopy = canopy_at(e.far_canopy, place, hit_p, hit_n, hcolor, albedo, -dir,
                                       footprint, (float2)(0.0), RT_CANOPY_PAST_BLADES, true);
        float3 shaded = rt_shade_canopy(canopy, hit_p, hit_n, dir, ibl, max_mip, sun) + emissive;
        sun *= shadow;
        return shaded;
    }
#endif
#else
    float3 n = hit_n;
    float3 albedo = tint;
#endif
    float3 shaded = rt_shade_hit(hit_p, n, albedo, roughness_metallic.x, roughness_metallic.y,
                                 emissive, dir, ibl, max_mip, sun);
    sun *= shadow;
    return shaded;
}

// The index of refraction of the water under a level surface.
static const float RT_WATER_IOR = 1.33;
// How many depth falloffs into the water a ray looks for the floor: past it
// the floor shows through less than 1%.
static const float RT_COLUMN_FALLOFFS = 4.6;
// The share of a level surface's light the water under it carries below
// which the floor is not looked for, and over how much more the floor fades
// in: toward grazing the mirror covers it.
static const float RT_COLUMN_MIN_SHARE = 0.25;
static const float RT_COLUMN_FADE = 0.15;

// Where the ray arriving along `dir` at `p` on `layer`, of normal `n` and
// rest normal `up`, meets the floor once refracted into the water, among the
// instances `mask` selects: `hit` along `down`, within the depth the floor
// still shows through, and in `fade` how much of the floor shows as the
// mirror takes over toward grazing. False where the water is deep
// throughout, the floor lies too deep to show, or the mirror covers the
// water.
bool rt_column_floor(LevelLayer layer, float3 p, float3 n, float3 up, float3 dir, uint mask,
                     out float3 down, out float fade, out RtHit hit)
{
    hit = (RtHit)0;
    down = refract(dir, n, 1.0 / RT_WATER_IOR);
    fade = 0.0;
#ifdef LEVEL_LAYER_FLOOR
    float falloff = layer.column.w;
    float water = 1.0 - level_layer_fresnel(saturate(-dot(n, dir)), layer.body.w);
    fade = saturate((water - RT_COLUMN_MIN_SHARE) / RT_COLUMN_FADE);
    if (falloff <= 0.0 || fade <= 0.0 || dot(down, up) >= 0.0)
    {
        return false;
    }
    RayDesc ray;
    ray.Origin = p;
    ray.Direction = down;
    ray.TMin = 0.01;
    ray.TMax = falloff * RT_COLUMN_FALLOFFS;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> rq;
    rq.TraceRayInline(scene_tlas, RAY_FLAG_NONE, mask, ray);
    while (rq.Proceed()) {}
    if (rq.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    {
        return false;
    }
    hit.inst = rq.CommittedInstanceIndex();
    hit.tri = rq.CommittedPrimitiveIndex();
    hit.b = rq.CommittedTriangleBarycentrics();
    hit.t = rq.CommittedRayT();
    return true;
#else
    return false;
#endif
}

// A hit at `p` on `layer` with normal `n` and GGX `alpha`, seen along `dir`: the
// environment mirrored off it by its Fresnel share, and under it the water
// lit by the sky over the floor's light `seen` by `depth_share`
// (`level_layer_column`); and in `sun` the same water lit by the sun over the
// floor's sun share `seen_sun`, and the sun's glint off its roughness,
// unshadowed.
float3 rt_shade_layer(LevelLayer layer, float3 p, float3 n, float alpha, float3 dir, bool ibl,
                      float max_mip, float depth_share, float3 seen, float3 seen_sun, out float3 sun)
{
    float3 v = -dir;
    float3 L = normalize(rt_params.sun_dir.xyz);
    float3 light = rt_params.sun_color.xyz;
    float fresnel = level_layer_fresnel(saturate(dot(n, v)), layer.body.w);
    float3 reflected = rt_environment(p, reflect(dir, n), sqrt(alpha), ibl, max_mip);
    float3 sky = rt_soft_light(p, n, ibl, max_mip);
    float3 shallow = layer.column.rgb;
    float3 body = layer.body.rgb;
    float3 sun_lit = light * (saturate(dot(n, L)) * RT_INV_PI);
    sun = (1.0 - fresnel) * level_layer_column(shallow, body, depth_share, seen_sun, sun_lit)
        + level_layer_glint(n, v, alpha, L, light);
    return fresnel * reflected + (1.0 - fresnel) * level_layer_column(shallow, body, depth_share, seen, sky);
}

// Fold a hit's shadowed `sun` share into its light, or keep it apart in
// `sunlit` when `split`.
void rt_add_sun(float3 sun, bool split, inout float3 shaded, inout float3 sunlit)
{
    if (split)
    {
        sunlit = sun;
    }
    else
    {
        shaded += sun;
    }
}

// Trace the span of one reflection ray from `origin` along `dir`, of footprint
// `cone`, between `from` and `to` along it, against the instances `mask`
// selects, and shade what it hits, casting the hit's sun-shadow ray only when
// `shadowed`. A level surface within the span is met analytically and hides
// whatever lies under it; past the span the ray escapes, so a surface hidden
// under land there never shows through. Returns how far along the ray the
// hit lies, or 0 when the span found nothing, with `shaded` zero: the miss
// fallback is the caller's, because a screen-space resolve and a glass pane
// want different ones. When `split`, `shaded` is the hit's light without the
// sun and `sunlit` the sun's share, for a caller that dims the sun itself;
// otherwise `shaded` holds both and `sunlit` is zero.
float rt_trace_span(float3 origin, float3 dir, RtCone cone, float from, float to, uint mask, bool ibl,
                    float max_mip, bool shadowed, bool split, out float3 shaded, out float3 sunlit)
{
    shaded = (float3)(0.0);
    sunlit = (float3)(0.0);

    uint layer_i;
    float layer_t = level_layers_nearest(rt_params.level.layers, rt_params.cam_pos.xyz, origin, dir, layer_i);
    bool layer_reached = layer_t > from && layer_t <= to;
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = max(from, 0.01);
    ray.TMax = layer_reached ? max(layer_t, ray.TMin) : to;

    RayQuery<RAY_FLAG_FORCE_OPAQUE> rq;
    rq.TraceRayInline(scene_tlas, RAY_FLAG_NONE, mask, ray);
    while (rq.Proceed()) {}

    // The triangle to shade: the span's own hit, or the floor a level surface
    // shows through its shallows. One shading site serves both.
    RtHit hit = (RtHit)0;
    float3 hit_origin = origin;
    float3 hit_dir = dir;
    bool meets = rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    bool on_layer = !meets && layer_reached;
    if (!meets && !layer_reached)
    {
        return 0.0;
    }
    LevelLayer layer = rt_params.level.layers[layer_i];
    float3 layer_p = origin + dir * layer_t;
    float3 layer_n = (float3)(0.0);
    float alpha = layer.surface.y;
    float shadow = 1.0;
    float fade = 0.0;
    if (meets)
    {
        hit.inst = rq.CommittedInstanceIndex();
        hit.tri = rq.CommittedPrimitiveIndex();
        hit.b = rq.CommittedTriangleBarycentrics();
        hit.t = rq.CommittedRayT();
    }
    else
    {
        float3 layer_up = level_layer_normal(layer, layer_p);
        shadow = rt_shadow(layer_p, layer_up, shadowed);
        layer_n = layer_up;
#ifdef LEVEL_WAVE_SLOPES
        if (layer.shape.w > 0.0 && rt_params.level.waves.anchor.w > 0.5)
        {
            float alpha2;
            float width = cone.width + cone.spread * layer_t;
            layer_n = rt_layer_waves(rt_params.level.waves, layer_p, layer_up, dir, width, alpha2);
            alpha = sqrt(alpha2);
        }
#endif
        meets = rt_column_floor(layer, layer_p, layer_n, layer_up, dir, mask, hit_dir, fade, hit);
        hit.before = layer_t;
        hit_origin = layer_p;
    }

    float3 seen = (float3)(0.0);
    float3 seen_sun = (float3)(0.0);
    if (meets)
    {
        // The floor under a layer takes the layer's sun shadow.
        seen = rt_shade_instance(hit, hit_origin, hit_dir, ibl, max_mip, shadowed && !on_layer, seen_sun);
    }
    if (!on_layer)
    {
        shaded = seen;
        rt_add_sun(seen_sun, split, shaded, sunlit);
        return hit.t;
    }
    float share = meets ? lerp(1.0, level_layer_depth_share(hit.t, layer.column.w), fade) : 1.0;
    float3 sun;
    shaded = rt_shade_layer(layer, layer_p, layer_n, alpha, dir, ibl, max_mip, share, seen, seen_sun,
                            sun);
    rt_add_sun(sun * shadow, split, shaded, sunlit);
    return layer_t;
}

// The near span of one reflection ray, from its origin to the authored reach,
// against every instance (see `rt_trace_span`).
float rt_trace_reflection_cone(float3 origin, float3 dir, RtCone cone, bool ibl, float max_mip,
                               bool shadowed, out float3 shaded)
{
    float3 sunlit;
    return rt_trace_span(origin, dir, cone, 0.0, rt_params.max_distance, 0xFFu, ibl, max_mip, shadowed,
                         false, shaded, sunlit);
}

// `rt_trace_reflection_cone` for a ray of no footprint, for a pass that reads
// no surface detail through one.
float rt_trace_reflection(float3 origin, float3 dir, bool ibl, float max_mip, bool shadowed,
                          out float3 shaded)
{
    RtCone point_ray;
    point_ray.width = 0.0;
    point_ray.spread = 0.0;
    return rt_trace_reflection_cone(origin, dir, point_ray, ibl, max_mip, shadowed, shaded);
}
