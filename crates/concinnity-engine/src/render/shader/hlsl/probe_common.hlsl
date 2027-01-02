// Reflection-probe sampling, spliced into a shader at its PROBE_COMMON marker
// (see shader_source.rs). The second half of the probe splice: PROBE_TYPES
// declares the records ahead of a shader's bindings, this reads the bound set.
//
// Hooks the including shader must provide, because they differ per binding
// model: `PROBE_SET` names the bound ProbeSet, `PROBE_RECORDS` the bound
// ProbeUniforms buffer, and `probe_cubes` / `probe_cube_sampler` the bound
// probe cube array and its sampler. A shader that sees the camera's cluster
// grid also defines `CLUSTER` (the bound ClusterParams) and `CLUSTER_LIST` (the
// per-cluster lists), which lets it read only the probes binned into a
// fragment's cluster.
// Nothing here may spell either marker -- the splice would reintroduce it.

// The probe cube mip a surface of `roughness` reflects at: the cubes carry
// their own prefilter chain, whatever the environment map's is.
float probe_lod(float roughness)
{
    return roughness * (float(PROBE_SET.mip_count) - 1.0);
}

// How far reflection ray `R` sweeps across one pixel, in radians: the
// geometric mean of its footprint's two axes. A curved mirror's rim sweeps
// far along one axis only, and blurring both by the longer grays it out.
float reflection_sweep(float3 R)
{
    return sqrt(length(ddx(R)) * length(ddy(R)));
}

// The mip a ray reads a cube of `size` texels a face at: `lod`, widened by how
// many texels the ray crosses as it sweeps `sweep` radians across one pixel,
// which grows at grazing or distant angles.
float cube_footprint_lod(float lod, float sweep, uint size)
{
    return lod + log2(max(sweep * 0.5 * float(size), 1.0));
}

// Slice `i` of the probe cube array at mip `lod`: the radiance its capture
// drew, and in alpha how much of the direction the capture covers. Where it
// covers less, its reader adds the sky behind it.
float4 probe_cube_sample(uint i, float3 dir, float lod)
{
    float4 c = probe_cubes.SampleLevel(probe_cube_sampler, float4(dir, float(i)), lod);
    return float4(c.rgb * (1.0 / PROBE_STORAGE_SCALE), c.a);
}

// Probe `i`'s record, or nothing past the live ones. No caller passes an index
// past them; llvmpipe, Mesa's software renderer, crashes on an unguarded read
// in a loop over the set.
ProbeUniforms probe_record(uint i)
{
    ProbeUniforms probe = (ProbeUniforms)0;
    if (i < PROBE_SET.count)
    {
        probe = PROBE_RECORDS[i];
    }
    return probe;
}

// The probes a lookup may read: a cluster's two masks at CLUSTER_LIST[`base`],
// or with `base` at PROBE_MASK_ALL every probe of the set.
struct ProbeMask
{
    uint base;
};

static const uint PROBE_MASK_ALL = 0xffffffffu;

// Every live probe.
ProbeMask probe_mask_all()
{
    ProbeMask m;
    m.base = PROBE_MASK_ALL;
    return m;
}

// Word `w` of mask `which` (0 influence, 1 nearest) in `m`'s block: bit `b`
// covers probe `32 * w + b`, and every bit is set past what a cluster mask holds.
uint probe_mask_word(ProbeMask m, uint which, uint w)
{
#ifdef CLUSTER_LIST
    if (m.base != PROBE_MASK_ALL && w < CLUSTER_PROBE_MASK_WORDS)
    {
        return CLUSTER_LIST[m.base + which * CLUSTER_PROBE_MASK_WORDS + w];
    }
#endif
    return 0xffffffffu;
}

// The bits of mask word `w` that name a live probe.
uint probe_live_bits(uint word, uint w)
{
    uint left = PROBE_SET.count - w * 32u;
    return left >= 32u ? word : word & ((1u << left) - 1u);
}

#ifdef CLUSTER_LIST

// The cluster holding a fragment at screen UV `uv` and view depth
// `view_depth`, on the grid the binning kernel built this frame.
uint cluster_at(float2 uv, float view_depth)
{
    uint cx = min(uint(uv.x * float(CLUSTER.grid_x)), CLUSTER.grid_x - 1u);
    uint cy = min(uint(uv.y * float(CLUSTER.grid_y)), CLUSTER.grid_y - 1u);
    float zd = max(view_depth, CLUSTER.cam_pos_znear.w);
    uint cz = min(uint(log(zd / CLUSTER.cam_pos_znear.w) / log(CLUSTER.view_forward_zfar.w / CLUSTER.cam_pos_znear.w)
                       * float(CLUSTER.grid_z)),
                  CLUSTER.grid_z - 1u);
    return cx + cy * CLUSTER.grid_x + cz * CLUSTER.grid_x * CLUSTER.grid_y;
}

// The probes binned into cluster `cid`.
ProbeMask probe_cluster_mask(uint cid)
{
    ProbeMask m;
    m.base = cluster_probe_mask_base(CLUSTER.grid_x * CLUSTER.grid_y * CLUSTER.grid_z, cid);
    return m;
}

// The probes that may matter at world-space point `world_pos`, seen at screen
// UV `uv`: its cluster's on the main camera's view, else the whole set.
ProbeMask probe_mask_at(float2 uv, float3 world_pos)
{
    if (CLUSTER.use_clusters == 0u)
    {
        return probe_mask_all();
    }
    float view_depth = dot(world_pos - CLUSTER.cam_pos_znear.xyz, CLUSTER.view_forward_zfar.xyz);
    return probe_cluster_mask(cluster_at(uv, view_depth));
}

#endif

// The direction from a prop probe's capture point `eye` toward where ray `R`
// from `world_pos` meets the plane the prop rests on (PROBE_SET.ground), so the
// ground and shadows under the prop land where a traced ray finds them. A ray
// that does not fall toward the plane keeps `R`, and a falling one turns to `R`
// as its hit recedes toward the horizon, where the capture holds no ground.
float3 prop_ground_dir(float3 eye, float3 world_pos, float3 R)
{
    float3 up = PROBE_SET.ground.xyz;
    float fall = -dot(R, up);
    if (fall <= 0.0)
    {
        return R;
    }
    float height = max(dot(world_pos, up) - PROBE_SET.ground.w, 1e-4);
    // The hit, world_pos + R * height / fall, less eye, scaled by fall.
    return R * height + (world_pos - eye) * fall;
}

// Where the ray from `p`, in the box `lo`..`hi`, along `R` leaves it. A ray
// parallel to a pair of faces never leaves through them, even cast from a point
// on one.
float3 box_exit(float3 p, float3 R, float3 lo, float3 hi)
{
    bool3 parallel = abs(R) < 1e-4;
    float3 inv_r = 1.0 / select(parallel, (float3)(1.0), R);
    float3 t_far = select(parallel, (float3)(1e30), max((hi - p) * inv_r, (lo - p) * inv_r));
    return p + R * max(min(min(t_far.x, t_far.y), t_far.z), 0.0);
}

// Box-parallax sample of probe cube `i`: intersect the world-space reflection
// ray with the probe's influence box and re-anchor the sample direction at that
// hit relative to the capture point, so a static captured cube tracks a moving
// camera. A point outside the box casts from the nearest point of the box, so
// the sample stays continuous across the box surface, where a neighboring
// probe blends in. A probe without parallax (box_min.w <= 0.5) samples along
// the raw ray, its scene lying far past its box, except that a prop probe
// (blend_margin.w) re-aims a ray at the ground its prop rests on. Never reads
// finer than the probe's finest mip (probe_pos.w), the one its capture starts
// at. Alpha is the capture's coverage, as `probe_cube_sample` gives it.
float4 sample_probe_radiance(uint i, ProbeUniforms probe, float3 world_pos, float3 R, float lod)
{
    float3 sample_dir = R;
    if (probe.blend_margin.w > 0.5)
    {
        sample_dir = prop_ground_dir(probe.probe_pos.xyz, world_pos, R);
    }
    else if (probe.box_min.w > 0.5)
    {
        float3 p = clamp(world_pos, probe.box_min.xyz, probe.box_max.xyz);
        sample_dir = box_exit(p, R, probe.box_min.xyz, probe.box_max.xyz) - probe.probe_pos.xyz;
    }
    return probe_cube_sample(i, sample_dir, max(lod, probe.probe_pos.w));
}

// Blend weight of probe `i` at `world_pos`: 1 deep inside its influence box, 0.5
// on the surface, 0 its per-axis blend margin outside.
float probe_weight(uint i, float3 world_pos)
{
    ProbeUniforms probe = probe_record(i);
    float3 c = 0.5 * (probe.box_min.xyz + probe.box_max.xyz);
    float3 he = 0.5 * (probe.box_max.xyz - probe.box_min.xyz);
    float3 margin = probe.blend_margin.xyz;
    // Signed distance to the box surface in margins: positive inside, negative out.
    float3 q = (abs(world_pos - c) - he) / margin;
    float sd = -(length(max(q, (float3)(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0));
    return smoothstep(-1.0, 1.0, sd);
}

// The influence-weighted blend of `probes` at `world_pos` along world-space ray
// `R` (partition of unity): the weight-normalized sum of each covering probe's
// box-projected sample at mip `level`, the footprint already applied, in index
// order, into `radiance`, its alpha the blended coverage. False, with
// `radiance` zero, when no probe's influence reaches the point.
bool probe_mask_blend(ProbeMask probes, float3 world_pos, float3 R, float level,
                      out float4 radiance)
{
    float4 acc = (float4)(0.0);
    float wsum = 0.0;
    for (uint w = 0u; w * 32u < PROBE_SET.count; w++)
    {
        uint bits = probe_live_bits(probe_mask_word(probes, 0u, w), w);
        while (bits != 0u)
        {
            uint i = w * 32u + firstbitlow(bits);
            bits &= bits - 1u;
            float wt = probe_weight(i, world_pos);
            if (wt > 0.0)
            {
                acc += wt * sample_probe_radiance(i, probe_record(i), world_pos, R, level);
                wsum += wt;
            }
        }
    }
    radiance = wsum > 0.0 ? acc / wsum : (float4)(0.0);
    return wsum > 0.0;
}

// The direction a surface at `world_pos` facing `N` reads `probe`'s soft light
// in: from the capture point toward where `N` leaves the probe's box. The box
// grows to hold the point with a tenth of its size to spare, so a surface on a
// wall or just outside one, whose normal tips through the wall's plane, does not
// jump from what lies across the room to what lies beside it. The spare does not
// follow the blend margin, which may be nothing.
float3 probe_soft_dir(ProbeUniforms probe, float3 world_pos, float3 N)
{
    float3 spare = 0.1 * (probe.box_max.xyz - probe.box_min.xyz);
    float3 lo = min(probe.box_min.xyz, world_pos - spare);
    float3 hi = max(probe.box_max.xyz, world_pos + spare);
    return box_exit(world_pos, N, lo, hi) - probe.probe_pos.xyz;
}

// How deep inside a probe's box, in blend margins, a surface comes to take the
// probe's soft light whole, whichever way it faces.
static const float PROBE_SOFT_INSIDE_BAND = 0.1;

// The soft light `probes` give a surface at `world_pos` facing `N`: the
// irradiance over pi, read from their last mip, whose GGX lobe at roughness 1
// is the cosine lobe. `sky_share` is how much of the sky's own the caller adds.
//
// For a surface on or outside a probe's box, a point moved out along `N` by the
// blend margin decides, so the two sides of a thin wall read the rooms they
// face: whole where the point lies inside, fading out over the margin past it.
// Inside the box that answer blends to the whole light, which a surface takes
// from PROBE_SOFT_INSIDE_BAND margins in. A surface up to two margins outside
// may take some; `influence_bounds` and the cluster grid reach that far. Only a
// probe whose box follows the walls gives any (box_min.w).
float3 probe_mask_soft_light(ProbeMask probes, float3 world_pos, float3 N, out float sky_share)
{
    sky_share = 1.0;
    if (PROBE_SET.soft_light <= 0.0)
    {
        return (float3)(0.0);
    }
    float level = float(PROBE_SET.mip_count) - 1.0;
    float4 acc = (float4)(0.0);
    float wsum = 0.0;
    for (uint w = 0u; w * 32u < PROBE_SET.count; w++)
    {
        uint bits = probe_live_bits(probe_mask_word(probes, 0u, w), w);
        while (bits != 0u)
        {
            uint i = w * 32u + firstbitlow(bits);
            bits &= bits - 1u;
            ProbeUniforms probe = probe_record(i);
            if (probe.box_min.w <= 1.5)
            {
                continue;
            }
            float3 margin = probe.blend_margin.xyz;
            float3 c = 0.5 * (probe.box_min.xyz + probe.box_max.xyz);
            float3 he = 0.5 * (probe.box_max.xyz - probe.box_min.xyz);
            float3 outside = max(abs(world_pos + N * margin - c) - he, (float3)(0.0)) / margin;
            // In margins, how deep inside the box the surface itself lies.
            float3 q = (abs(world_pos - c) - he) / margin;
            float depth = -max(q.x, max(q.y, q.z));
            float wt = lerp(1.0 - smoothstep(0.0, 1.0, length(outside)), 1.0,
                            saturate(depth / PROBE_SOFT_INSIDE_BAND));
            if (wt > 0.0)
            {
                acc += wt * probe_cube_sample(i, probe_soft_dir(probe, world_pos, N), level);
                wsum += wt;
            }
        }
    }
    acc *= PROBE_SET.soft_light / max(wsum, 1.0);
    sky_share = saturate(1.0 - acc.a);
    return acc.rgb;
}

// The share of the blend `probe_mask_blend` takes at `world_pos` from probes
// captured around a prop they leave out (blend_margin.w); 0 where no probe's
// influence reaches.
float probe_mask_subject_share(ProbeMask probes, float3 world_pos)
{
    float own = 0.0;
    float wsum = 0.0;
    for (uint w = 0u; w * 32u < PROBE_SET.count; w++)
    {
        uint bits = probe_live_bits(probe_mask_word(probes, 0u, w), w);
        while (bits != 0u)
        {
            uint i = w * 32u + firstbitlow(bits);
            bits &= bits - 1u;
            float wt = probe_weight(i, world_pos);
            own += wt * probe_record(i).blend_margin.w;
            wsum += wt;
        }
    }
    return wsum > 0.0 ? own / wsum : 0.0;
}

// How much of the reflection at `world_pos` belongs to the environment rather
// than to `probe`, the nearest capture of a point no probe's influence reaches:
// 0 out to the box grown by its blend margin, where that influence ends, rising
// to 1 one largest half-extent of the box further out. A capture stands in for
// the scenery about as far past its box as the box is wide. A probe without
// the sky fallback keeps the reflection whole.
float probe_sky_share(ProbeUniforms probe, float3 world_pos)
{
    if (probe.box_max.w <= 0.5)
    {
        return 0.0;
    }
    float3 c = 0.5 * (probe.box_min.xyz + probe.box_max.xyz);
    float3 he = 0.5 * (probe.box_max.xyz - probe.box_min.xyz);
    float3 outside = max(abs(world_pos - c) - he - probe.blend_margin.xyz, (float3)(0.0));
    float reach = max(max(he.x, he.y), max(he.z, 1e-4));
    return smoothstep(0.0, reach, length(outside));
}

// Probe radiance for `world_pos` along world-space ray `R` at mip `level` as
// given: the blend of every probe covering the point, else the nearest probe
// by capture distance from the mask's nearest set, already weighted by its
// share. `sky_share` is how much of what a world without probes reflects
// there (the environment cube, or nothing) the caller adds to it: what the
// captures leave uncovered on the blend, and off it also `probe_sky_share` of
// the nearest probe, so a surface far outside every box reflects the sky
// rather than one capture of somewhere else. For a caller that cannot take
// the ray's pixel derivatives where it reads.
float3 probe_mask_specular_at(ProbeMask probes, float3 world_pos, float3 R, float level,
                              out float sky_share)
{
    float4 blended;
    if (probe_mask_blend(probes, world_pos, R, level, blended))
    {
        sky_share = 1.0 - blended.a;
        return blended.rgb;
    }
    float near_d = 1e30;
    uint near_i = 0u;
    for (uint v = 0u; v * 32u < PROBE_SET.count; v++)
    {
        uint bits = probe_live_bits(probe_mask_word(probes, 1u, v), v);
        while (bits != 0u)
        {
            uint i = v * 32u + firstbitlow(bits);
            bits &= bits - 1u;
            float d = distance(world_pos, probe_record(i).probe_pos.xyz);
            if (d < near_d)
            {
                near_d = d;
                near_i = i;
            }
        }
    }
    float far = probe_sky_share(probe_record(near_i), world_pos);
    if (far >= 1.0)
    {
        sky_share = 1.0;
        return (float3)(0.0);
    }
    float4 nearest = sample_probe_radiance(near_i, probe_record(near_i), world_pos, R, level);
    sky_share = far + (1.0 - far) * (1.0 - nearest.a);
    return nearest.rgb * (1.0 - far);
}

// As `probe_mask_specular_at`, at the roughness mip `lod` widened by the
// `sweep` of the ray itself (`cube_footprint_lod`) rather than of the
// box-projected direction, which kinks across a box face.
float3 probe_mask_specular(ProbeMask probes, float3 world_pos, float3 R, float lod, float sweep,
                           out float sky_share)
{
    uint size, height, slices;
    probe_cubes.GetDimensions(size, height, slices);
    return probe_mask_specular_at(probes, world_pos, R, cube_footprint_lod(lod, sweep, size), sky_share);
}
