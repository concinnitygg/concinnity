// The CPU-visible records the forward main pass binds, spliced at a shader's
// MAIN_TYPES marker. The first half of the main-pass splice: this declares what
// a binding names, `main_shading.hlsl` the body that reads it.
//
// Layouts must match render_types.rs: GpuLight (64 B), SpotShadowData (80 B),
// AreaLightData (32 B).

{VIEW_UNIFORMS}

{OBJECT_COMMON}

{LIGHT_TYPES}

// GpuLight.kind discriminants (LIGHT_KIND_* in render_types.rs).
static const uint LIGHT_KIND_SPOT = 1u;
static const uint LIGHT_KIND_AREA = 2u;

uint light_kind(GpuLight l) { return asuint(l.direction_kind.w); }

// Closest a point or spot light is treated as being, in meters, so a surface
// touching one stays finite.
static const float LIGHT_MIN_DISTANCE = 0.01;

// Inverse-square falloff at `dist` meters, windowed to reach zero at `range`.
float light_distance_attenuation(float dist, float range)
{
    float t = dist / max(range, LIGHT_MIN_DISTANCE);
    float window = saturate(1.0 - t * t * t * t);
    float d = max(dist, LIGHT_MIN_DISTANCE);
    return window / (d * d);
}

// How much of a point or spot light's intensity reaches a point `dist` meters
// away, `L` being the direction from there to the light, before shadowing.
float light_attenuation(GpuLight l, float3 L, float dist)
{
    float atten = light_distance_attenuation(dist, l.position_range.w);
    if (light_kind(l) == LIGHT_KIND_SPOT)
    {
        // Full brightness inside cos_inner, a squared fade to black at cos_outer.
        float cd = dot(l.direction_kind.xyz, -L);
        float t = saturate((cd - l.cos_outer) / max(l.cos_inner - l.cos_outer, 1e-4));
        atten *= t * t;
    }
    return atten;
}

// One shadowed spot's slice projection; indexed by GpuLight.shadow_index,
// which doubles as the array layer.
struct SpotShadowData
{
    float4x4 light_vp;
    float depth_bias;
    float normal_bias;
    float2 _pad;
};

// One rectangular area light's extent, indexed by GpuLight.data_index. The
// edges are pre-scaled by the half-extents, so the corners are
// center +/- right +/- up.
struct AreaLightData
{
    // xyz = right edge, w = the two-sided flag's bits.
    float4 right_two_sided;
    // xyz = up edge, w unused.
    float4 up_pad;
};

{CLUSTER_TYPES}
