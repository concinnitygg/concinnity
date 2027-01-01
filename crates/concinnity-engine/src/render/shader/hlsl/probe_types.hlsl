// Reflection-probe records, spliced into a shader at its PROBE_TYPES marker
// (see shader_source.rs). Declares no resource and no entry point, so it is not
// a standalone program; it exists because the probe set is bound at a different
// slot by every pass that reads it, while the record layout is one CPU struct.
//
// Splices in two halves on purpose: the records have to be declared before a
// shader's resource bindings (a binding names ProbeSet) and the sampling
// helpers after them (they read the bound set through PROBE_SET). Nothing here
// may spell either marker -- the splice would reintroduce it.
//
// The set is three bindings: a ProbeSet header with the live count, a
// StructuredBuffer of ProbeUniforms records and a TextureCubeArray with one cube
// per record. Their lengths are whatever the host allocated; the shader reads
// only the first `count`.

// The scale a probe's faces are drawn and its cube stored at, so a moonlit
// capture stays out of half float's subnormal range; every tap divides it
// back out. Mirrors `render::probe::radiance::PROBE_STORAGE_SCALE`.
static const float PROBE_STORAGE_SCALE = 256.0;

struct ProbeUniforms
{
    float4 box_min;      // xyz = influence-box min, w = parallax (1), and soft light too (2)
    float4 box_max;      // xyz = influence-box max, w = sky fallback
    float4 probe_pos;    // xyz = capture position
    float4 blend_margin; // xyz = per-axis distance the weight fades over across the box surface
};

// Mirror of `uniforms::ProbeSet`: the live record count, each cube's mip count
// and what the lookups read of the set as a whole.
struct ProbeSet
{
    uint count;
    uint mip_count;
    // The object records [x, y) of the prop a live prop probe rides on.
    uint2 subject;
    // The plane that prop rests on: up (xyz) and offset (w), dot(up, p) == w.
    float4 ground;
    // How far the probes' soft light has faded in over the sky's, 0 to 1.
    float soft_light;
    float _pad0;
    float _pad1;
    float _pad2;
};
