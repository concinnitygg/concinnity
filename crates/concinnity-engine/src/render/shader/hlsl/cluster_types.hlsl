// The froxel cluster grid, spliced at a shader's CLUSTER_TYPES marker (see
// shader_source.rs): the params block the binning kernel and every reader of its
// lists share, and the list layout. Declares no resource and no entry point.
// Nothing here may spell the marker itself.
//
// One buffer holds every cluster's light list (a count followed by indices in
// ascending order), then every cluster's two reflection-probe masks: bit `i` of
// the influence mask is set when probe `i`'s influence reaches the cluster, and
// bit `i` of the nearest mask when probe `i` can be the nearest capture to a
// point in it. Probes past MAX_CLUSTERED_PROBES have no bit and are never
// masked out. Every cluster's decal summary and mask follow: bit `i` of the mask
// is set when the view's `i`th decal reaches the cluster, and bit `w` of the
// summary when word `w` of the mask is not zero.
//
// Layout must match render_types.rs: ClusterParams (144 B) and the
// CLUSTER_LIGHT_LIST_STRIDE / MAX_LIGHTS_PER_CLUSTER / CLUSTER_PROBE_MASK_WORDS
// / MAX_CLUSTERED_PROBES / CLUSTER_DECAL_MASK_WORDS /
// CLUSTER_DECAL_SUMMARY_WORDS constants.

static const uint CLUSTER_LIGHT_LIST_STRIDE = 64u;
static const uint MAX_LIGHTS_PER_CLUSTER = 63u;
static const uint CLUSTER_PROBE_MASK_WORDS = 8u;
static const uint MAX_CLUSTERED_PROBES = 256u;
static const uint CLUSTER_DECAL_MASK_WORDS = 128u;
static const uint CLUSTER_DECAL_SUMMARY_WORDS = 4u;

struct ClusterParams
{
    float4x4 inv_view_proj;
    // xyz = camera position, w = z_near. float4 pairs rather than float3 +
    // scalar: MSL sizes a constant-buffer float3 at 16 bytes, so the packed
    // 144-byte CPU layout only survives on every target without vec3 fields.
    float4   cam_pos_znear;
    // xyz = view forward, w = z_far.
    float4   view_forward_zfar;
    uint     grid_x;
    uint     grid_y;
    uint     grid_z;
    uint     num_lights;
    float    screen_w;
    float    screen_h;
    uint     use_clusters;
    uint     num_probes;
    // This view's run of the frame's decal records.
    uint     num_decals;
    uint     first_decal;
    uint     _pad0;
    uint     _pad1;
};

// One decal: a unit box in its own space, stamped along the box's Y axis.
struct GpuDecal
{
    // World -> box, the rows of the affine inverse model.
    float4 world_to_box[3];
    // Linear RGB x alpha.
    float4 tint;
    // The image's index in the texture pool.
    uint   texture_index;
    // How much of the decal is left as it fades out of the view, 0 to 1.
    float  fade;
    uint   _pad0;
    uint   _pad1;
};

// A world-space point in `decal`'s box space, where the box spans
// [-0.5, 0.5]^3.
float3 decal_box_point(GpuDecal decal, float3 world_pos)
{
    float4 p = float4(world_pos, 1.0);
    return float3(dot(decal.world_to_box[0], p), dot(decal.world_to_box[1], p),
                  dot(decal.world_to_box[2], p));
}

// The mask words a frame with `num_decals` records writes and reads.
uint cluster_decal_mask_words(uint num_decals)
{
    return min((num_decals + 31u) / 32u, CLUSTER_DECAL_MASK_WORDS);
}

// First word of cluster `cid`'s influence mask in a grid of `cluster_count`
// clusters, past every cluster's light list; its nearest mask follows it.
uint cluster_probe_mask_base(uint cluster_count, uint cid)
{
    return cluster_count * CLUSTER_LIGHT_LIST_STRIDE + cid * 2u * CLUSTER_PROBE_MASK_WORDS;
}

// First word of cluster `cid`'s decal summary, past every cluster's probe
// masks; its decal mask follows it.
uint cluster_decal_summary_base(uint cluster_count, uint cid)
{
    return cluster_count * (CLUSTER_LIGHT_LIST_STRIDE + 2u * CLUSTER_PROBE_MASK_WORDS)
         + cid * (CLUSTER_DECAL_SUMMARY_WORDS + CLUSTER_DECAL_MASK_WORDS);
}
