<!-- Auto-generated - do not edit. -->

# Shader

Replaces how surfaces are shaded, and optionally how vertices are placed,
with HLSL functions of your own. One source serves every backend.

A Shader is optional: draws it does not claim use the engine's own lighting
and projection.

# The two hooks

Each file defines a function, not an entry point; the engine calls it from
its own pipeline:

```hlsl
// the `fragment` file, required
float4 shade(VertexOut v, GpuObjectData od);

// the `vertex` file, optional
VertexOut transform(float4x4 model, float3 pos, float3 normal, float3 tangent,
                    float3 color, float2 uv);
```

`shade` returns linear color with alpha. `od` is the surface's material
record: `tint_roughness`, `emissive_metallic`, `albedo_index`,
`normal_index`, `emissive_map_index`, `orm_map_index` and
`bb_max_alpha_cutoff.w`. `transform` receives model-space attributes and
returns the projected vertex, so a displacement is
`return project_vertex(model, pos + offset, normal, tangent, color, uv);`.
Motion vectors rerun `transform` with the previous frame's inputs, so a
displacement should depend only on those inputs and `VIEW.elapsed`.

Both files compile inside the engine's main-pass source, so they declare no
bindings, registers, attributes or varyings of their own. A `shade` must not
read `v.object_id`; the record is `od`. The screen-space effects see the
material record's cutout, normal map and roughness, so a `discard` or a
custom normal or roughness changes only the lit color.

Both hooks can call:

- `shade_surface(v, od)`: the engine's PBR lighting.
- `project_vertex(model, pos, normal, tangent, color, uv)`: the engine's
  projection.
- `material_param(index)`: parameter `index`, 0 to 7, of the
  [Material](Material.md)'s `params`.
- `pool_sample(index, uv)`: a texture from the world's pool.
- `decode_normal_map(rg)`: a tangent-space normal from a normal-map texel.
- `shadow_factor_cascaded(world_pos, view_depth, screen_xy)`: the sun's
  shadow term.
- `environment_specular(probe_mask_all(), world_pos, reflected, roughness,
  radiance)`: the reflection environment.
- `irradiance_sample(normal)`: the diffuse environment.
- `light_distance_attenuation(dist, range)`: point light falloff.
- `VIEW`: the view block, with `vp`, `view_mat`, `elapsed`, `cam_x` /
  `cam_y` / `cam_z` and `sky_rot`.
- `LIGHTS`: the light block, with `dir[]`, `pt[]`, `num_dir`, `num_pt` and
  `ambient_intensity`.
- `SKY_DIR(d)`: a world direction in the environment map's frame.

`VertexOut` holds `position`, `world_pos`, `normal`, `tangent`, `bitangent`,
`uv`, `view_depth` and `color`.

# Parameters from the Material

Each [Material](Material.md) carries eight `params`, read with
`material_param(0)` through `material_param(7)`, so one Shader can be set up
differently by each material:

```hlsl
// material_param(0): glow strength, material_param(1): pulses per second
float4 shade(VertexOut v, GpuObjectData od)
{
    float pulse = 0.5 + 0.5 * sin(VIEW.elapsed * 6.2831 * material_param(1));
    return shade_surface(v, od) + float4(od.tint_roughness.rgb * material_param(0) * pulse, 0.0);
}
```

# More than one Shader

The first declared Shader is the world's default; a [Material](Material.md)
names another through its `shader` field. A world has at most 64 shader
buckets, and a Shader whose ground grows grass takes 2 to 4 extra.

[`InstancedProp`](InstancedProp.md), [`SkinnedMesh`](SkinnedMesh.md) and
[`VoxelWorld`](VoxelWorld.md) draws always use the world default, so the build
fails if their Material names a Shader. Planar reflections also draw with the
world default.

`cn cook` compiles both files, so a player needs no shader compiler. A file
that fails to compile fails the build with each error at its file and line.

## Parameters

- `fragment`: A string. Path to the `.hlsl` file defining `shade`. Required.
- `vertex`: A string. Path to the `.hlsl` file defining `transform`. Omit to keep the engine's own projection.
