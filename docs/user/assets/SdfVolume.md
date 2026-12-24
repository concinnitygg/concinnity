<!-- Auto-generated - do not edit. -->

# SdfVolume

A raymarched signed-distance-field volume. A user-authored HLSL field is
sphere-traced inside a world-space box, composited with the scene through
the depth buffer, and shaded with the engine's lighting.

The build compiles the field, so one that does not compile fails `cn cook`.

# The distance field

A field file defines functions, not an entry point. It holds functions,
structs and `static const` values: one that declares a constant buffer, a
texture, a buffer or a plain global, or that has an `#include`, fails the
build. A surface volume defines the shape and its material:

```hlsl
float map(float3 p, SdfParams params, float time);
SdfSurface shade(float3 p, float3 normal, SdfParams params, float time,
                 float2 frag_uv);
```

and a `volumetric` one defines the medium instead:

```hlsl
VolumeSample sampleVolume(float3 p, SdfParams params, float time);
```

`p` is a world-space point. Placing the shape at `volume_center()` lets
volumes share one field file:

```hlsl
float map(float3 p, SdfParams params, float time)
{
    return sdSphere(p - volume_center(), 0.5);
}
```

A field can call:

- `sdf_param(params, i)`: parameter `i`, 0 to 31, of the volume's `params`.
- `volume_center()`: the world-space center of the volume being drawn.
- `volume_extent()`: its half-widths.
- `sdSphere(p, r)`, `sdBox(p, b)`, `sdRoundBox(p, b, r)`, `sdTorus(p, t)`,
  `sdCapsule(p, a, b, r)` and `sdPlane(p, n, h)`: primitive distances.
- `opSmoothUnion(a, b, k)`, `opSmoothSubtraction(d1, d2, k)` and
  `opSmoothIntersection(a, b, k)`: smooth combinations.
- `sampleSceneRefracted(frag_uv, normal, strength)`: the scene behind the
  surface, for refraction.

`shade` returns an `SdfSurface`: `albedo`, `roughness`, `metallic`,
`emissive`, and `transmitted` (zero for an opaque surface). `sampleVolume`
returns a `VolumeSample`: `density`, `scattering` and `emission`.

## Parameters

- `center`: An array of 3 floats. World-space center of the bounding box. Defaults to `[0.0, 0.0, 0.0]`.
- `extent`: An array of 3 floats. XYZ half-widths of the bounding box. The raymarch is clipped to the box, so the SDF only has to be well-defined inside this region. Defaults to `[1.0, 1.0, 1.0]`.
- `fragment_shader`: A string. Distance-field source path (e.g. `"shaders/chrome_blob.hlsl"`), relative to the root of the file holding the line. The file defines `map` and `shade`, or `sampleVolume` for a volumetric volume. Defaults to `""`.
- `max_gradient`: A float. Worst-case gradient of the SDF, used to size the cone-march step. `1.0` is correct for any well-formed SDF; higher values shorten the step but stay safe. Must be > 0. Defaults to `1.0`.
- `max_steps`: An integer. Maximum cone-march steps per pixel. Clamped to `[8, 256]`. Defaults to `64`.
- `max_distance`: A float. Maximum march distance in meters. Must be ≥ 0.1. Defaults to `30.0`.
- `params`: An array of 32 floats. Generic parameter block passed to the shader as a uniform buffer; the shader interprets it however it likes. Up to 32 values. Defaults to `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`.
- `cast_shadows`: A boolean. When true, the volume casts shadows onto the surrounding scene. Disable for translucent / volumetric effects that shouldn't block light. Defaults to `false`.
- `receive_shadows`: A boolean. When true (the default), the volume is shadowed by the scene. Set to false for unlit / always-bright effects (energy fields, etc.).
- `volumetric`: A boolean. When true, the volume renders as a participating medium (clouds, smoke, fog blobs, energy fields) instead of an opaque surface. The shader must define `sampleVolume(p, params, time)` returning per-point density, scattering color, and emission instead of `map` / `shade`. Volumetrics never cast shadows (`cast_shadows` is forced off). The medium fills the whole bounding box, so don't overlap it with geometry it should render behind. Defaults to `false`.
- `visible`: A boolean. When false the volume is skipped each frame. Defaults to `true`.
