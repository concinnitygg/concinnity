<!-- Auto-generated - do not edit. -->

# EnvironmentMap

A baked lighting environment built from an equirectangular source or a
built-in generator. It provides the scene's image-based lighting and, unless
`background` is `false`, the sky behind it.

Sources are a Radiance `.hdr`, or a panorama-sphere `.glb` / `.gltf`. A
`.glb` panorama has no real dynamic range, so it lights softly; raise
[`IndirectLighting`](IndirectLighting.md)'s `ambient_intensity` to lift it.

The `sky` generator makes a procedural blue sky and `stars` a night sky,
which wants a `prefilter_face_size` of 1024.

`prefilter_face_size` sets both reflection detail and sky sharpness.

A world uses one map; extra declarations are ignored.

## Parameters

- `source`: A string. Path to the source equirectangular panorama -- a Radiance `.hdr`, or a panorama-sphere `.glb` / `.gltf` -- relative to the root of the file holding the line. Mutually exclusive with `generator`. Defaults to `""`.
- `generator`: A string. Built-in source name, `sky` or `stars`. Mutually exclusive with `source`. Defaults to `""`.
- `prefilter_face_size`: An integer. Face size of the reflection/sky cubemap, in pixels. Higher is sharper but larger. Defaults to `512`.
- `irradiance_face_size`: An integer. Face size of the diffuse ambient cubemap, in pixels. Defaults to `8`.
- `prefilter_samples`: An integer. Number of samples used to filter each reflection texel. Higher reduces noise at the cost of build time. Defaults to `1024`.
- `prefilter_clamp`: A float. Upper bound on how bright a single source texel may count while building the glossy reflection mips. A clear-sky HDR holds a few sun or sky texels thousands of times brighter than their surroundings; left unbounded they survive into the small (coarse) reflection mips as lone hot texels and smear across glossy floors as hard bright squares. This caps each sampled texel so that energy spreads smoothly across the reflection instead. It affects reflections only, never the on-screen sky. Set to `0` to disable (no cap); lower values clamp harder. Defaults to `12.0`.
- `background`: A boolean. Draw the map as the background behind all geometry. `false` lights the world with the map but leaves the background to `clear_color`. Defaults to `true`.
