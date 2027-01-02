# 12. Rendering techniques

This section specifies the techniques the renderer implements. Unless noted, a
technique is available on all three backends.

## 12.1 Depth convention

All depth is **reversed-Z**: near maps to 1, far to 0, depth clears to 0, a
depth write tests _greater_, and a read-only or shadow-compare test is _greater
or equal_. Depth targets are 32-bit float (D32F), except the far shadow map,
which is 16-bit unorm (D16); the Hi-Z pyramid is R32F.

The camera, the G-buffer pre-pass, reflection-probe faces, and planar mirrors
share one **infinite** perspective projection; there is no far clip plane.
Mirrors add an oblique near plane. Shadow views (cascades, spot slices, the far
view) keep finite reversed projections fitted to their range.
`Camera3D.view_distance`, when set, culls whole objects beyond it and caps shadow
distance; unset, view distance is unlimited. Every consumer that reconstructs
position from depth, including the upscaler SDKs, reads the mapping from one
shared definition.

## 12.2 Geometry and GPU-driven drawing

**Shared geometry.** Static geometry lives in shared vertex and index buffers;
each draw record names its slices, model matrix, material, and bindless texture
slots. Indices are narrowed to 16 bits where they fit.

**Bindless.** Textures are reached through one bindless pool and per-object data
through a structured record buffer, so the main pass binds nothing per draw.

**GPU culling.** One compute thread per draw record tests the view frustum, the
optional cull distance, and the previous frame's Hi-Z pyramid, then emits a real
indirect draw or one with zero instances. Draws are routed into per-shader
buckets, one per world shader plus the engine's own. Variants: early, late
(re-tests only Hi-Z candidates), and shadow (per cascade, spot slice or the far
view, no Hi-Z; see [section 12.6](#126-shadows) for what each keeps). A record flagged
shadow-only (a planet tile kept past the horizon for its shadow) is skipped by
the camera's cull and kept by the shadow cull.

**Hi-Z.** A max-reduction depth pyramid (each texel keeps the farthest depth)
with up to 11 mips. The cull samples every texel of the clamped mip across a
footprint of up to 16 texels.

**Model history.** Previous-frame model matrices for motion vectors are copied on
the GPU into a history ring at the end of the pre-pass. A record whose occupant
changed is flagged as having no history and uses its current matrix.

**Instancing.** Instanced props append their instances to the cull records as an
instance tail and are culled per instance.

**Level of detail.** Alternate LODs are QEM-decimated index lists sharing LOD 0's
vertices. Selection is by camera distance, per draw and per instance, chosen
consistently across all passes that draw the object. Skinned meshes carry LOD
alternates too; having no static bounds, they measure distance from their
placement.

## 12.3 Materials and surface shading

Shading is forward, using a metallic-roughness PBR model:

- **Specular:** GGX distribution, Smith geometry with Schlick-GGX
  (`k = (r + 1)^2 / 8`), Schlick Fresnel with `F0 = lerp(0.04, albedo, metallic)`.
- **Diffuse:** Lambert.
- **Multiple scattering:** energy compensation `1 + F0 * (1 / Ess - 1)`.
- **Specular anti-aliasing:** normal-map variance widens roughness.
- **Environment BRDF:** an analytic fit, with no lookup texture.

Materials reference albedo, normal, and other maps through the bindless pool, and
may be grouped by `MaterialPalette`. A world `Shader` replaces or wraps the
surface function ([section 13.3](shaders.md#133-world-shaders)).

## 12.4 Lights

| Type              | Model                                                                                                                         | Shadows                |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------- | ---------------------- |
| Directional       | Up to 4.                                                                                                                      | First light, cascaded  |
| Point             | Inverse-square falloff, windowed to zero at its range by `1 - (d/r)^4`.                                                       | None                   |
| Spot              | Point falloff within an inner/outer cone with a squared fade.                                                                 | Optional, up to 16     |
| Rectangular area  | Linearly transformed cosines (64x64 table), quad clipped to the horizon, optional two-sided, range-windowed. Up to 64.        | None                   |

Up to 1024 local lights. Ambient light comes from image-based lighting ([12.5](#125-image-based-lighting)) or,
without it, a small constant, scaled by the world's ambient intensity.

**Clustered light culling.** A compute pass bins local lights into a 16 x 9 x 24
froxel grid (screen tiles by exponential depth slices), testing each light's
bounding sphere against each cluster's box. Each cluster holds up to 63 light
indices, two 256-bit reflection-probe masks (influence and nearest) and a
4096-bit decal mask, with a summary of which of its words are not zero. The
main, reflection, and transparent passes read the clusters; probe-face
re-renders iterate all lights instead, and a mirror re-render bins a grid of its
own.

## 12.5 Image-based lighting

An `EnvironmentMap` is baked at cook time from an equirectangular HDR image or a
procedural generator (gradient sky, star field) into:

- an irradiance cube (32 x 32 per face), by a uniform-grid integral;
- a prefiltered GGX radiance cube (512 x 512, 5 mips), by Hammersley importance
  sampling.

Specular lookups select a mip from roughness. Ambient occlusion multiplies only
the indirect term. When screen-space or ray-traced reflections are active, the
probe and environment specular is faded for glossy dielectrics to avoid counting
reflections twice; metals keep theirs.

## 12.6 Shadows

**Cascaded shadow maps** for the first directional light:

- Up to 4 cascades over `Shadows.distance`, split by a log/linear blend
  (lambda 0.85), so the first cascade stays small as the reach grows. The quality
  tier scales the reach (Low 50%, Medium 75%, High and Ultra 100%).
- Each cascade is fitted to a bounding sphere (rotation-invariant), snapped to
  the texel grid, and rendered into a depth array with a reversed orthographic
  projection.
- **Casters:** a cascade re-rendered every frame keeps only the casters that lie
  across the light from what that frame's views (the camera, the prop
  reflection probe's cube, the planar mirrors) see of its depth band, padded by
  the filter's footprint; one the schedule keeps across frames keeps every
  caster its light box reaches. Grass blades cast into every cascade sampled
  within 24 m of the camera, from one placement per frame.
- **Update schedule** (`ShadowUpdate`): _hybrid_ re-renders the first cascade
  every frame, and on the frame a caster moves, animates, appears or vanishes,
  every cascade it can cast a shadow in onto something that cascade's views
  see, so moving casters never leave their shadow behind; it rotates through
  the rest one per frame. What the camera sees there is measured from the
  frame's depth: each frame reduces it into the light-space bounds of the
  surfaces in every cascade's depth band, read back a few frames later without
  waiting and padded by how far the camera moved and turned since. Against
  those, a moved caster's shadow is followed all the way to the far end of the
  cascade, so a caster high in the air redraws the cascade its shadow lands in.
  Without a recent measurement (the first frames, after a cut, a wide turn or a
  resize) the camera's whole view of the band stands in, with the shadow of
  something the caster's height on the ground. _Every frame_ re-renders all of
  them and measures nothing. Every cascade is rendered before it is first
  sampled.
- **Filtering:** 5 x 5 PCF with per-pixel rotation, and a cross-fade into the next
  cascade over the last 15% of each range. A point the depth assigns to a kept
  cascade whose box no longer reaches it takes the next cascade that holds it.
  The last cascade fades over the last 15% of the reach into the far shadow, or
  to fully lit without one, instead of ending at a line.
- **Bias:** the receiver's compare reference is offset by a world-size margin of
  two shadow texels, so the offset grows with each cascade; the caster side uses a
  slope-scaled bias only, which is portable across APIs.

**Far shadow** (`Shadows.far_distance`, 0 for none): one coarse 16-bit map
reaching past the cascades, so hills and other large casters still shadow
distant ground. On a planet it centers on the ground under the camera until the
nearest ground the camera sees lies past half its coverage, then moves out over
that ground, with room for the camera to drift before a redraw and never so far
that the ground the cascades shade leaves the fade. A camera near the ground
keeps it whichever way it looks, and one high above still finds it on the
ground in view, up to about 1.1 times its reach looking level; elsewhere it
centers on the camera. A planet's horizon keeps the casters it can take. It
holds the terrain and casters whose bounds span at least two of its texels,
snaps its center to its texel grid, and redraws no more often than the quality
tier allows (every 2 to 8 frames): when that center strays 5% of the reach from
where it was drawn, the light turns, a large caster in view moves, appears or
vanishes, or a second passes. A frame that keeps it has no far pass. Sampled
with a 3 x 3 rotated filter, fading out over the last 15% of its reach. The map
is built beside the cascades on every tier, so the reach applies live.

**Spot shadows.** Up to 16 shadowed spots, one slice each in a depth array. Each
slice is a perspective frustum covering the full cone. Slices are culled on the
GPU like cascades and refresh with the same prime-then-rotate schedule. Sampled
with 3 x 3 rotated PCF.

**Other casters.** Raymarched SDF volumes cast into the cascades through a
depth-only variant. Ray-traced reflections may trace a sun shadow ray per hit.

Point and area lights do not cast shadows.

## 12.7 Ambient occlusion and global illumination

**Ambient occlusion** is GTAO in three steps: a 16-bit copy of the pre-pass
linear depth, a horizon-search kernel, and a depth-aware blur built from 2 x 2
gathers. The result is an 8-bit term at render resolution.

**Screen-space global illumination** is off by default; a world opts in with
`indirect_lighting.technique = ssgi`:

1. Build a min/max linear-depth pyramid.
2. Trace 1 to 4 cosine-weighted hemisphere rays per pixel (default 1) through
   the pyramid. Misses contribute nothing; image-based lighting covers off-screen
   light.
3. Accumulate inside the trace pass into ping-pong history reprojected by motion,
   storing the history length in alpha.
4. Upsample with depth awareness, denoise, and add over the scene before fog.

Resolution is configurable. Below the High tier the quality ceiling clamps the
setting to image-based lighting only.

## 12.8 Sky and environment

The sky is drawn as one fullscreen triangle at the far plane, depth-tested
inclusively without writing, so it lands only where no surface did. It samples
the environment's prefiltered cube at mip 0 along each pixel's view ray. It is
drawn last inside each pass that renders the opaque scene (main, reflection-probe
faces, planar mirrors); under two-pass occlusion, the late pass draws over it. The
pre-pass draws the sky's camera-rotation motion and reports it to screen-space
passes as depth 0, roughness 1.

`EnvironmentMap.background` chooses whether the environment is drawn as the
background. **Sky rotation** turns the celestial sphere about an axis at a
configured rate, rotating the visible sky, all image-based lighting, the
directional lights, and props parented to the sky together. The star-field
generator produces point stars bright enough to bloom.

## 12.9 Reflections

**Screen-space reflections.** A linear march (up to 48 steps) over the pre-pass
depth with a 5-step binary refinement and edge fade, skipped above roughness 0.6.
Misses fall back to the cluster's reflection probes, then the sky.

**Ray-traced reflections.** Inline ray queries against the scene's acceleration
structure, with texture-sampled hits through the bindless pool, at full, half, or
quarter resolution with a depth- and normal-aware upsample. Misses fall back to
probes, then the sky. Requires a ray-tracing-capable GPU and the Ultra tier, and
takes precedence over SSR.

**Reflection composite.** Either resolve feeds a roughness-scaled blur cone (up
to 17 taps) at reduced resolution, then a full-resolution blend of sharp and
blurred results over the scene.

**Reflection probes.** Captured into one cube array with a per-probe record
buffer, grown to the placement count. Box-parallax projection; overlapping probes
blend with weights normalized to one. Probes bake in place, staggered: one face
rendered and one prefilter mip convolved per frame. A probe's capture distance
is unlimited unless set. Each capture draws its own sun shadow cascades around
the probe with its first face, out to the shadow distance and from the casters
its faces draw, and frees them when it finishes, so a bake does not depend on
where the camera is.

A declared probe that gives soft light makes the bake capture every probe three
times. An automatic one never does: its box follows voxels, not walls. The first
capture takes no indirect light: no sky or flat ambient and no reflections, only
the lights, glowing surfaces and the visible sky. Each later one reads the cubes
as they stand when it starts, both for reflections and for soft light, which is
the cube's last mip, and so adds a bounce; probes later in the order read the
earlier ones' new cubes. The sky fills in where no such probe reaches. These
captures leave `ambient_intensity` out, and the view that reads them applies it
once, so it does not compound with each bounce. If such a bake fails, its probes
are dropped. A later capture overwrites its probe's cube in place, so
reflections brighten in steps while the bake runs. A world whose probes give no
soft light, as under a sky that turns, captures each once, lit by the sky.

Once the last capture is in, the main pass takes its soft light from those
probes too, fading in over a second's worth of frames: a surface reads the last
mip where its normal leaves the probe's box. For a surface on or outside the
box, a point one blend margin out along the normal decides, which keeps the two
sides of a thin wall on the rooms they face: the weight is whole where that
point is inside and fades to nothing one margin past the box. Going into the box
that weight blends to whole, which it reaches a tenth of a margin in. The sky's
soft light fills what the probes leave. Ambient occlusion and
`ambient_intensity` apply to the probes' light as to the sky's. Grass and
raymarched surfaces take the probes' light too, and so does what a traced ray
hits, which weighs every probe, since a point off screen has no cluster. What a
traced ray hits and a raymarched surface also reflect the probes. A custom
shader's `irradiance_sample` reads the sky's alone.

**Planar reflections.** Each distinct reflector plane (up to 4, budgeted by
tier) re-renders the scene from the mirrored camera with an oblique projection,
cropped to the screen rectangle its reflectors cover. A plane off screen renders
nothing, and each plane bins lights over its own view. Reflectors past the budget
fall back to probes.

## 12.10 Atmosphere and fog

Volumetric fog uses a froxel volume (80 x 45 x 64, 16-bit float): a compute pass
evaluates per-slice density with height falloff, a sun shadow-cascade lookup,
and a Henyey-Greenstein phase function, accumulating in-scattered light and
transmittance. A fullscreen pass applies it by trilinear sampling at each pixel's
screen position and view depth. Parameters: density, height falloff, reference
height, maximum distance, anisotropy, ambient.

## 12.11 Transparency, glass, and water

Translucent surfaces render after the reflection resolve and before temporal
resolve, in one list sorted back to front by camera distance with straight alpha
blending. There is no order-independent transparency. Producers:

- **Glass panes:** world-space quads with refraction and Fresnel reflection, and a
  ray-traced variant.
- **See-through glass meshes:** ray-traced only; drawn opaque without ray tracing.
- **Water:** a tessellated grid displaced by up to 4 summed Gerstner waves with
  analytic normals. Shading layers refraction of the scene, depth-based tint, shore
  foam, reflection (planar mirror, else a ray, else probes, else the sky), a GGX sun
  highlight, and Schlick Fresnel.

Every translucent producer writes the reactive mask ([12.13](#1213-anti-aliasing-and-temporal-stability)).

## 12.12 Decals, particles, lines, and volumes

**Decals.** Box decals are shaded in the main pass. A world holds any number of
them, in a loose octree over their bounding spheres. Each frame the CPU walks the
nodes the camera sees, and then those each planar mirror sees, for the decals
that view stamps, so the cost follows what is in sight. The light cull bins the
view's boxes into its cluster grid, first against the bounds of each thread
group's clusters and then against each cluster, and a fragment tests the decals of
its cluster: inside a box, the decal's image, projected along the box's up axis
and fading toward its top and bottom faces, replaces the surface's base color
before lighting. A decal is therefore lit, shadowed and occluded as its surface
is, and the passes that read the lit scene (SSGI, reflections, TAA) see it as
part of that surface. Mirror re-renders bin their own grid and show them.

Limits: decals change base color only, not the normal, roughness or metallic
value, so one on a metallic surface only tints its reflections and looks faint.
They land on what the main shading model draws: grass blades, raymarched SDF
volumes, water and glass take none, and neither do reflection-probe captures. A
view stamps at most 4096: when it sees more, the ones that look smallest are
left out. The last 512 of those places fade by rank, so from the 3585th largest
decal on they are partly faded even in a view that is not full. A decal also
fades as its radius shrinks from one pixel to half of one, and is left out below
that. Both change gradually while the camera walks, runs or turns slowly, so
decals do not pop then; in a view past the limit, a very fast turn can still
make some pop. WebGPU draws no decals.

**Particles.** One persistent GPU pool per emitter (up to 256 emitters, up to
65,536 slots each). A compute pass ages and integrates live particles, then spawns
into a run of slots named by a CPU-side ring: a slot is reused only once its
previous occupant is certainly dead, otherwise the spawn is dropped. Each spawn
uses a deterministic seed from the frame index and emitter, so particle output is
reproducible across launches. Particles draw as instanced camera-facing billboards
that depth-test against the scene, alpha blend, and write the reactive mask.

**Lines.** World-space lines are expanded on the CPU into camera-facing ribbons,
antialiased in the fragment, and depth-tested against the resolved scene so
occluded segments are hidden.

**Raymarched SDF volumes.** An `SdfVolume`'s authored field is sphere-traced
inside its world-space box by rasterizing the box's back faces. Variants: _surface_
(writes color and conservative depth), _volumetric_ (blended participating
medium), _shadow_ (depth-only caster), and a pre-pass contribution that writes
depth, normal, and camera motion for the screen-space passes.

**Voxel worlds.** Chunks are generated deterministically from a seed and meshed
with hidden-face removal. They stream in a sliding window around the camera:
full meshes within the near radius, coarse low-polygon impostor meshes in the far
band, with hysteresis at the boundary.

**Terrain.** A `Terrain` cooks into one height grid, from generated noise or a
heightmap texture. The renderer meshes it into culled chunks, the physics
heightfield collides with it, and the grass kernel roots its blades on it, all
on the same two triangles per cell, so the three surfaces agree exactly.

## 12.13 Anti-aliasing and temporal stability

| Mode | Technique                                                                                                                 |
| ---- | ------------------------------------------------------------------------------------------------------------------------- |
| Off  | No anti-aliasing.                                                                                                         |
| FXAA | Applied in the composite (skipped on HDR output). Default.                                                                |
| TAA  | Temporal accumulation, optionally followed by FXAA.                                                                       |
| MSAA | The HDR target is 4x multisampled unless TAA or temporal upscaling is active, in which case it is single-sampled.         |

**Jitter.** A 16-frame Halton(2,3) sequence in plus or minus half a render pixel,
shared by TAA and every upscaler.

**TAA.** History weight 0.9, variance clipping in YCoCg toward the box center,
non-finite values scrubbed, history ignored until valid, and history weight
reduced where the reactive mask is set.

**Reactive mask.** An 8-bit render-resolution mask (capped at 0.9) written by
particles, glass, and water, read by TAA and by upscalers that accept one. It
exists only when both a writer and a reader are active.

**History reset.** At most one reset per frame invalidates every temporal history
(TAA, SSGI, motion history, Hi-Z, upscalers). Sources: explicit camera cuts
(camera-track legs, behavior transforms, the API), scene switches,
live quality changes, and a fallback heuristic on unexpectedly large camera
motion.

## 12.14 Temporal upscaling

When enabled, upscaling replaces TAA and runs after the transparent pass. The
scene renders at a fraction of output resolution:

| Quality           | Render scale |
| ----------------- | ------------ |
| Quality           | 2/3          |
| Balanced          | 0.587        |
| Performance       | 1/2          |
| Ultra Performance | 1/3          |

| Backend    | Upscalers                                                                 |
| ---------- | ------------------------------------------------------------------------- |
| Metal      | MetalFX temporal.                                                         |
| DirectX 12 | NVIDIA DLSS (super resolution), Intel XeSS, AMD FSR 3.                    |
| Vulkan     | NVIDIA DLSS (super resolution), Intel XeSS, AMD FSR 3.                    |

**Selection.** `Auto` tries DLSS, then XeSS, then FSR 3, then native-resolution
rendering. An explicit choice is tried first. An upscaler that fails to create is
remembered and not retried on later rebuilds.

**Inputs.** Render-resolution color, the pre-pass depth (with the reversed-Z
mapping), motion vectors, jitter, and the reactive mask where the SDK accepts it.

**DLSS.** Integrated through NVIDIA Streamline, on machines with an NVIDIA GPU.
Presets `Default`, `K`, `L`,
and `M` are a persisted setting and a launch option; a preset the installed
library does not support recreates the feature with `Default`. DLSS runs its own
auto-exposure, so the engine's exposure is applied after the upscale. Ray
Reconstruction and frame generation are not supported.

## 12.15 Post-processing

**Auto-exposure.** A compute pass builds a 256-bin log-luminance histogram over
the undecorated scene; a second pass reduces it to a weighted average. The mean
counts only pixels within 10 EV of the brightest 0.1%, narrowing to 4 EV as the
share of the frame in that range falls from 60% to 25%, so a small lit subject
against the dark is metered by its lit side. A CPU readback feeds an exponential
moving average toward middle gray, clamped between minimum and maximum EV at a
configured adaptation speed.

**Bloom.** A threshold-and-knee prefilter into a half-resolution level, then 4 to
6 levels of 13-tap downsampling and additive tent upsampling. The prefilter's
downsample weights five overlapping 2 x 2 groups of its 13 taps by
`1 / (1 + L)`, with `L` the group's exposed luminance (Karis average), so a
single bright pixel does not dominate the chain. The chain is sized from output
resolution.

**Color grade.** The `ColorGrade` section's saturation, contrast and warmth,
applied to the exposed scene plus bloom in linear light ahead of the tonemap, so
SDR and HDR output take the same grade. Warmth is a pair of opposite red and
blue gains scaled to keep white's luminance; saturation scales each color's
distance from its luminance; contrast is a power on each channel's ratio to
middle gray (0.18). The neutral grade is skipped.

**Composite (SDR).** Exposure times scene plus bloom, the color grade, ACES
filmic tonemapping, gamma encode, FXAA, a 3D color-grading LUT blended by
strength, vignette, scene fade, then the UI overlay.

**HDR display output.** When the world asks for it and the display reports
extended dynamic range, the composite skips tonemapping, gamma, FXAA, and the
LUT, keeps the color grade, and presents either scRGB / extended-linear on a
16-bit float swapchain or PQ (ST 2084). SDR content is placed at a paper white
of 203 nits for PQ and 80 nits for scRGB.

## 12.16 Ray tracing

The acceleration structure has one bottom-level structure over static geometry,
per-frame bottom-level structures for skinned meshes (refit each frame with a
periodic staggered rebuild), and a top-level structure. A CPU-side manager decides
each frame whether to refresh static geometry, re-skin, rebuild the top level, or
keep the live one; all backends share that bookkeeping. Structures and scratch
memory live in rings: one indexed by frame in flight, and one that advances only
when a rebuild is published, so a structure still being traced is never
overwritten. Consumers: reflections, glass panes and meshes, and water. Dynamic
geometry update policy is a launch option.

## 12.17 Quality tiers

At first launch the GPU is classified into a tier:

| Tier          | Classification                                                                  |
| ------------- | ------------------------------------------------------------------------------- |
| Integrated    | Any non-Apple integrated GPU.                                                   |
| Entry         | Discrete under 6 GB; Apple M1 family.                                           |
| Mid           | Discrete 6 to 12 GB; Apple M2 family.                                           |
| High          | Discrete 12 GB or more; Apple M3 family and newer.                              |
| Unknown       | A discrete GPU that does not report memory.                                     |

The quality preset is `Auto`, `Low`, `Medium`, `High`, `Ultra`, or `Custom`.
`Auto` maps Integrated to Low, Entry and Unknown to Medium, Mid to High, and High
to Ultra, re-resolving each launch. A named preset is a fixed ceiling. Changing
a setting the preset governs by hand switches the preset to `Custom`, which keeps
the ceiling of the preset it left, so only the changed setting moves: the preset
is the only setting that changes others. Every tier below Ultra, named or reached
through `Auto`, turns temporal upscaling on for an output larger than 2560x1440
where neither the world nor the user chose, at the tier's minimum upscale
quality.

**The preset is a ceiling, never a floor.** It only lowers what the world
authored. The settings assets default to the look capable hardware runs (TAA,
ambient occlusion, reflections, 4096-texel every-frame shadows, 16x
anisotropy), except SSGI, which runs only where the world or the user turns it
on, so a world that authors none of them is settled entirely by the preset; a
world that wants a cheaper look turns effects off itself, which no ceiling can
undo. Explicit per-setting user choices win over the preset.

The ceiling caps: anti-aliasing mode, ambient occlusion, SSR, ray-traced
reflections and shadows, SSGI and its resolution and ray count, auto-exposure,
minimum upscale quality, reflection-blur and ray-tracing resolution, shadow map
size (1024 / 2048 / 4096 / uncapped), the far shadow map's size and fewest frames
between redraws (1024 every 8 / 2048 every 4 / 2048 every 2 / 2048 every 2),
every-frame shadow updates (Ultra only),
anisotropy (4 / 8 / 16), cascade count (2 / 3 / 4 / 4), the planar reflection
budget, and far grass density (0.1 / 0.25 blades per pixel on Low / Medium,
uncapped above). It also scales the authored shadow reach (50% / 75% / 100% /
100%) rather than capping it.

## 12.18 Text, sprites, and UI rendering

UI renders in one alpha-blended quad pass inside the composite, after tonemapping.
A per-vertex mode selects an SDF glyph from a font atlas (edges reconstructed with
screen-space derivatives), a textured sprite, or a solid rounded box with optional
border. See [section 20](user-interface.md).

## 12.19 Debug views and show flags

| View mode  | Shows                              |
| ---------- | ---------------------------------- |
| Lit        | The final image.                   |
| Unlit      | Albedo without lighting.           |
| Wireframe  | Geometry edges, no sky.            |
| Normals    | Pre-pass normals.                  |
| Roughness  | Pre-pass roughness.                |
| Occlusion  | The ambient occlusion term.        |
| Depth      | Linearized depth.                  |
| Motion     | Motion vectors.                    |
| Reactive   | The reactive mask.                 |

Show flags (shadows, fog, bloom, SSGI, reflections, lines, reactive) switch
passes off without freeing their resources, so toggling is immediate.
