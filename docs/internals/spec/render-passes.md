# Appendix A: render pass catalog

Each pass has a stable integer identity that is also its per-pass GPU timing slot.
_Timing-only_ identities time work recorded inside another graph node.

| #   | Pass                   | Kind        | Purpose                                                                                                     |
| --- | ---------------------- | ----------- | ----------------------------------------------------------------------------------------------------------- |
| 0   | `cull`                 | compute     | GPU frustum and Hi-Z cull; writes indirect draw arguments and, under two-pass occlusion, per-object status. |
| 1   | `shadow`               | render      | Directional shadow cascades.                                                                                |
| 2   | `ssao_depth`           | timing only | 16-bit linear-depth copy for ambient occlusion, inside the SSAO node.                                       |
| 3   | `ssao_kernel`          | timing only | GTAO horizon search, inside the SSAO node.                                                                  |
| 4   | `ssao_blur`            | render      | Depth-aware blur; the graph node for the whole SSAO bundle.                                                 |
| 5   | `main`                 | render      | Lit forward pass; writes HDR color and depth, then draws the sky.                                           |
| 6   | `auto_exposure`        | compute     | Luminance histogram and reduction over the undecorated scene.                                               |
| 9   | `fog`                  | render      | Fullscreen application of the froxel volume.                                                                |
| 10  | `particles_sim`        | compute     | Particle aging, integration, and ring spawns. Async-eligible.                                                |
| 11  | `particles_draw`       | render      | Billboard particles blended into the HDR target.                                                            |
| 12  | `ssr_resolve`          | render      | Screen-space reflection march and composite.                                                                |
| 13  | `taa_resolve`          | render      | Temporal accumulation.                                                                                      |
| 14  | `bloom`                | render      | Prefilter, downsample, and upsample chain.                                                                  |
| 15  | `composite`            | render      | Tonemap or HDR encode, grade, overlay UI, present.                                                          |
| 16  | `fog_froxel`           | compute     | Froxel scattering and transmittance volume.                                                                 |
| 17  | `upscale`              | compute     | Temporal upscaling from render to output resolution. Replaces TAA.                                         |
| 18  | `transparent`          | render      | Back-to-front glass and water, after reflections and before temporal resolve.                              |
| 19  | `raymarch`             | render      | Sphere-traced SDF volumes; writes color and depth.                                                          |
| 20  | `hiz_early`            | compute     | Mid-frame Hi-Z rebuild from the early pass's depth.                                                         |
| 21  | `cull_late`            | compute     | Late re-test of the objects the early cull found occluded.                                                  |
| 22  | `main_late`            | render      | Late draw of the disoccluded survivors.                                                                     |
| 23  | `ssgi`                 | render      | Screen-space GI: Hi-Z trace with in-trace temporal accumulation, then upsample and composite.               |
| 24  | `rt_reflections`       | render      | Ray-traced reflections. Takes precedence over SSR.                                                          |
| 25  | `gbuffer_prepass`      | render      | Normal, linear depth, roughness, and motion MRT plus depth; copies model history.                           |
| 26  | `reflection_composite` | timing only | Roughness-aware blur and composite at the tail of the reflection pass.                                      |
| 27  | `light_cull`           | compute     | Clustered light, probe and decal binning.                                                                     |
| 28  | `spot_shadow`          | render      | GPU-culled depth render of each shadowed spot cone into its array slice.                                    |
| 29  | `lines`                | render      | Depth-tested world-space line ribbons.                                                                      |
| 30  | `hiz_final`            | compute     | Terminal Hi-Z build from the frame's final depth, for the next frame's cull.                                |
| 31  | `planar_reflection`    | render      | Mirrored, cropped re-render of the scene per reflector plane.                                               |
| 32  | `sky`                  | timing only | The sky draw at the tail of the main pass (separately timed on DirectX 12 and Vulkan).                      |
