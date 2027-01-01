<!-- Auto-generated - do not edit. -->

# IndirectLighting

Indirect (ambient) lighting: how strong the environment's ambient term is,
and whether a screen-space bounce lets nearby lit surfaces bleed color onto
one another. The `indirect_lighting` section of
[`GraphicsConfig`](GraphicsConfig.md); a field left unset takes the default
below.

The screen-space bounce is off by default; a world turns it on by setting
`technique` to `ssgi`. The graphics quality preset never turns it on, and
clamps it back to `ibl` below the high tier.

In an enclosed space, such as a room, cave or corridor, a
[`ReflectionProbe`](ReflectionProbe.md) fitted to the walls gives still scenes
their bounced light, and that of emissive surfaces, for much less GPU time.
Turn the screen-space bounce on where the lights or walls move, or for finer
color bleeding. Leave it off for open terrain, planets and top-down views,
where it costs GPU time for little or no visible gain. An interior with
neither often looks better with a lower `ambient_intensity` and a wider
[`AmbientOcclusion`](AmbientOcclusion.md) `radius`; 0.4 and 2.0 are a starting
point for a room.

## Parameters

- `technique`: A string (see [IndirectTechnique](IndirectTechnique.md)). Indirect-diffuse lighting source. `ibl` (default) uses the environment map's ambient alone. `ssgi` adds light bounced off nearby surfaces on screen, tinted by the surface it lands on, so lit surfaces bleed color onto one another; where the bounce finds a surface in the way, the environment ambient from that direction is held back, and off-screen and open-sky directions keep it. Applies live, rebuilding the passes it gates.
- `ambient_intensity`: A float. Multiplier on the indirect (ambient / IBL) lighting term. 1.0 (default) leaves the environment-derived ambient at its physical level. Raising it lifts fill light in areas the directional light cannot reach (shadowed facades, alleys) without brightening directly lit surfaces, which the sun already dominates. Scales the diffuse and specular IBL together, so reflections stay consistent with the brighter ambient. Useful for high-contrast exterior scenes where a strong sun would otherwise crush shadows to black. Clamped to `[0, 16]`. Applies live.
- `ssgi_intensity`: A float. Indirect-bounce strength. 1.0 (default) is the physical level: a surface receives the light its neighbors reflect, times its own color. Lower values weaken the bounce; 0 turns it off. Only matters when `technique` is `ssgi`. Clamped to `[0, 1]`. Applies live.
- `ssgi_max_distance`: A float. How far the indirect-light rays reach, in world units. A near-field effect, so it defaults well below the reflection reach. Only matters when `technique` is `ssgi`. Clamped to `[0.5, 100]`. Applies live.
- `ssgi_resolution`: A string (see [PassResolution](PassResolution.md)). Internal resolution of the SSGI trace. `full` (default) is native; `half` trades a little sharpness for a large performance saving; `quarter` is the cheapest. Only matters when `technique` is `ssgi`. Applies live, rebuilding the passes it gates.
- `ssgi_rays`: An integer. Hemisphere rays traced per pixel each frame. The indirect light is accumulated over frames, so more rays settle it faster after the camera reveals new surfaces or the lighting changes, at a higher cost. Only matters when `technique` is `ssgi`. Defaults to `2`. Clamped to `[1, 4]`. Applies live, rebuilding the passes it gates.
