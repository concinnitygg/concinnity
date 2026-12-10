<!-- Auto-generated - do not edit. -->

# WaterSurface

A translucent animated water surface.

A flat rectangle, positioned by `center` and sized by `extent`, moved by
waves the world's `Wind` raises. A stronger wind and a longer `fetch_meters`
build longer, taller waves; with no `Wind` the water lies almost still.
Authored `waves` add swell on top.

A surface hundreds of meters or more across is simulated as an ocean, which
can whitecap as strongly as `whitecaps` asks. Smaller water keeps a lighter
sum of waves and never whitecaps.

The water reflects and refracts the scene, and its color blends from
`shallow_color` to `deep_color` as it deepens. A [`PropBody`](PropBody.md)
with `buoyancy` floats on it. A [`PlanetSea`](PlanetSea.md) takes its look
from the surface it names.

## Parameters

- `center`: An array of 3 floats. World-space position of a rectangle's center. Defaults to `[0.0, 0.0, 0.0]`.
- `extent`: An array of 2 floats. Half-width and half-depth of a rectangle `[x, z]`, in world units. Defaults to `[10.0, 10.0]`.
- `subdivisions`: An integer. Grid subdivisions across a rectangle. Higher gives smoother waves. Clamped to [8, 255]. Defaults to `64`.
- `fetch_meters`: A float. The open water the wind blows across, in meters: how large a sea it can build. A pond is tens of meters, a lake one to a few thousand, an open sea a hundred thousand or more. At least 1. Defaults to `1000.0`.
- `wind_response`: A float. How strongly the wind moves this surface, at least 0. 0 is sheltered water the wind never touches, 1 the full wind; above 1 exaggerates it. Defaults to `1.0`.
- `density`: A float. The water's density, in kilograms per cubic meter, at least 1: how strongly it buoys what floats in it. Seawater by default; fresh water is 1000.
- `depth_meters`: A float. How deep a rectangle's water is, in meters below its rest, at least 0: anything lower is out of the water, so a cave under a pond stays dry. Defaults to `10.0`.
- `waves`: An array of [WaterWave](WaterWave.md) objects. Extra swell rolling over the wind's waves, up to 4. None by default, and none on a planet's sea.
- `deep_color`: An array of 3 floats. Linear-space RGB reflectance of deep water's body, each channel in [0, 1]: the share of the light reaching the surface that a deep column scatters back out. Values outside [0, 1] are clamped. Unset, it is clear open ocean's, which reads dark navy under the sky's reflection. Defaults to `[0.002, 0.008, 0.03]`.
- `shallow_color`: An array of 3 floats. Linear-space RGB reflectance of shallow water's body near the shore, each channel in [0, 1]. The seabed seen through the shallows is filtered by it too. Values outside [0, 1] are clamped. Defaults to `[0.2, 0.5, 0.55]`.
- `depth_falloff_meters`: A float. Depth over which the reflectance blends from shallow to deep, in meters. Defaults to `4.0`.
- `foam_width_meters`: A float. Width of the shoreline foam band, in meters. Defaults to `0.3`.
- `foam_intensity`: A float. Strength of the shoreline foam, in [0, 1]. Defaults to `0.8`.
- `whitecaps`: A float. Strength of the foam on a simulated ocean's breaking crests, in [0, 1]. 0 is none; smaller water never whitecaps. Values outside [0, 1] are clamped. Defaults to `0.0`.
- `spray`: A string. The particle emitter that throws spray where floating bodies plunge into the water, leave it, or plow through it fast, a burst at a time from where they meet the surface. None throws no spray.
- `fresnel_power`: A float. Sharpness of the grazing-angle reflection. Higher confines reflections to steeper viewing angles. Defaults to `5.0`.
- `roughness`: A float. Surface roughness in [0, 1]. Higher gives blurrier reflections, and pushes a mirrored reflection further off its line with each wave: a near-mirror surface keeps its reflection almost still. Defaults to `0.05`.
- `refraction_strength`: A float. How strongly the surface bends the view of what's beneath it. Defaults to `0.15`.
- `visible`: A boolean. When false the surface is skipped each frame. Defaults to `true`.
