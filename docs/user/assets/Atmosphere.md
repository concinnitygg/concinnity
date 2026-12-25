<!-- Auto-generated - do not edit. -->

# Atmosphere

The air above the ground: a physically based sky that scatters sunlight into
blue overhead, white haze at the horizon and red at sunset, and that looks
right from the ground to high above it.

The air is a shell `height_km` thick around the world's [`Planet`](Planet.md),
or without one, around a sphere of `planet_radius_km` whose top is at height
0. Rayleigh, Mie and ozone coefficients are per kilometer at the ground. The
defaults are Earth's.

The sun is the first [`DirectionalLight`](DirectionalLight.md), and the light
that reaches the scene is dimmed and reddened by the air it crossed. A
[`SkyRotation`](SkyRotation.md) drives the day cycle.

The sky is drawn behind everything and lights the scene in place of an
[`EnvironmentMap`](EnvironmentMap.md). Distant surfaces fade into it, behind
any [`VolumetricFog`](VolumetricFog.md). Its `clouds` are drawn in the air.

`sky_color`, `sunset_color` and `haze_color` give the sky a look of its
own in plain colors, such as a violet sky over a warm low sun. Everything
the sky lights follows them: the sunlight, the shade, reflections, the
haze over distant surfaces and the clouds.

```json
["Atmosphere",{"sky_color":[0.17,0.09,0.6],"sunset_color":[1.0,0.6,0.2]}]
```

One per world.

## Parameters

- `height_km`: A float. Thickness of the air above the lowest ground, in kilometers. At least 1. Defaults to `100.0`.
- `planet_radius_km`: A float. Radius of the ground the air wraps, in kilometers, when the world has no `Planet`; a planet's own radius is used when it has one. At least 1. Defaults to `6360.0`.
- `sky_color`: An array of 3 floats. Linear-space color of the clear sky overhead by day, in place of `rayleigh_scattering`. A darker color is a darker sky. Earth's is `[0.175, 0.41, 1.0]`. `null` (the default) keeps `rayleigh_scattering`.
- `sunset_color`: An array of 3 floats. Linear-space color of the low sun's light, and so of the glow along the horizon at sunset and of what the sun lights then. Only its hue counts, not its brightness. A strongly colored one also deepens the midday sky and tints its horizon and the sunlight at noon. Earth's is `[1.0, 0.63, 0.19]`. `null` (the default) is Earth's under a `sky_color`, and otherwise whatever `rayleigh_scattering` leaves.
- `haze_color`: An array of 3 floats. Linear-space color of the haze: the pale band along the horizon and the glow around the sun, in place of `mie_scattering`. White is Earth's, and a brighter color is a thicker haze. `null` (the default) keeps `mie_scattering`.
- `rayleigh_scattering`: An array of 3 floats. Rayleigh (air molecule) scattering per kilometer at the ground, for red, green and blue. Defaults to `[0.005802, 0.013558, 0.0331]`.
- `rayleigh_scale_height_km`: A float. Height over which the air thins by a factor of e, in kilometers. Defaults to `8.0`.
- `mie_scattering`: An array of 3 floats. Mie (haze) scattering per kilometer at the ground. Defaults to `[0.003996, 0.003996, 0.003996]`.
- `mie_absorption`: An array of 3 floats. Mie (haze) absorption per kilometer at the ground: haze that darkens rather than brightens. Defaults to `[0.000444, 0.000444, 0.000444]`.
- `mie_scale_height_km`: A float. Height over which the haze thins by a factor of e, in kilometers. Defaults to `1.2`.
- `mie_anisotropy`: A float. How strongly haze scatters forward, in `[-0.99, 0.99]`: higher draws a tighter, brighter glow around the sun. Defaults to `0.8`.
- `ozone_absorption`: An array of 3 floats. Ozone absorption per kilometer at the center of the ozone layer. Defaults to `[0.00065, 0.001881, 0.000085]`.
- `ozone_center_km`: A float. Height of the ozone layer's densest point, in kilometers. Defaults to `25.0`.
- `ozone_width_km`: A float. Full width of the ozone layer, in kilometers: its density falls off linearly to nothing half this far above and below its center. Defaults to `30.0`.
- `ground_albedo`: An array of 3 floats. Linear-space color of the ground as seen from far above: the light it bounces back into the air. Around a [Planet](Planet.md), what the sky reflects and lights surfaces with below the horizon is the planet's own ground and sea near the camera instead. Defaults to `[0.3, 0.3, 0.3]`.
- `sun_angular_diameter_deg`: A float. Angular diameter of the sun's disc, in degrees. Clamped to `[0.05, 10]`. Defaults to `0.53`.
- `sun_disc_intensity`: A float. Brightness of the sun's disc, as a multiple of the sunlight it casts. 0 hides the disc. Defaults to `1000.0`.
- `apparent_radius_km`: A float. Radius, in kilometers, of the planet the sky is drawn over while the camera is near the ground, in place of the true one. A small planet's own sky is a flat deep blue with a pale sun at sunset, since a ray along its horizon crosses little air; drawn over an Earth-sized radius it gets a pale horizon and red sunsets. The haze over the ground keeps its true distances, and the horizon still meets the ground where it really is. At least 1. `null` (the default) draws the sky over the true radius.
- `apparent_radius_fade_km`: An array of 2 floats. Heights above the ground, in kilometers, between which the sky fades from `apparent_radius_km` to the true radius as the camera climbs, so the planet's limb seen from high up is its own. The air's heights describe it over the apparent ground and shrink in proportion with the radius, its coefficients growing to keep its optical depth. Defaults to `[1.0, 20.0]`.
- `clouds`: An array of strings. The [`Cloud`](Cloud.md) layers in the air, at most two, no two sharing heights. Each is drawn at its own heights, whatever their order here. Defaults to `[]`.
