<!-- Auto-generated - do not edit. -->

# Planet

A whole world to stand on: a sphere of ground around `center`, raised into
hills and continents and sunk into ocean basins, rendered with `material`,
and pulling every body toward its center.

The ground is generated from `seed`: hills up to `amplitude` meters above
the radius, the broadest about `feature_size` meters across, with `octaves`
layers of finer detail. [`PlanetGround`](PlanetGround.md) entries sculpt it.

With a `land_share` under 1, `radius` becomes sea level: continents about
`continent_size` meters across cover `land_share` of the surface, ocean
basins sink up to `ocean_depth` meters below it, and beaches `beach_width`
meters wide line the coasts. Its `sea` fills the basins with water.

Gravity points at the center at `gravity` meters per second squared, so a
first-person camera with a [`RigidBody`](RigidBody.md) walks all the way
around. A world has at most one planet.

The ground takes the look of `material`, overlaid in order by up to 4
`covers` where each one's rule holds, such as sand along the coasts or rock
on cliffs.

Places are named by latitude and longitude in degrees. Latitude 0, longitude
0 is straight up from the center, north lies toward `-Z`, and longitude
grows toward `+X`.

A planet extends the default sun shadow reach to suit open ground. A field
the world's [`GraphicsConfig`](GraphicsConfig.md) sets overrides it.

## Parameters

- `center`: An array of 3 floats. World-space center. The default puts the top of a planet of the default radius at the origin.
- `radius`: A float. Radius of sea level, or of the lowest ground on a planet that is all land, in meters. At least 100. Defaults to `50000.0`.
- `amplitude`: A float. Highest hilltop above `radius`, in meters. An `amplitude` of 0 gives a smooth sphere. Defaults to `40.0`.
- `feature_size`: A float. Width of the broadest hills, in meters. Defaults to `2000.0`.
- `octaves`: An integer. Layers of ever finer detail on the hills. Clamped to [1, 16]. Defaults to `8`.
- `seed`: An integer. Shapes the ground: each seed gives a different planet. Defaults to `0`.
- `land_share`: A float. Share of the surface that is land, in [0, 1]; the rest lies under sea level. 1 makes the whole planet land. Defaults to `1.0`.
- `continent_size`: A float. Width of the broadest continents and oceans, in meters. At least 100. Defaults to `20000.0`.
- `ocean_depth`: A float. Deepest the sea floor lies below sea level, in meters. Defaults to `60.0`.
- `beach_width`: A float. Width of the gentle rise from the waterline to where the hills begin, in meters. At least 1. Defaults to `60.0`.
- `sea`: A [PlanetSea](PlanetSea.md) object. The [`PlanetSea`](PlanetSea.md) that floods the low ground. None leaves it dry.
- `material`: A string. The [Material](Material.md) the ground renders with. Optional.
- `covers`: An array of [GroundCover](GroundCover.md) objects. Looks laid over `material` in order, each where its rule holds. At most 4; later ones are dropped. Defaults to `[]`.
- `gravity`: A float. Pull toward the center, in meters per second squared. Defaults to `20.0`.
- `air_scale_height`: A float. How quickly the air thins with height, in meters: the height over `radius` it thins by a factor of `e` over. It is as thick as at `radius` everywhere below it. A body's drag (its `linear_damping`) thins with it, so a fall from high up keeps speeding up until thicker air holds it back. 0 keeps the air as thick at every height. Defaults to `8500.0`.
- `layers`: An array of [TerrainLayer](TerrainLayer.md) objects. The grass that grows on the planet, one entry per look. Each grows over the whole planet as a meadow: soft-edged bare patches a couple of dozen meters across are laid over the ground, different for every layer, and the same every run. A layer's `density_mask` is not supported on a planet: a world that sets one fails validation. Defaults to `[]`.
