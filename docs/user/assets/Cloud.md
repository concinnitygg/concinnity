<!-- Auto-generated - do not edit. -->

# Cloud

A layer of clouds in the sky: fair-weather cumulus, a gray stratus sheet,
towering heaps or anything between, drawn as a volume that can be seen from
below, flown through and seen from above.

The layer fills the air between `base` and `base + thickness` meters over
the ground (over the sea level of a [`Planet`](Planet.md)). `coverage` is the
share of the sky clouds cover, from clear at 0 to overcast at 1, and
`towering` is how tall each grows, from flat sheets at 0 to towering heaps
at 1. `stretch` draws them out along the wind; a thin, high layer stretched
five times or more reads as cirrus.

Clouds are lit by the sun or a [`NightSky`](NightSky.md)'s moon, cast shadows
on the ground, and drift with the [`Wind`](Wind.md) at `wind_drift` times its
speed. A [`Weather`](Weather.md) gathers them unevenly across the sky. `seed`
places them.

An [`Atmosphere`](Atmosphere.md) draws the layers its `clouds` names, at most
two, one wholly above the other; a layer nothing names is not drawn.

A sea of clouds under a camera above the layer wants broken cover and
tall clouds, since an overcast layer seen from above is a flat white
sheet. Sunlit cloud tops are far brighter than the ground, so under an
automatic [`Exposure`](Exposure.md) the view also wants a darker one, an
`ev` around -3.

```json
["Cloud",{"$id":"sea","base":1000.0,"thickness":1200.0,"coverage":0.6,"towering":1.0,"feature_size":1200.0,"density":0.02}]
```

## Parameters

- `base`: A float. Height of the layer's bottom over the ground, in meters. At least 0. Defaults to `1500.0`.
- `thickness`: A float. Depth of the layer from its bottom to its top, in meters. At least 10. Defaults to `1500.0`.
- `coverage`: A float. The share of the sky the clouds cover, in `[0, 1]`: 0 is a clear sky and 1 overcast. Defaults to `0.45`.
- `towering`: A float. How tall the clouds grow inside the layer, in `[0, 1]`: 0 flat sheets, 1 towers reaching the top of the layer. Defaults to `0.5`.
- `density`: A float. How much a cloud dims the light per meter at its densest. Greater than 0. Defaults to `0.04`.
- `feature_size`: A float. Typical distance between clouds, in meters. At least 100. Defaults to `4000.0`.
- `detail_size`: A float. Size of the wisps the clouds' edges are worn into, in meters. At least 1, and at most a tenth of `feature_size`. Defaults to `120.0`.
- `wind_drift`: A float. How fast the clouds drift, as a multiple of the wind's speed. At least 0. Defaults to `2.0`.
- `evolve_seconds`: A float. Seconds a cloud takes to change into a different one. 0 holds their shapes still. Defaults to `600.0`.
- `seed`: An integer. Places the clouds: each seed is a different sky. Defaults to `0`.
- `stretch`: A float. How far each cloud is drawn out along the wind, as a multiple of its width. At least 1: 1 keeps them round, and 5 or more streaks a thin, high layer into cirrus. Defaults to `1.0`.
