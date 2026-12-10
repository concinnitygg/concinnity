<!-- Auto-generated - do not edit. -->

# BenchmarkConfig

Customizes how a world is benchmarked.

A world launched with `bench` is benchmarked whether or not it declares one.
Without one the camera holds its starting pose for ten seconds, or on a
world with a [`Planet`](Planet.md), tours it as [`PlanetTour`](PlanetTour.md)
describes. Declaring one does nothing on an ordinary launch.

After a warm-up the camera follows `travel` and `turn`, the same legs a
[`CameraTrack`](CameraTrack.md) takes, on a fixed clock so every machine
visits the same poses. With a `subject`, `travel` carries that [Prop](Prop.md)
and `boom` frames it.

The run is cut into named `phases`, and ends when the last one does. The
report gives frame time percentiles, CPU and GPU time, and per-pass costs
for each phase and the whole run.

## Parameters

- `warmup_seconds`: A float. Seconds the camera holds its start pose before the first phase, with every frame drawn in them left out of the measurement. Shader compilation, streaming residency, temporal-antialiasing history and auto-exposure all converge over the opening seconds of a run. Without a discard, two runs of identical code disagree, so this is what makes one run comparable with the next. Defaults to `2.0`.
- `budget_ms`: A float. The frame budget, in milliseconds, that the over-budget count is taken against. Defaults to a 60 Hz frame.
- `fps_cap`: An integer. The frame-rate cap the run holds to, whatever the world or the player's settings choose. `0` leaves it uncapped, since a capped GPU idles between frames and lowers its clocks. Defaults to `0`.
- `start`: A [CameraPose](CameraPose.md) object. Where the camera starts, or unset to start it where the world does. With a `subject`, where the subject starts.
- `subject`: A string. The [Prop](Prop.md) the run carries and films, or unset to carry the camera itself.
- `route`: A string (see [BenchmarkRoute](BenchmarkRoute.md)). Which way the run goes: the legs below, or a tour of the world's [`Planet`](Planet.md). Left to choose, a world with a planet tours it when the config authors none of its route. Defaults to `"auto"`.
- `tour`: A [PlanetTour](PlanetTour.md) object. How the run tours the planet, when it does.
- `drive`: An array of [DriveKey](DriveKey.md) objects. How the subject's [`RollingDrive`](RollingDrive.md) is steered after the warm-up, key by key, while the subject moves by itself. Defaults to `[]`.
- `carry_from_seconds`: A float. Seconds after the warm-up from which `travel` carries the subject. Until then the run only films it, and its physics and its `drive` move it; from then the run picks it up where it is, as fast as it is going, and eases it onto travel's path. `0` carries it from the start. Defaults to `0.0`.
- `carry_until_seconds`: A float. Seconds after the warm-up from which `travel` lets go of the subject again, to be moved by its physics and its `drive` once more, going as fast as it was carried, while the run films it. `0` carries it to the end. Defaults to `0.0`.
- `travel`: An array of [CameraTravel](CameraTravel.md) objects. Where the camera goes after the warm-up, leg by leg. Defaults to `[]`.
- `turn`: An array of [CameraTurn](CameraTurn.md) objects. Where the camera looks after the warm-up, leg by leg. Played against the same clock as `travel` and independent of it. Defaults to `[]`.
- `boom`: An array of [CameraBoom](CameraBoom.md) objects. How the camera frames the `subject` after the warm-up, leg by leg, on the same clock as `travel` and `turn`. Defaults to `[]`.
- `phases`: An array of [BenchmarkPhase](BenchmarkPhase.md) objects. The named stretches the run is measured in, back to back from the end of the warm-up. Left empty, the run is one ten-second phase. Defaults to `[]`.
