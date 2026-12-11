<!-- Auto-generated - do not edit. -->

# Tone

A tone an [`AudioClip`](AudioClip.md) is synthesized as: one pitch, held for
a moment, faded in and out so it starts and stops without a click.

## Parameters

- `frequency_hz`: A float. Pitch in hertz (440 is concert A). Defaults to `880.0`.
- `seconds`: A float. Length in seconds, fades included. Defaults to `0.1`.
- `waveform`: A string (see [Waveform](Waveform.md)). The wave's shape, from the pure `sine` to the buzzy `square`. Defaults to `"square"`.
- `fade_seconds`: A float. Seconds the tone takes to fade in, and again to fade out. Defaults to `0.005`.
