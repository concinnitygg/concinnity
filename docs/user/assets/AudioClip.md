<!-- Auto-generated - do not edit. -->

# AudioClip

A baked audio clip: the sound an [`AudioEmitter`](AudioEmitter.md) plays.

The build reads the `source` file (any format the engine can decode:
`.ogg`, `.wav`, `.flac`, `.mp3`) and packs it into the world. A clip with
a `tone` instead has the build synthesize it, a short beep needing no file:

```json
["AudioClip",{"$id":"beep","tone":{"frequency_hz":660,"seconds":0.06}}]
```

An `AudioClip` is inert on its own: reference it from an
[`AudioEmitter`](AudioEmitter.md)'s `clip` field to place the sound in the world.

## Parameters

- `source`: A string. Path to the source audio file. Leave it empty for a `tone`. Defaults to `""`.
- `tone`: A [Tone](Tone.md) object. A tone the build synthesizes in place of a `source` file. Optional.
