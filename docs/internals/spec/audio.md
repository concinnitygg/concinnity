# 18. Audio

**Device.** The audio system exists only when the world has audio content. With no
output device it runs as a disabled no-op.

**Mix graph.** A main track feeds three buses (music, sfx, voice); each emitter
has its own spatial track, and one listener follows the camera.

**Voices.** One-shot sounds share a pool of 32 voices with priority stealing: a new
sound replaces the oldest lowest-priority voice, or is skipped when everything
playing outranks it. Looping emitters and music do not count against the pool.

**Emitters.** Positioned in the world or attached to a prop, with logarithmic,
linear, or no distance rolloff between minimum and maximum distance. An emitter
spawned at runtime starts its clip once decoded; despawning its entity stops and
unloads its track.

**Cues.** Triggered when a screen activates, or at runtime by a behavior's
`sound` node or a story page, under the same rules: music loops until a
different music cue replaces it, re-triggering the same track is seamless, and
sounds are one-shots.

**Occlusion.** Each emitter's line to the listener is raycast by physics (one tick
late) and the blocked or clear answer is smoothed over 0.1 s. Full occlusion
attenuates by 9 dB and sweeps a lowpass from 20 kHz to 1 kHz.

**Impacts.** Physics impacts on a prop with an impact clip play at the contact
point with gain proportional to the square root of the impulse.

**Decoding.** Clips (OGG Vorbis, WAV, MP3, FLAC) decode on a background thread; a
play waits until its clip is decoded, and completions are drained once per tick.
