<!-- Auto-generated - do not edit. -->

# Spawner

Periodically instantiates copies of an existing placement at this entity's
position.

A spawner clones `template` (the name of another placement in the world)
every `interval` seconds, giving each copy a `lifetime` after which it is
automatically removed. Pairing a short lifetime with a short interval keeps a
bounded population churning (an enemy wave, a particle of debris, a fountain
of props) and is what exercises GPU draw-slot recycling: each expiry frees a
slot the next spawn reuses.

At most 16 copies appear in one frame. A frame so long that more were due
drops the rest instead of making them up later.

The spawner's own `Transform` (its position) is where copies appear, so place
the spawner where you want the stream to originate.

## Parameters

- `template`: A string. The [Prop](Prop.md) placement to copy on each spawn. Defaults to `0`.
- `interval`: A float. Seconds between spawns: at least 0.01, or 0 to never spawn. Defaults to `1.0`.
- `lifetime`: A float. Seconds each spawned copy lives before auto-removal; 0 keeps it forever. Defaults to `0.0`.
