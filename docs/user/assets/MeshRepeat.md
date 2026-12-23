<!-- Auto-generated - do not edit. -->

# MeshRepeat

A row or ring of copies of a [`MeshShape`](MeshShape.md).

Each copy is the one before it turned by `turn_deg` around the origin, then
moved by `step`. A turn alone makes a ring, a step alone a row, and both a
spiral.

## Parameters

- `count`: An integer. How many there are, the original included. Defaults to `1`.
- `step`: An array of 3 floats. How far each copy moves from the last. Defaults to `[0.0, 0.0, 0.0]`.
- `turn_deg`: An array of 3 floats. How far each copy turns from the last, in Euler degrees `[pitch, yaw, roll]`. Defaults to `[0.0, 0.0, 0.0]`.
