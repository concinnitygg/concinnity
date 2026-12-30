<!-- Auto-generated - do not edit. -->

# BehaviorExpr

A value expression in a [Behavior](Behavior.md).

Expressions are pure: they read state, entities, and the clock, and never
change the world. Arithmetic works on both scalars and vectors. Its two
operands share a type, except that `mul` and `div` scale a vector by a
float, so an int and a float never mix: write `{"float": 2.0}` beside a
float, not `{"int": 2}`.

## Values

- `{"bool": <true or false>}`: A boolean literal.
- `{"int": <integer>}`: An integer literal.
- `{"float": <number>}`: A float literal.
- `{"vec3": [<number>, <number>, <number>]}`: A vector literal.
- `{"var": "<name>"}`: Reads a world variable.
- `{"local": "<name>"}`: Reads one of this behavior's per-entity locals.
- `{"bind": "<name>"}`: Reads a name bound earlier by a `let`, `for_each` or `spawn` node.
- `{"named": "<name>"}`: An entity declared in the world, addressed by asset name.
- `"self"`: The entity this behavior instance runs for. Only valid with a `scope`.
- `"dt"`: Seconds elapsed since the previous tick.
- `"elapsed"`: Seconds elapsed since the world started.
- `{"held": "<InputKey>"}`: Whether a key is held down right now, by its [`InputKey`](InputKey.md) name (e.g. `"Up"`, `"W"`, `"Space"`). No key reads as held while a menu freezes the world.
- `{"x": <BehaviorExpr>}`: A vector's `x` component.
- `{"y": <BehaviorExpr>}`: A vector's `y` component.
- `{"z": <BehaviorExpr>}`: A vector's `z` component.
- `{"vec": [<BehaviorExpr>, <BehaviorExpr>, <BehaviorExpr>]}`: A vector built from three float expressions, `[x, y, z]`.
- `{"position": <BehaviorExpr>}`: World-space position of an entity. A camera answers from its own pose, a [`SkinnedMesh`](SkinnedMesh.md) with a `capsule` from where its capsule has carried it (its feet), everything else from its transform.
- `{"distance": [<BehaviorExpr>, <BehaviorExpr>]}`: Distance between two entities, each located the way `position` locates one.
- `{"first": "<name>"}`: The first entity of a declared query, or none when it is empty.
- `{"count": "<name>"}`: How many entities a declared query matched.
- `{"nearest": {...}}`: The entity of a declared query nearest to a point, or none when the query is empty. The behavior's own entity is never selected.
  - `query`: A string. The declared query searched.
  - `of`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). The point searched around, as a vector.
- `{"count_within": {...}}`: How many entities of a declared query lie within `radius` of a point. The behavior's own entity is never counted.
  - `query`: A string. The declared query searched.
  - `of`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). The point searched around, as a vector.
  - `radius`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). How far from the point to search.
- `{"raycast": {...}}`: The nearest entity of a declared query a ray meets, or none when it meets nothing. Only an entity carrying a collider can be hit, and the behavior's own entity never is, so a ray cast from `position(self)` starts clear. This tests the entities the named query selects, not the world's terrain.
  - `query`: A string. The declared query whose entities the ray is tested against.
  - `from`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). Where the ray starts, as a vector.
  - `dir`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). Which way the ray points, as a vector. Need not be unit length; a zero direction meets nothing.
  - `distance`: A string or single-key object (see [BehaviorExpr](BehaviorExpr.md)). How far the ray reaches.
- `{"alive": <BehaviorExpr>}`: Whether an entity is still alive.
- `{"add": [<BehaviorExpr>, <BehaviorExpr>]}`: Sum of two values.
- `{"sub": [<BehaviorExpr>, <BehaviorExpr>]}`: Difference of two values.
- `{"mul": [<BehaviorExpr>, <BehaviorExpr>]}`: Product of two values; a vector may be scaled by a scalar.
- `{"div": [<BehaviorExpr>, <BehaviorExpr>]}`: Quotient of two values; dividing by zero yields zero.
- `{"normalize": <BehaviorExpr>}`: A vector rescaled to unit length; a zero vector stays zero.
- `{"abs": <BehaviorExpr>}`: The absolute value of a number, or of each component of a vector.
- `{"min": [<BehaviorExpr>, <BehaviorExpr>]}`: The smaller of two values of the same type, per component for vectors.
- `{"max": [<BehaviorExpr>, <BehaviorExpr>]}`: The larger of two values of the same type, per component for vectors.
- `{"eq": [<BehaviorExpr>, <BehaviorExpr>]}`: Equality test.
- `{"ne": [<BehaviorExpr>, <BehaviorExpr>]}`: Inequality test.
- `{"lt": [<BehaviorExpr>, <BehaviorExpr>]}`: Less-than test.
- `{"le": [<BehaviorExpr>, <BehaviorExpr>]}`: Less-than-or-equal test.
- `{"gt": [<BehaviorExpr>, <BehaviorExpr>]}`: Greater-than test.
- `{"ge": [<BehaviorExpr>, <BehaviorExpr>]}`: Greater-than-or-equal test.
- `{"all": [<BehaviorExpr>, ...]}`: True when every operand is true.
- `{"any": [<BehaviorExpr>, ...]}`: True when any operand is true.
- `{"not": <BehaviorExpr>}`: Logical negation.
