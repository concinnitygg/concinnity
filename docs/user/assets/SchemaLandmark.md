<!-- Auto-generated - do not edit. -->

# SchemaLandmark

A named point on the body, such as the tip of the nose or a corner of the
mouth, that a `landmark` target shapes the surface around. It is placed
relative to a joint, so it follows any body whose skeleton conforms.

## Parameters

- `name`: A string. Landmark name. Defaults to `""`.
- `joint`: A string. The joint the landmark is placed from. Defaults to `""`.
- `offset`: An array of 3 floats. Offset from the joint's bind-pose position, in model units. Defaults to `[0.0, 0.0, 0.0]`.
