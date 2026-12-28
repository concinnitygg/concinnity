<!-- Auto-generated - do not edit. -->

# SynthParams

Generator parameters for a synthesized target. Each generator reads the
fields it needs and ignores the rest.

## Parameters

- `amplitude`: A float. Displacement at full weight, in model units. Defaults to `0.02`.
- `along`: A float. `bulge`: center along the bone, as a fraction of its length. Defaults to `0.5`.
- `sigma`: A float. `bulge`: width of the lobe along the bone, as a fraction of its length. Defaults to `0.15`.
- `direction`: An array of 3 floats. `bulge`: model-space direction of the lobe; zero means radially away from the bone. Defaults to `[0.0, 0.0, 0.0]`.
- `reverse`: A boolean. `taper`: ramp from the distal end toward the proximal end instead. Defaults to `false`.
- `source`: A string. `mirror` / `blend_mask`: the authored target to derive from. Defaults to `""`.
- `span`: An array of 2 floats. `surface_offset`: the window along the region's first bone, as fractions of its length, outside which the offset fades to nothing. Defaults to `[0.0, 1.0]`.
- `falloff`: A float. `surface_offset`: width of the fade at each end of `span`. Defaults to `0.1`.
- `landmark`: A string. `landmark`: the schema landmark the change is centered on. Defaults to `""`.
- `radius`: A float. `landmark`: distance from the landmark at which the change has faded to nothing, in model units. Defaults to `0.03`.
- `translate`: An array of 3 floats. `landmark`: how far the surface moves per unit of amount, in model units. Defaults to `[0.0, 0.0, 0.0]`.
- `scale`: An array of 3 floats. `landmark`: how much the surface grows away from the landmark along each axis per unit of amount (`0.1` is 10 percent). Defaults to `[0.0, 0.0, 0.0]`.
- `turn_deg`: An array of 3 floats. `landmark`: the turn about the landmark per unit of amount, as an axis whose length is the angle in degrees. Defaults to `[0.0, 0.0, 0.0]`.
- `range`: An array of 2 floats. `landmark`: the amounts at the two ends of the slider. A unipolar target is built at `range[1]`; a bipolar pair at `range[0]` (`name-`) and `range[1]` (`name+`), so the slider cannot leave the range. Defaults to `[-1.0, 1.0]`.
- `mirrored`: A boolean. `landmark`: also make the change reflected across X at the landmark's reflection, so one slider shapes the left and the right alike. Defaults to `false`.
