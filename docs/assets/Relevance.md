<!-- Auto-generated - do not edit. -->

# Relevance

When an effect stops contributing to what the camera sees, so its passes can
stand down. The `relevance` section of [`GraphicsConfig`](GraphicsConfig.md);
a field left unset takes the default below.

Each rule reads the view, measured at the nearest visible part of each
surface an effect acts on:

- Ambient occlusion, the screen-space bounce and the reflections run while
  their reach spans `min_reach_pixels`.
- The screen-space bounce also needs the view's lit surfaces to be at least
  `min_bounce_light` as bright as a fully adapted view.
- The ocean simulation runs while its longest visible wave spans
  `min_wave_pixels`.
- A prop's reflection probe captures while the prop spans
  `min_subject_pixels`.
- The grass runs while its blades stand tall enough on screen to draw at
  the nearest ground in view.
- The disocclusion mark runs while something moves `min_motion_pixels` in a
  frame.

The low preset doubles the pixel thresholds and medium multiplies them by
1.5, the motion threshold aside. Effects fade out rather than pop
when their rule fails. A threshold of 0 keeps its effects on, and `enabled`
false keeps every effect on.

## Parameters

- `enabled`: A boolean. Whether effects stand down where they do not contribute. Off runs every effect the other settings ask for, whatever the view. Defaults to `true`. Applies live.
- `min_reach_pixels`: A float. How many pixels an effect's reach must span at the nearest surface it acts on: ambient occlusion's radius, the screen-space bounce's trace and the reflections' trace. Below it, what the effect adds is smaller than a pixel. Defaults to `1.0`. Clamped to `[0, 64]`. Applies live.
- `min_wave_pixels`: A float. How many pixels the longest wave the ocean simulation shows (the longest still holding a thousandth of its sea's peak energy) must span at the nearest visible water for the simulation to run. The water draws no wave narrower than 3 pixels. Defaults to `3.0`. Clamped to `[0, 64]`. Applies live.
- `min_subject_pixels`: A float. How many pixels across the prop a reflection probe rides must appear for the probe to capture. Defaults to `16.0`. Clamped to `[0, 1024]`. Applies live.
- `min_motion_pixels`: A float. How many pixels a surface must move against the view in a frame for the disocclusion mark to run: the camera's own travel seen at the nearest still surface, or anything moving in view, wind-swayed grass included. The mark itself passes over anything uncovered by less than a pixel. Defaults to `1.0`. Clamped to `[0, 64]`. Applies live.
- `min_bounce_light`: A float. How bright the auto-exposure must show the view's lit surfaces for the screen-space bounce to run, as a share of how bright it shows a view it has caught up with at no bias: about 1 for an evenly lit view, 0.125 for a night it biases 3 stops down. Defaults to `0.02`. Clamped to `[0, 1]`. Applies live.
