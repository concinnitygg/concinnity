<!-- Auto-generated - do not edit. -->

# ColorGrade

The look of the whole picture: how vivid, how contrasty and how warm its
colors are. The `color_grade` section of
[`GraphicsConfig`](GraphicsConfig.md); left unset, the picture is unchanged.

A low warm sun wants a positive `warmth` and a little more `contrast`; a
muted evening wants a `saturation` under 1 and a negative `warmth`. The
grade is applied to the lit scene ahead of the tone curve, so it shows on
standard and HDR output alike, and a [`ColorLut`](ColorLut.md) then grades
its result.

## Parameters

- `saturation`: A float. How vivid colors are. 1 leaves them as lit, 0 is black and white, and 2 doubles each color's distance from gray. Defaults to `1.0`. Clamped to `[0, 2]`. Applies live.
- `contrast`: A float. How far tones spread around middle gray. 1 leaves them as lit; above it darks get darker and lights lighter, below it the picture flattens. Defaults to `1.0`. Clamped to `[0.5, 2]`. Applies live.
- `warmth`: A float. The color balance, from -1 (cool, toward blue) to 1 (warm, toward orange). 0 leaves white as white. White keeps its brightness at any value. Defaults to `0.0`. Clamped to `[-1, 1]`. Applies live.
