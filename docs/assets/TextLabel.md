<!-- Auto-generated - do not edit. -->

# TextLabel

Screen-space text drawn as a UI overlay on top of the 3D scene each frame.

Text is laid out using the referenced [Font](Font.md). A label naming none
draws with the engine's built-in face at 24px, which costs the build nothing
(the face ships inside the binary) and renders the same whether the world was
compiled or assembled in code. The `content` field can be updated every frame
(e.g. by an [`FpsCounter`](FpsCounter.md)).

A `\n` in `content` starts a new line. When `background` has an alpha > 0, a
box is filled behind the glyphs, extended outward by `padding` pixels,
useful for HUD chips.

Parts of the text can take colors of their own through `color_runs`: a
speaker's name in a line of dialogue, the key term in a hint, a warning
word in a status line. Every character no run covers draws in `color`.

A line of dialogue with the speaker's name in gold:

## Parameters

- `font`: A string. The [Font](Font.md) asset to use for rendering. Unset draws with the engine's built-in face at its native 24px.
- `content`: A string. Text to display. Can be updated each frame. Defaults to `""`.
- `x`: A float. Horizontal position in pixels from the left edge of the window. Defaults to `10.0`.
- `y`: A float. Vertical position in pixels from the top edge of the window. Defaults to `10.0`.
- `color`: An array of 3 floats. Linear-space RGB text color, for every character no run in `color_runs` covers. Defaults to `[1.0, 1.0, 1.0]`.
- `color_runs`: An array of [ColorRun](ColorRun.md) objects. Spans of `content` drawn in colors of their own, in order along the text and never overlapping. Positions count characters, not bytes, and a `\n` counts as one. A run keeps its characters however the text wraps or aligns, since only color varies; the build rejects a run reaching past the end of `content` or starting before the previous one ends. Defaults to `[]`.
- `scale`: A float. Uniform scale applied on top of the font's `size_px` (24 for the built-in face). 1.0 = native size. Ignored when `centered` is set, which sizes the text to the viewport instead. Defaults to `1.0`.
- `centered`: A boolean. When true, fit the label to the viewport and center it there each frame, so `x`, `y`, `align` and `scale` are all ignored. Defaults to `false`.
- `align`: A string (see [TextAlign](TextAlign.md)). Horizontal alignment relative to `x` (measured with the real font metrics). Ignored when `centered` is set. Defaults to `"left"`.
- `fit`: A string (see [SpriteFit](SpriteFit.md)). How a screen-owned label maps from the reference canvas to the window when their aspect ratios differ (matches [Sprite](Sprite.md)'s `fit`). `Bottom` keeps a label flush with a bottom-anchored sprite it labels. Defaults to `"fit"`.
- `background`: An array of 4 floats. RGBA fill of a box drawn behind the text. An alpha of 0 (the default) draws no box; any alpha > 0 draws the box at that opacity.
- `padding`: A float. Pixels the background box extends past the text on every side. Only meaningful when `background` is visible. Defaults to `0.0`.
- `wrap_width`: A float. Width in the label's own pixels that text wraps within. `0` (the default) never wraps, so the text runs as far as it needs to. Any greater value breaks the content into lines at word boundaries, using the real font metrics, splitting a word only when it cannot fit a line on its own. Authored newlines are kept as breaks either way. Ignored when `centered` is set, since a centered label is sized to the viewport rather than to a container.
- `max_lines`: An integer. Most lines the label draws. `0` (the default) draws every line. When the text needs more than this, the last drawn line ends in an ellipsis, so text bounded by `wrap_width` is bounded in both directions and can never spill out of the box that holds it.
- `visible`: A boolean. When false, the label is hidden. Defaults to `true`.
- `screen`: A string. [Screen](Screen.md) this label belongs to. Unset, it joins the world's HUD: a persistent window-space screen made for the elements that name none.
- `text_binding`: A string. A binding whose value the label shows in place of `content`, kept current as the value changes: a `var:` or `state:` shows its value, such as a score from `"var:score"`, and a `setting:` shows the setting's display text, such as `"On"` or `"+0.5 EV"`. Unset, the label shows `content`.
