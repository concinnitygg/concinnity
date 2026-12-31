# 20. User interface and text

## 20.1 Layout space

A screen's `space` decides where its elements are laid out. A canvas screen (the
default) is authored on a 1280 x 720 reference canvas in logical units and scaled
uniformly to the window (fit, cover, or bottom-anchored per element). A window
screen's elements keep window pixels at any size.

## 20.2 Screens

Every overlay element belongs to a screen from world start. A screen holds its
elements as `children`, which the cook lifts out into assets that name the screen;
an element declared elsewhere joins one through its own `screen` field, and one
naming none joins the world's HUD, a persistent window-space screen minted at
world start. Screens form a stack with show (replace top), push, toggle, and hide
operations. Each screen sets its initial visibility, fade-in, toggle key, input
mode (capture or pass-through), layout space, whether it pauses the world, its
focus, and its layer relative to the HUD. A persistent screen sits outside the
stack: it is open from load, no navigation reaches it, and its elements keep their
own visibility. Only the top capturing screen's hit regions fire, and with none
open, those of the persistent screens; a persistent screen layered above the
capturing one takes input and key bindings as well, since nothing covers it. An element spawned later without a screen
behaves as the HUD's do. Without a cursor, navigation moves focus by directional
scoring.

## 20.3 Elements

| Element           | Behavior                                                                                       |
| ----------------- | ---------------------------------------------------------------------------------------------- |
| Sprite            | Tint, texture, rounded corners, border, optional cursor-following.                             |
| Text label        | Font, color runs, alignment, background, padding, word wrap, line limit with ellipsis.         |
| Text field        | Single line with a length limit and caret, optionally bound to text it shows and edits.        |
| Hit region        | Hover recolor and rescale, action, slider binding and handle, disabled state, label following. |
| Layout            | A row, column, or stack of elements, each fixed, fit to its content, or filling its share.     |
| Scroll panel      | Rows and collapsible groups with a scrollbar.                                                  |
| Dropdown          | A floating list that flips above when it would overflow and scrolls past a visible maximum.    |

A layout is solved every frame in the overlay build, where the font metrics live:
a label fits its measured text, a hidden child or empty label takes no space, and
a root is anchored to a point of its screen with a margin. A movable root is a
floating panel the user drags by the band across its top, and a resizable one is
sized by dragging its right or bottom edge; the elements, widgets, and label-
following regions it holds move with it. Floating panels overlap: a press on one
brings it in front of the others on its screen, and the pointer reaches only the
frontmost panel under it; a panel also covers the screens layered beneath its own. A hidden layout hides everything in it, which neither
draws nor takes input. A scrolling column holds children taller than itself: they scroll with the wheel
and a scrollbar, and draw and take input only inside it. The engine's HUD strips are layouts too. In a screen's `children`, `Row`, `Column`, and `Stack` nest, and
the cook flattens them into layouts that name their children.

Widgets are drawn and driven whole by the engine from their own asset and the
values they bind, rather than from elements an author places, so each draws only
what is in view:

| Widget    | Behavior                                                                                                                    |
| --------- | --------------------------------------------------------------------------------------------------------------------------- |
| List      | Rows of a list the app fills in its UI state, flat or a flattened tree with expanders, each optionally in a color of its own, led by an image and by icon toggle columns; select, activate, expand, and context events, a modified click that extends a selection of many, and a drag out of a row; wheel and keys. |
| Grid      | Cells of the same kind of list, each an image (or a placeholder) over its text, in as many columns as fit; select, activate, context, extend, and drag events; the arrow keys with a `selected` binding. |
| Value slider | A track and handle dragged to set a bound number between a minimum and a maximum, snapped to a step, with the number beside it; change and commit events. |
| Tabs      | A strip of tabs setting a bound index.                                                                                      |
| Checkbox  | A box flipping a bound boolean, with a caption, a note, and a disabled state.                                               |
| Button    | A captioned button firing an action, optionally captioned by a binding and shown pressed by a bound boolean.                |
| Text area | A multi-line editor with line numbers, selection, undo, the clipboard, and HLSL or Markdown coloring, bound to its text; a save-shortcut event, and lines the app marks in the gutter. |
| Menu      | A popup of entries firing actions, or of a UI state list's items (each optionally colored), at a point or the cursor, opened by a bound boolean. |
| Modal     | A dialog with a title, message, and buttons that shuts out the rest of its screen while open.                               |
| Toasts    | A stack of short-lived message cards in a corner, fed by `Toast` events.                                                    |

Icons are vectors: a few rounded rectangles, filled or outlined, on a unit
square, so one stays sharp at any size.

A screen spans layers of its own above its content: menus, then dialogs, then
toasts draw and take input over the screen's elements without a screen of their
own, and below the next screen in the stack. Popups take the press and Escape
first, so a click on an open menu or dialog never reaches what is under it.

Build-time shorthands expand into these primitives: `MainMenu` (resume, settings,
quit, toggled by escape), `OptionSelect` (a stepper or dropdown over a setting),
`Slider`, `Panel`, and `SettingsProfile` (a full or minimal settings menu).

## 20.4 Text

The cook rasterizes a TrueType or OpenType font's glyphs into a signed-distance
atlas by oversampling, running a Euclidean distance transform, and filtering
down. A label without a font uses a bundled face, which is also what the startup
error screen uses. There is no per-glyph font fallback.

## 20.5 HUDs and overlays

| HUD              | Contents                                                                                                       |
| ---------------- | -------------------------------------------------------------------------------------------------------------- |
| Stat HUD         | Frame rate, GPU wait, VRAM, RAM, exposure, and display headroom chips; the first three follow a video setting. |
| Debug HUD        | Pass timing, content count, mouse, camera and system chips; F1 toggles it; debug builds and dev sessions only. |
| FPS counter      | A label updated once per second.                                                                               |
| Loading overlay  | Backdrop and progress shown during scene changes; the world pauses while streaming continues.                  |

HUDs, the loading overlay, and the physics config are injected by default and can
be switched off with `EngineDefaults`.

## 20.6 Stories

`StoryImport` compiles a Markdown file into a `Story` and its stage. Front matter
names the title, characters, and background; headings are nodes, paragraphs are
pages, bold prefixes name the speaker, link lists are choices, and fenced blocks
hold integer-variable operations and conditional jumps. Images set backdrops and
portraits; audio links play music or sounds. At runtime text reveals at a set
speed, gates are checked before each page, and the story auto-saves on every page
with three numbered slots.
