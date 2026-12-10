<!-- Auto-generated - do not edit. -->

# StoryImport

Imports a Markdown story file as a branching, click-through story (a
visual-novel flow).

The build expands the import into a [Screen](Screen.md) per page, with
[Sprite](Sprite.md) backdrops, [`TextLabel`](TextLabel.md)s for narration and
names, and [`HitRegion`](HitRegion.md)s linking pages. Generated names are
prefixed with the import's `name`.

The `source` file is `CommonMark` Markdown opening with YAML frontmatter:

- frontmatter declares the story `title`, its `characters`, and an optional
  title-menu `background` image
- each `# heading` starts a node (a jump target)
- each paragraph is one page of narration
- a paragraph opening `**id:**` gives the line to a declared character
- a bullet list of links is a choice menu; each link targets a heading
  (`[Into the wood](#the-wood)`)
- a paragraph that is a single link jumps to its target when clicked
- `[music](assets/theme.ogg)` loops music from the next page on, and
  `[sound](assets/door.wav)` plays once on the next page
- `![bg](assets/inn.png)` sets the backdrop; `![left](ana.png)`,
  `![center](mid.png)` and `![right](ben.png)` place a portrait until
  replaced, and a backdrop change clears them
- a node whose last page has no link falls through to the next heading; the
  final node ends the story
- a ```` ```story ```` fenced block scripts integer variables, each starting
  at `0`: `set <var>`, `clear <var>`, `set <var> = <int>` and
  `add <var> <int>`. `if <condition> -> #node` jumps, where a condition is
  `<var>`, `not <var>`, or `<var> <op> <int>` with `<op>` one of `==` `!=`
  `<` `<=` `>` `>=`
- a choice link's quoted title gates it with the same conditions:
  `- [Buy](#shop "if gold >= 3")`

Any other Markdown construct, a link to a missing heading, an undeclared
speaker or a duplicate heading fails the build.

The generated stage includes log, auto, skip and save controls, and play
auto-saves page by page.

Characters take a nested block, a one-line name, or a `{ ... }` flow map
(`ayame: { name: Ayame, color: [1.0, 0.85, 0.8] }`).

```markdown
---
title: The Crossroads
characters:
  ayame:
    name: Ayame
    color: [1.0, 0.85, 0.8]
  keeper: Innkeeper
---

# inn

You wake at a roadside inn. A note rests on the pillow.

**ayame:** You came. I wasn't sure you would.

- [Into the wood](#wood)
- [Toward the shore](#shore)
```

## Parameters

- `source`: A string. Path to the Markdown story file, relative to the root of the file holding the line. Defaults to `""`.
- `title_screen`: A boolean. Whether to generate a title screen (story title, Start and Quit buttons) as the initial screen. When `false`, the story's first page is the initial screen and the generated ending offers a Restart instead of Back to title. Defaults to `true`.
- `text_speed`: A float. Dialogue reveal speed in characters per second. `0` shows each page instantly. Defaults to `45.0`.
