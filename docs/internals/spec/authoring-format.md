# 5. Authoring format

## 5.1 Asset files

Assets are written in JSONL files: one entry per line, each declaring one
asset. An entry is a JSON array of two columns, the asset's type and its args.
Any `.jsonl` file holds assets, and any one of them can be checked, cooked, or
run on its own (`cn check -f`, `cn cook -f`, `cn run -f`). A bare `cn check`
checks a file another one includes within the file that includes it.

```json
["GraphicsConfig",{"background":{"color":[0.5,0.75,1.0,1.0]},"shadows":{"map_size":2048}}]
["Camera3D",{"fov_y_degrees":75.0,"position":[0.0,4.0,22.0]}]
["Texture",{"$id":"tex_stone","generator":"stone","resolution":256}]
["Material",{"$id":"mat_stone","albedo":"tex_stone","roughness":0.88}]
["Scene",{}]
```

| Column | Required | Meaning                                                                                 |
| ------ | :------: | --------------------------------------------------------------------------------------- |
| type   |   yes    | Registered asset type name, a string.                                                   |
| args   |    no    | The asset's public JSON schema, an object. Missing fields take their declared defaults. |

`["Scene"]` reads as `["Scene",{}]`; the tools always write both columns, one
compact entry per line. A line that is a JSON object, or any other shape, is an
error naming the line. Blank lines and lines starting with `//` are skipped.

**Identity.** `"$id"` inside `args` declares an entry's identity: a non-empty
string, unique across everything a build loads, and not shaped like an anonymous handle
(`<Type>#<digits>`). It is the only `$` key an `args` object accepts, and it is
checked before any schema reads the args, so a misspelled key is an error rather
than an asset that silently has no identity.

An entry without a `$id` is anonymous, which is the common case. Nothing can
reference it, and wherever a handle must be printed or typed (the CLI, the lock
file, the API) it is addressed as `<Type>#<ordinal>`, its
position among the anonymous entries of its type (`Prop#3`). A label is stable
within a build and moves when an anonymous entry of the same type is added or
removed before it. An anonymous build-only entry expands under its label, so its
generated assets are named `MainMenu#0_title` and so on.

Line-oriented JSON is deliberate: it diffs cleanly, appends cheaply, and makes
tooling (`cn add`, `cn rm`) a line edit rather than a document rewrite.

**Applications.** A `.jsonl` file directly in the project's folder that declares an
`AppConfig` line of its own, on any of its lines, is an application: the unit
`cn run`, `cn bench`, `cn cook` and `cn export` work on when no file is named.
What applications are made of, the files they include and the files those name,
is in the project's assets folder: `assets/` unless the project's `assets_dir`
setting names another. The tools look for content nowhere else, so the project's
folder may hold anything besides, as a whole repository does: a `.jsonl` file at
its top with no `AppConfig` line is no part of the project, and one in a
subfolder is no application whatever it declares. Finding the applications reads
the files at the top a line at a time, and one whose size and modified time are
as they were is not read again. An `AppConfig` line that does not read takes its
application off every list until it is fixed, while its saves, pictures and
prompts stay. The CLI runs at the top of the project. With exactly one application
it uses it, with several it lists them and asks for `--app <name>`, matched
against `AppConfig.name`, and with none it says so (except `cn run`, which
plays the blobs already cooked, and `cn add`, which
starts an application in a file named after the project's folder). Only the file's own
lines count, so a file that includes an application is not one itself. An
application and everything it includes declare at most one `AppConfig`. `cn add`, `cn rm` and an
upload refuse to change an application they found when a link leads its file out
of the project. A file named with `-f` is changed wherever it is.

## 5.2 Includes

`Include` stands for the entries of another file:

```json
["Include",{"path":"assets/kits/lighting.jsonl"}]
```

The included file is written like any other and may include others. `path`
is a file path like any other ([section 5.3](#53-file-paths)), and a cycle is an error. Includes
resolve straight after parsing, before labeling, validation, and expansion, so
an included entry is indistinguishable from an inline one: it counts toward the
`<Type>#<ordinal>` labels where it lands, and its `$id` must be unique across
everything the build loads. `Include` takes no `$id`.

## 5.3 File paths

Every file path a line names (an `Include`, a shader, a texture, a model) is
relative to a root, never to the file holding the line. A file's root is
the nearest directory at or above it, and no higher than the content root,
holding a `.concinnity/` directory, and otherwise the content root ([section 8](state-tree.md)),
which for a project is the project's folder: a line names
`assets/models/scene.glb` as a person at the top of the project would. The
project's own `.concinnity/` is there, so it marks no other root. An included file takes
its own root the same way, falling back to the root of the file that included
it.

So a library of asset files carries a `.concinnity/` at its top and names its
files from there (`shaders/toon.hlsl`), and reads the same wherever in a
project it sits: at `assets/kit/`, an application includes
`assets/kit/shaders/shaders.jsonl`. Once the includes are resolved, the build sees
every path rebased onto the content root (`assets/kit/shaders/toon.hlsl`), so
everything after it resolves against that one root. A name with no directory
is a file at the root, never searched for. Presets are the exception: they are
named, not pathed, and are found by name anywhere under the assets folder.

An `Include` path and every file path an entry names are held to the content
root. One that names its own root or drive, one whose `..` climbs out of the
content root, one a link leads out of it, and one with a `..` after a link
(which Windows would open another way) are each a cook error naming the
path as written and its file, which `cn check` gives with its line. A library's
files may name what is beside the library as long as it is in the project,
and a file named with `-f` may itself be anywhere: only the paths in it
are held to the root. Every read of a file an application names goes through
the one check (`Root` in `concinnity-host`), so the rule also covers what a
source file names in turn: the files beside a glTF or an FBX, a story's
pictures and sounds, and a preset found by name. A shader may `#include`
nothing. A build given no root holds nothing.

A path on a command line is another matter: it is relative to the working
directory, as any command's is. `cn add assets/models/scene.glb`, run at the
top of the project, writes the line that names it the same way. `cn add`
refuses a file or directory that is not in the project's assets folder, the only
place the page and its agents look, and copies nothing.

## 5.4 References

An asset refers to another by its `$id`, as a plain string. The schema records
which fields are references and what type they must resolve to, so a dangling,
empty, or mistyped reference is a cook error naming the field. References
resolve against declared ids only; an anonymous asset's label names it to a tool,
never to another entry. No name lookup happens at runtime except through the
explicit spawn-by-name path.

## 5.5 Programmatic authoring

Hosts and tools can construct the same entries through a typed builder
vocabulary instead of writing JSON, and with the cook tier can build and run
them without touching disk. A `World` can also be assembled directly from
runtime components in code, with no cook at all; such a world is limited to
what needs no compiled payload (computable geometry and textures, UI,
behaviors).
