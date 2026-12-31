# 8. State tree on disk

Everything the engine reads and writes for a project lives in one state tree.

```
<state root>/
|-- data/            compiled blobs (0, 1, 2, ...)        read-only at runtime
|   `-- shaders      compiled shaders an export ships     export only
|-- cook-lock.json   build provenance record (6.3)        cook only
|-- cache/           regenerable, deletable at any time   see 8.2
|   |-- 0            runtime cache segment                runtime-writable
|   `-- 1            build cache segment                  cook only
|-- *.jsonl          applications                         authored (a project)
|-- assets/          what they are made of                authored (a project)
|-- saves/           runtime save files                   runtime-writable
|-- crash.log        the latest run's crashes (25.1)      runtime-writable
|-- crash.dmp        that crash's minidump (25.1)         runtime-writable
`-- settings         persisted settings (CBOR)            runtime-writable
```

The tree has four roots, and a host that keeps them together, as an exported
application does, gets the layout above. The **content** root holds what a
person authors (the `.jsonl` files and the sources they name), which no link may
lead a run's screenshots out of, and in a project it is the project's folder
([8.1](#81-root-resolution)), where the tree also names the assets folder in it, the one a preset is
found in by its name; the **build**
root holds what a build produces (`data/`, with `data/shaders` in an exported
app, and `cook-lock.json`); the **writable** root holds what a run writes
(`saves/`, `settings`, `crash.log`, `crash.dmp`); the **cache** root holds the
regenerable segments. A host that runs several applications over one writable
root, as the tools do in a project ([8.1](#81-root-resolution)), keeps each one's saves in a folder of
its own in `saves/`. Each of the last three defaults to the content root and
may be split away on its own. The tools split all three from a project ([8.1](#81-root-resolution)),
and refuse to build or run one in which a link leads one of these names out of
its root.

## 8.1 Root resolution

There is no default root, and the engine never reads the environment to find
one. A host installs the state directory before anything reads the tree; until
it does, reads that need it report "no state root" and the caches, settings, and
saves do nothing. A library embedded in someone else's program therefore never
scatters state beside whatever directory it was launched from.

| Host        | Root                                                                                                                                                                                                       |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Development | The CLI takes the directory it was run from as the project folder, and the server takes each project folder it opens the same way. That folder is the content root. The tools look for content in two places in it: the applications' `.jsonl` files directly in it ([5.1](authoring-format.md#51-asset-files)), and the assets folder, `assets` unless the project's own `assets_dir` setting names another folder at its top (changing it moves no files), which holds what they are made of. The build, writable, and cache roots are one folder of the project's own in the tool's per-user folder (below), so the project holds only what a person authors. `.concinnity/` in the project folder holds the project's [`settings.json`](../../user/settings.md), the pictures the server's page takes for its application cards (`thumbnails/`, [26.2](developer-tooling.md#262-api)), the applications archived out of it (`archive/`) and the files on their way to the system's trash (`trashing/`), and holds no build or runtime output. With no `-f`, a command uses the application in the project's folder ([5.1](authoring-format.md#51-asset-files)), and says so where there is none. |
| Shipped     | The player installs the directory beside its own executable (or `Contents/Resources` inside a macOS bundle).                                                                                               |
| Embedded    | A world loaded from a blob path anchors the tree beside that blob, stepping out of a directory named `data`. A host that names its own directory overrides that.                                          |

**A project's outputs.** What the tools build and write for the project in
`<folder>` goes to `~/.concinnity/projects/<name>-<hash>/`: the folder's name,
with every character but ASCII letters, digits and `_` replaced by `-` and cut
to 40 characters, then 12 hex digits of a hash of the folder's real path. Two
checkouts of one project so get a folder each. `project.json` in it names the
project folder it is for. No setting, flag or environment variable moves it.
The folder is made, and the record written, before the first build or run. An
earlier version kept these files in the project, which a `cook-lock.json`
there shows. Before each build or run of such a project, `saves/` and
`settings` move over when the folder has none; one that cannot be moved is said
each time. Whatever else was left (`data/`, `cache/`, `cook-lock.json`, the
crash files) is named once, when the record is written, as no longer used, and
is not touched. The folder also holds the worlds the tools write for
[an agent's looks](../agent/looking.md#look), in `preview/`, and the list of
[the files agents made](../agent/undo.md#the-files-agents-made), `generated.json`. A
run keeps its saves in `saves/<file>/`, `<file>` being the file it runs as the
project names it (`saves/pong.jsonl/`), so every application has its own; a run
of blobs alone, or of a file outside the project, keeps them in `saves/` itself. Settings are the project's, whichever file runs. Only what reads as the tools' own is moved or named: `settings` as one
file, `saves/` as files with no extension and the temporary files of writes
that did not finish, `data/` as numbered files and `shaders`, `cache/` as `0`
and `1`; a link never is. A `saves/` or `settings` that stays in such a project
is named in a warning. What a world's `home` kept in a subfolder is not moved.
On a machine with no home directory the project's own folder holds the
build, writable, and cache roots.

An application's `AppConfig.home` overrides where the runtime-writable half goes: an
absolute path verbatim, a relative one against the content root, empty for
"beside the data". It applies to an exported application, which may write
anywhere; a project run with the tools ignores it.

**Read-only install.** When the player cannot write beside its data (for
example under Program Files), only `saves/`, `settings`, `crash.log`, and the
runtime cache segment relocate to a per-user directory: `%LOCALAPPDATA%` on
Windows (falling back to `%APPDATA%`), `~/Library/Application Support` on macOS,
`$XDG_DATA_HOME` or `~/.local/share` elsewhere. The player probes writability at
startup and relocates only when needed; an authored `home` takes precedence.

## 8.2 Cache separation

`cache/` holds only what can be regenerated. A user may delete it at any time and
whatever is missing is recomputed. It is segmented by writer, so two processes
never write one file even when a build runs against a live session.

**`cache/0`, the runtime segment.** A `CNC\0` container written by the running
application. Its index keys each entry by producer and by the key the entry is
valid for:

- Driver pipeline caches are machine code tied to one GPU and driver; they key on
  the adapter, never ship, and a cache from another adapter is a miss.
- Runtime-compiled shader artifacts key on a digest of everything the compile
  depended on, and the segment names the shader toolchain that produced them, so
  a compiler upgrade discards them. In a development run every engine shader
  lands here on first use; an exported app adds only what its export could not
  enumerate: an edited shader under hot reload, or a program sized to the device
  below the build's ceiling.

**`cache/1`, the build segment.** The same container written by the cook: compiled
payloads and scene-import expansions keyed by a digest of their args and source
files, plus the baked thumbnails and a map from asset name to thumbnail key. Its
header carries the identity of the cook executable that wrote it, so a segment an
older binary wrote is dropped whole.

Each segment is read once, at the first lookup, and written once when the work
producing its entries finishes (renderer init and teardown for `cache/0`; the end
of an expansion, a compile, or the thumbnail bake for `cache/1`). An init that
compiles fifty shaders costs one write, and a crash before it costs a recompute.

The runtime segment is bounded by a budget and kept in memory. The build segment
has no ceiling, so it keeps only its index resident and seeks to the one entry a
lookup wants, and its rewrite streams carried-forward entries straight from the
file it replaces.
