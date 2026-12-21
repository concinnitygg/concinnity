<!-- Auto-generated - do not edit. -->

# AppConfig

Names, identifies, and sizes the application.

A `.jsonl` file that declares an `AppConfig` is an application, and it
declares at most one. Export reads its name, identifier, version, author and
icon to package the application, and `name` is the default [Window](Window.md)
title. `preview` is an image that shows the application before it runs.
Empty string fields mean unset.

`home` sets where the application writes settings, saves, crash reports and
caches: beside its data by default, or relative to it, or an absolute path.
It applies to the exported application: a project run with the tools keeps
all of these in the tools' own folder for it.

`max_memory_mb` and `job_threads` are `0` for auto. `headless` keeps the
application from opening a window.

## Parameters

- `name`: A string. Display name of the application: its window title, the exported archive and executable name, and the macOS bundle display name. Defaults to `"Concinnity"`.
- `id`: A string. Reverse-DNS bundle identifier (e.g. `gg.studio.mygame`). When empty the export derives one from `name`. Defaults to `""`.
- `version`: A string. Human-readable version string (e.g. `1.0.0`). Defaults to `"0.1.0"`.
- `author`: A string. Author or studio name, recorded in the exported bundle's metadata. Defaults to `""`.
- `icon`: A string. Path to a source icon image (a square PNG, 512x512 or larger) relative to the root of the file holding the line, used to build the platform icon at export time. Empty for no custom icon. Defaults to `""`.
- `preview`: A string. An image of the application (a 16:9 PNG) relative to the root of the file holding the line. Empty for none. Defaults to `""`.
- `home`: A string. Where the running application writes its settings, saves, crash reports, and shader caches. Empty means beside the application's data; a relative path resolves against that directory; an absolute path is used verbatim. A project run with the tools ignores it. Defaults to `""`.
- `max_memory_mb`: An integer. Soft ceiling on host memory the runtime aims to stay under, in mebibytes. `0` = auto (a fraction of total RAM, capped by a built-in ceiling). A non-zero value is clamped so it never exceeds what the machine can safely give. Defaults to `0`.
- `job_threads`: An integer. Worker threads for the shared job pool. `0` = auto (one per core, less one for the main thread). A non-zero value never exceeds the core count. Defaults to `0`.
- `frame_priority`: A string (see [FramePriority](FramePriority.md)). Which of the frame's threads run above normal priority, ahead of the other applications on the machine. Defaults to `"all_threads"`.
- `headless`: A boolean. Run with no window and no renderer, whatever the application holds. `false` (the default) lets the content decide: an application with something to draw opens a window, one without runs headless either way.
