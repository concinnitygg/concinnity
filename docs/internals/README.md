# Internals

How the engine is put together in code: which crate owns what, how its main
seams work, and how to extend them. These pages are for people and agents
changing the engine. They are not published with the user docs.

The [technical specification](spec/README.md) says what the engine does and why.
These pages say where that lives in the source and how to change it, and link
into the spec rather than repeat it. How to build, test and write code is in
[development](../development/README.md).

Open the page that matches the change at hand. Each one is short enough to read
whole.

| Page                              | Covers                                                                           | Read before                                                     |
| --------------------------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| [Crates](crates.md)               | What each crate owns, the dependency direction, and where new code belongs.     | Adding a module, moving code, or adding a dependency.           |
| [Assets](assets.md)               | Assets, components and resources, the registry, and how an asset type is added. | Adding or changing an asset type or its fields.                 |
| [Systems](systems.md)             | Systems, gates, system tables, phases and declared access.                      | Adding a system or changing what runs in a tick.                |
| [Cook](cook.md)                   | The build side: authoring model, expansion, checks, compile and packing.        | Changing how `.jsonl` files and source files become blobs.      |
| [Rendering](rendering.md)         | Render prep, the backend seam, the render graph, device backends and shaders.   | Touching a render pass, a shader, or a backend.                 |
| [Dev tooling](dev-tooling.md)     | The `cn` CLI, the API and its verbs, sessions, hot reload, generated docs.      | Changing a `cn` command, an API tool, or hot reload.            |
| [Page agent](agent/README.md)     | The page's prompt: coordinator, planner, workers, writes, checks, undo, history. | Changing how a prompt from the page plans, writes or undoes.    |
| [Specification](spec/README.md)   | What the engine does and why: formats, execution model, every subsystem.        | Reasoning about behavior a page above only points to.          |

When a page here and the code disagree, the code wins; fix the page in the same
change.
