# 1. Overview

Concinnity is an asset-driven engine. An application is a declarative list of
assets describing what exists (cameras, lights, geometry, materials, UI,
behaviors, audio) and the engine runs it. Building an application is mostly a
matter of saying what is in it.

The lifecycle has three phases:

```mermaid
flowchart LR
    A[".jsonl assets<br/>+ source files"] -->|build| B["cook pipeline"]
    B --> C["compiled blobs<br/>+ cook-lock.json"]
    C -->|run| D["runtime"]
    C -->|export| E["distributable bundle"]
    E --> F["player"]
    D --> G["frames"]
    F --> G
```

1. **Author.** Assets are written as line-oriented JSON ([section 5](authoring-format.md)), by hand,
   through the CLI, or programmatically. A file that declares an `AppConfig` is
   an application.
2. **Cook.** The build expands, validates, and compiles an application and
   every source file it references into binary blobs (sections [6](cook-pipeline.md) and [7](compiled-format.md)).
3. **Run.** The runtime loads the blobs, constructs the systems the content
   implies, and steps them in a fixed-timestep loop while a GPU backend renders
   each frame (sections [9](start-up.md) to [21](streaming.md)).

A development session can skip the on-disk blobs: `cn run -f` cooks a file in
memory and runs it directly.
