# 28. Distribution

## 28.1 Export

`cn export` packages a cooked world into a distributable app:

1. **Pre-flight.** The target platform must be this platform, the player binary
   must exist, and its backend must match the one this CLI cooks for.
2. **Cook.** The normal cook, reusing the cache.
3. **Assemble.** Copy the prebuilt player beside a `data/` directory, in the
   layout the player resolves relative to its executable. `data/` holds the
   world's blobs (`0`, `1`, ...) and `shaders`, every engine shader compiled
   ahead of time for the player's graphics APIs and, for Metal, a metallib for
   each program of the world's own shaders ([13.3](shaders.md#133-world-shaders)).
4. **Package.** A macOS bundle is a `.app` (optionally in a `.dmg`); elsewhere a
   folder. The result is archived to a `.zip` by default.

The player is copied, never compiled, so packaging needs no compiler toolchain.
Neither the cook cache nor a runtime cache ships: the compiled shaders an app
needs travel in its blobs and `data/shaders` ([13.2](shaders.md#132-production-and-caching), [13.3](shaders.md#133-world-shaders)).

The page's Export (`export`) runs in a process of its own, with a
build folder of its own, so canceling it is immediate and no other build of the app
mixes with it. Each export makes a new numbered folder in the export folder and
replaces nothing. The folder's name says it is unfinished until the last step renames
it. An export that fails or is canceled takes its folder with it; one cut off with
the server leaves it there. The project is held while the export runs: no prompt
starts, and no app or file is changed through the page.

## 28.2 The backend stamp

A player consumes shaders in exactly one format, fixed by its compiled backend. The
CLI and the player are built independently, so a DirectX-built CLI could sit beside
a Vulkan-built player. The player embeds a fixed marker plus its shader platform key,
and export scans for it and refuses a mismatch.

## 28.3 Runtime resolution

The player anchors its state root to its own executable, not the working directory,
so it finds its data whether double-clicked, launched from a shell, or run inside a
macOS bundle (where the root is `Contents/Resources/`). Inside the root the world is
the `data/` directory. A single positional argument overrides that, naming a blob
file or directory; it moves only what is read, never where the app writes. A
single blob file whose world reports overflow blobs is refused with a message
naming the fix.
