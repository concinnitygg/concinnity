<!-- Auto-generated - do not edit. -->

# StatHud

Requests the on-screen stats HUD: rows of [`TextLabel`](TextLabel.md) chips
with live engine stats, packed at the top-left of the window.

- `fps_label`: the average frame rate.
- `worst_frame_label`: the longest recent frame.
- `cpu_label`: CPU work per frame, excluding waits on the GPU.
- `gpu_label`: GPU time per frame.
- `allocs_label`: heap allocations per frame.
- `vram_label`: GPU memory use.
- `ram_label`: process resident memory.
- `streaming_label`: loads in flight.
- `ev_label`: the auto-exposure value.
- `edr_label`: the HDR panel's headroom.

A benchmarked run (one with a [`BenchmarkConfig`](BenchmarkConfig.md)) adds a
second row:

- `time_label`: how far the [`CameraTrack`](CameraTrack.md) has run.
- `phase_label`: the benchmark phase and progress.
- `api_label`: the graphics API.
- `resolution_label`: the render and output size, and the upscaler.
- `objects_label`: renderable objects in the scene.
- `draws_label`: CPU-issued draw calls.

A third row shows `speed_label`, the followed prop's speed from its
[`RollingDrive`](RollingDrive.md).

Chips whose stat is unavailable stay blank and take no room. The in-game
video settings show or hide the performance chips, and a `toggle_hud` action
hides the whole HUD. Developer readouts live on the [`DebugHud`](DebugHud.md).

A world with a [`MainMenu`](MainMenu.md) gets a `StatHud` by default. Declare
an [`EngineDefaults`](EngineDefaults.md) with `"hud": false` to leave it out.

```jsonl
["Font",{"$id":"hud_font","size_px":20}]
["TextLabel",{"$id":"fps_chip","font":"hud_font","scale":0.7,"color":[1,1,1],"background":[0,0.22,0.08,0.85],"padding":5}]
["StatHud",{"fps_label":"fps_chip"}]
```

## Parameters

- `fps_label`: A string. [`TextLabel`](TextLabel.md) that receives the frame-rate chip text. Optional.
- `worst_frame_label`: A string. [`TextLabel`](TextLabel.md) that receives the longest-frame chip text. Optional.
- `cpu_label`: A string. [`TextLabel`](TextLabel.md) that receives the CPU-time chip text. Optional.
- `gpu_label`: A string. [`TextLabel`](TextLabel.md) that receives the GPU-time chip text. Optional.
- `allocs_label`: A string. [`TextLabel`](TextLabel.md) that receives the heap-allocation chip text. Optional.
- `vram_label`: A string. [`TextLabel`](TextLabel.md) that receives the GPU-memory chip text. Optional.
- `ram_label`: A string. [`TextLabel`](TextLabel.md) that receives the host-memory (RSS) chip text. Optional.
- `streaming_label`: A string. [`TextLabel`](TextLabel.md) that receives the streaming chip text. Optional.
- `ev_label`: A string. [`TextLabel`](TextLabel.md) that receives the auto-exposure chip text. Optional.
- `edr_label`: A string. [`TextLabel`](TextLabel.md) that receives the HDR-headroom chip text. Optional.
- `time_label`: A string. [`TextLabel`](TextLabel.md) that receives the run-time chip text. Optional.
- `phase_label`: A string. [`TextLabel`](TextLabel.md) that receives the benchmark-phase chip text. Optional.
- `api_label`: A string. [`TextLabel`](TextLabel.md) that receives the graphics-API chip text. Optional.
- `resolution_label`: A string. [`TextLabel`](TextLabel.md) that receives the resolution chip text. Optional.
- `objects_label`: A string. [`TextLabel`](TextLabel.md) that receives the object-count chip text. Optional.
- `draws_label`: A string. [`TextLabel`](TextLabel.md) that receives the draw-call chip text. Optional.
- `speed_label`: A string. [`TextLabel`](TextLabel.md) that receives the speed chip text. Optional.
