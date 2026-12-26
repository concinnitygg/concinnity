# Turn a scene file into a running app

This tutorial turns a downloaded scene and an HDR sky into a running app with
no hand-written `.jsonl` file. It uses the Amazon Lumberyard Bistro, but any
`.glb` or `.fbx` scene and `.hdr` sky work.

## Download the Bistro

Download the Bistro pack from NVIDIA's
[Open Research Content Archive](https://developer.nvidia.com/orca/amazon-lumberyard-bistro)
and unzip it into the `assets` folder of a new project. Everything a project
authors goes in that folder:

```sh
mkdir -p bistro/assets
cd bistro
unzip ~/Downloads/Bistro_v5_2.zip -d assets
```

## Add the scene and the sky

```sh
cn add assets/Bistro_v5_2/BistroExterior.fbx assets/Bistro_v5_2/san_giuseppe_bridge_4k.hdr
```

This creates `assets/bistro.jsonl`, named after the folder, with an
[AppConfig](../assets/AppConfig.md), a [SceneImport](../assets/SceneImport.md)
for the scene, and an [EnvironmentMap](../assets/EnvironmentMap.md) for the sky. The cook fills in
everything else: meshes, materials, a camera, a window and a sun.
`cn list --expanded` shows the result.

## Run

```sh
cn run
```

The first run imports every mesh and texture, so it takes the longest. Click
in the window to look around, and fly with the keys below. Escape releases the
mouse.

| Key        | Move                       |
| ---------- | -------------------------- |
| W, A, S, D | Forward, left, back, right |
| Space      | Up                         |
| Ctrl       | Down                       |
| Shift      | Faster                     |

## Next steps

- [Assets](../assets/index.md) lists every asset type, so you can add lights,
  props or UI to `assets/bistro.jsonl` with `cn add`.
- [Command line](../cli.md) lists every command and its options.
- [Make a first-person orb hunt with Claude Code](claude-orb-hunt.md) has a
  coding agent build an app from a prompt.
