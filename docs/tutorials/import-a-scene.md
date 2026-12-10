# From scene file to running app

This tutorial turns a downloaded scene and an HDR sky into a running app with
no hand-written `.jsonl` file. It uses the Amazon Lumberyard Bistro, but any
`.glb` or `.fbx` scene and `.hdr` sky work.

## Download the Bistro

Download the Bistro pack from NVIDIA's
[Open Research Content Archive](https://developer.nvidia.com/orca/amazon-lumberyard-bistro)
and unzip it into a new folder:

```sh
mkdir bistro
cd bistro
unzip ~/Downloads/Bistro_v5_2.zip
```

## Add the scene and the sky

```sh
concinnity add Bistro_v5_2/BistroExterior.fbx Bistro_v5_2/san_giuseppe_bridge_4k.hdr
```

This creates `app.jsonl` with an [AppConfig](../assets/AppConfig.md), a
[SceneImport](../assets/SceneImport.md) for the scene, and an
[EnvironmentMap](../assets/EnvironmentMap.md) for the sky. The cook fills in
everything else: meshes, materials, a camera, a window and a sun.
`concinnity list --expanded` shows the result.

## Run

```sh
concinnity run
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

- [Command line](../cli.md) lists every command and its options.
