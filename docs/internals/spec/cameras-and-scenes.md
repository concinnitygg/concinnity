# 17. Cameras and scenes

## 17.1 Cameras

`Camera3D` defines field of view, near plane, optional view distance, pose, and a
controller. A camera move can be marked as a cut so temporal history resets.

| Controller     | Behavior                                                                                                                                         |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| First-person   | Mouse look and movement intent fed to the player capsule; a 6-degree-of-freedom free-fly mode bypasses physics, with optional bounds.            |
| Third-person   | Orbits a skinned character, steers camera-relative, writes smoothed speed to an animation parameter, drives by root motion or directly, and pulls in when a probe ray finds an occluder. |
| Camera track   | Two independent lists on one fixed-tick clock: travel legs (direction, distance, speed or duration, easing, cut, segment label) and turn legs (absolute yaw and pitch, rate or duration, easing, cut). Tick-counted, so playback is bit-identical across hosts. |

`CameraShot` is a build-time preset a scene can activate.

## 17.2 Scenes and screens

A `Scene` is a named group of content. A prop's scene membership determines which
scene it belongs to; props with no scene are in every scene. The first declared
scene is active at start. Scene changes come from actions and behaviors with a cut
or fade-to-black transition, and may activate a camera shot.

Screens are a separate concept: an overlay stack for UI that may pause the world
([section 20](user-interface.md)). Scenes change which world content is visible and resident.

Scene residency is described in [section 21.4](streaming.md#214-scene-residency).
