# 14. Physics

Physics is the engine's own rigid-body simulator, run on the fixed tick.

## 14.1 Pipeline

Each step: refresh bounds, broadphase, narrowphase (contact manifolds), match
contacts to the previous step for warm starting, build islands, solve contacts and
joints together, continuous collision, then sensor and impact reports.

## 14.2 Solver

- **Sequential impulses over substeps** (4 by default): integrate velocity with
  gravity, solve constraints, integrate position.
- **Soft contacts** as an implicit spring defined by frequency and damping ratio
  (30 Hz, damping 10). Each biased pass is followed by an unbiased relax pass;
  restitution applies afterwards from the pre-step approach speed above a speed
  threshold.
- **Warm starting** per contact feature.
- **Block solving:** a manifold's normal constraints are solved together, so an
  impact on one corner does not throw the body.
- **Joints** solve in the same loop (60 Hz, damping 0.5).
- **Slop and margins:** linear slop 0.005, speculative margin 0.02, maximum push
  velocity 3.

## 14.3 Collision

- **Broadphase:** single-axis sweep-and-prune over fat (margin-padded) bounds,
  with an insertion sort over the nearly sorted array and pair order re-sorted by
  body slot for determinism.
- **Shapes:** box, sphere, capsule, and fixed heightfield terrain (or a flat floor
  plane when no terrain is declared).
- **Narrowphase:** dedicated routines for every convex pair; box-box uses a
  15-axis separating-axis test with face clipping (up to 4 points) and a slight
  face-axis preference to keep resting contacts stable. Heightfield contacts test
  per triangle.
- **Continuous collision:** conservative advancement along the translational
  sweep clamps fast bodies half the speculative margin short of the surface. It
  does not catch tunneling caused by rotation.
- **Layers:** 32-bit membership and filter masks; four built-in layers (world,
  prop, character, trigger) plus up to 28 custom ones, with symmetric no-collide
  pairs.

## 14.4 Bodies, joints, and sleeping

Bodies are dynamic, kinematic, or static. Joints are fixed, revolute (axis,
limits, motor), spherical, and prismatic (axis, limits, motor); a motor is a target
velocity with a maximum force. Islands are found by union-find and sleep only when
every member has been still (linear 0.05, angular 0.1) for half a second. A body can
start asleep and be woken by a behavior.

## 14.5 Characters

The character controller is a kinematic capsule resolved by sweeps, not by the
solver. It slides along one plane or the crease of two, refuses slopes steeper
than its limit, steps up ledges below its step height, and snaps to ground when
stepping off a lip. The first-person player and third-person characters both use
it; animated characters move by root-motion displacement plus gravity.

**Interaction.** On the interact input, the nearest carriable prop within reach
and inside a facing cone is picked up and held in front of the camera; dropping it
throws it with an initial velocity.

## 14.6 Sensors, events, and queries

- **Trigger volumes** measure overlap exactly, re-measure only when a body moved,
  and catch a fast body crossing the whole region in one step with a swept test.
  They report enter and exit, filtered to the player, props, or any body, and never
  block queries or characters.
- **Contact and impact events** gate on the force a pair actually carried and
  report one hit per pair at its deepest point, with a per-pair cooldown; impacts
  can play a sound ([section 18](audio.md)).
- **Queries:** raycasts and shape casts (nearest hit, ties broken by body slot),
  without allocation. Probes for IK foot placement, audio occlusion, and
  third-person camera collision are answered one tick late.

## 14.7 Interpolation and parallelism

Render transforms blend the previous and current poses by the frame's `alpha`:
positions linearly, rotations spherically. Broadphase, narrowphase, and the solver
(by island) fan out across the job pool, with results bit-identical regardless of
worker count.
