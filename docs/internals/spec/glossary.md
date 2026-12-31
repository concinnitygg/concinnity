# Appendix B: glossary

**Asset.** A typed declaration in a `.jsonl` file, optionally identified by a `$id`.
The public authoring unit.

**Baked record.** A blob record whose bytes are the serialized runtime component,
not the authored args. Every record in a blob is baked.

**Blob.** A container image holding compiled world data. Blob 0 is the primary
blob and carries the metadata.

**Companion.** An asset the cook injects because another asset implies it (a text
label implies a window to draw it in).

**Component.** The runtime form of an asset, stored in a column and owned by an
entity.

**Cook.** The pipeline that turns an authored world and its source files into
blobs, and the act of running it.

**Decompose.** The load-time pass that turns each `Prop` into per-instance
components on its entity.

**Discriminant.** A component type's 8-bit tag, assigned by its position in the
registry. The blob tag and the in-memory component id.

**Froxel.** A frustum-aligned voxel: a screen tile by a depth slice. Used by light
clustering and volumetric fog.

**Gate.** The function that decides whether a system is present in a world, and
constructs it.

**History reset.** The once-per-frame invalidation of every temporal history after
a camera cut, scene change, or quality change.

**Injection.** The cook adding an asset the world did not declare. Always recorded
in the lock file.

**Op.** A recorded backend effect, produced by a system and replayed at submission.

**Payload.** An asset's compiled binary data, stored in a blob's payload section
and addressed by a locator.

**Reactive mask.** A per-pixel mask telling temporal passes where history is
unreliable (particles, glass, water).

**Resource (blob).** A compiled artifact addressed by a dense per-kind handle
rather than by entity.

**Resource (world).** A singleton value keyed by type, used for per-frame protocol
between systems.

**Reversed-Z.** The depth convention where near maps to 1 and far to 0, used for
every depth target.

**Scene group.** The blob content exclusively owned by one scene, used for deferred
decode and residency.

**Shadowing.** A world declaring its own copy of an asset a cook pass would
generate. The authored copy wins.

**Snapshot.** The owned, self-contained record of one frame's draw inputs, produced
by extraction and consumed by submission.

**State root.** The directory holding a project's or an application's state tree.

**Tier.** The GPU classification that selects the `Auto` quality preset.

**Wave.** A set of scheduled systems that neither conflict nor have an ordering
edge between them.
