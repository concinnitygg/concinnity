# Areas and writes

## Areas

Every file name the agents give or are given starts at the project's folder, as
an `Include` writes it. What they may reach is a **scope** (`agent/scope.rs`):
all of that folder, which may be a whole repository, but no writes in `.git` or
in what cn keeps for itself ([The file tools](roles.md#the-file-tools)).

An **area** is a folder of authored content, `assets/areas/<slug>/`, joined to
an application by one `Include` of its index file,
`assets/areas/<slug>/<slug>.jsonl`. It is named for what it holds (`market`,
`lamps`), so a later prompt finds it and changes it in place. Areas are how the
skill tells workers to lay files out, not a rule the server enforces:

- The worker writes the index file first and adds the `Include` after, so the
  hot reload never follows an `Include` to a missing file.
- Every `$id` in an area starts with `<slug>.`, so two areas seldom clash. An id
  declared twice is a problem the check finds.

A project with no application gets one when a first plan gives a `title`, as for
a prompt with `new`. The planner is told to give one only when the request is
for an application, so a request for code or docs makes none.

## Writes

A worker's `write`, `edit`, `delete` and `move` are allowed wherever the scope
allows. A refusal says why, and shows as a step. `delete` takes a file, never a
folder. `delete` and `move` refuse a link, since the Undo keeps a file's bytes;
a write through a link changes the file it leads to. `move` never replaces a
file: the rename itself refuses one (`atomic::rename_new`), so a file that
appears between the check and the move stays.

`writes.rs` makes every write of a prompt, the server's own included, in this
order:

1. **Compare.** It reads the file and compares it with what this agent last read
   or wrote there. The change is refused when the agent never read the file or
   it has changed since, and the agent is told to read it. A new or empty file
   needs no read. A `read` of a picture, or of a file that is no text or too
   large, notes its hash, so the agent may delete or move it but not write it.
2. **Record.** It keeps what the file holds and notes the change for the
   prompt's [Undo](undo.md#undo-and-history), on the disk. When that fails, the
   change is refused.
3. **Change.** It compares once more and makes the change. A write goes to a
   hidden file beside the target (`.NAME.cn-partial`) and is moved into place
   with the old one's permissions.

A server killed at any point leaves each path as it was or as it was to be, both
of which the record knows, so a restart repairs nothing and the Undo still
works.

A task's files are the ones it wrote this way, not those it only tried to. A
task that ends waits for a write in progress, and its agent makes none after.

### Files several tasks change

No file is reserved: tasks running at once, and the person, may change the same
one. Writes to one file are made one after another, each from its first
comparison to its move (`Writes::go`), so of two agents that read the same text
only the first may write. The second is refused, reads the file again and
changes what is there. A move locks both its paths, in one order, so two moves
cannot deadlock.

A person's edit during a prompt stays, with one gap: one saved between the last
comparison and the move is not seen and is written over.
