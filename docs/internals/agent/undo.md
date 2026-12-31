# Undo, history and files

## Undo and history

Undo uses no git, as a project need not be a repository. The journal
(`journal.rs`) keeps a record of what each prompt wrote (`records/RUN.json`) and
the contents its undo needs (`blobs/`, each named by its hash), in the per-user
folder.

Before a prompt first writes a file, what it holds is kept, or that there was
none. Before every write, the hash of what is about to be there is added to the
record, with the task and any folder made for it. Both are on the disk before
the file changes, so a server killed at any point leaves the file holding
something the record knows.

Undo puts back what each file held before the prompt, to the byte, and its Unix
permissions, all or nothing:

- It refuses, and names the files, when one holds something the prompt neither
  found nor left there. A worker's command that changed a file the prompt wrote
  counts too; a file only commands changed is in no record and is left.
- A file that something else changed between two of the prompt's writes is
  marked in the record, as the later write may leave nothing of that change to
  see, and Undo refuses it the same way.
- Each file is compared once more just before it is put back. One saved
  meanwhile stops the Undo there, with the files before it put back. An Undo
  that is cut off can be asked for again.
- Folders the prompt made are removed, unless something else is in them.

### How long undo is kept

The journal keeps the last 20 prompts, and of those only the ones that ended
within `undo_keep_days` (default 30; 0 keeps all 20). Older records go when a
prompt ends in the project, or when the page asks for `storage/usage`
(`kept.rs`), never as the server starts. Nothing is pruned in a project with a
record that does not read. Only the undo goes: the prompt stays in the history,
so later prompts still read what it asked and decided.

### History

`history.rs` keeps one record per prompt, in the per-user folder keyed by the
project's path: the `RunView` with its tasks, and each task's brief, which the
page is never sent. A task's `failed_checks` hold what each of its last 20
failed checks found, which shows what agents get wrong even in a task that ended
well. The last 100 prompts are kept, and the page lists the last 20.

The record is saved before the prompt's first write and after each task, so a
server that stops leaves a prompt to find. One that never ended reads as failed,
cut short. The next call about the folder with no prompt live in it marks it so
for good (`settle` in `mod.rs`), with the files each task changed, taken from
the undo record. It clears what was not yet moved into place and leaves the
project's files as they are.

`agent/status` lists the kept runs. For the ones a page shows alone, the latest
of all and the latest about each application, it says which files no longer
match what the run left (`changed_since`), when the run is undoable and not
dismissed. So the page offers no Undo that would be refused.

## The files agents made

`generated.rs` lists the files agents made in a project, in `generated.json` in
the [project's own folder](../spec/state-tree.md#81-root-resolution) among the
tools'. It is kept apart from the runs, as only the last of those are kept. Each
file is listed with the application its prompt was about and the hashes of what
agents left in it, which tell a file a person has changed since.

- A file is listed when the task that made it ends, however it ended. A task
  that changes a person's file lists nothing.
- A file leaves the list when an upload replaces it, or when it is found gone as
  a prompt starts or after an Undo.
- Once an application is deleted, or a new one starts in its file, what was made
  for it is no application's.
- The list does not follow a project that is moved, so its files are then taken
  for the person's.

## Deleting an app's assets

The page asks `apps/deletable` which files would go with an application, and
gives `apps/delete` back the `seen` it answered, which stands for those files
and their contents. The server works them out again and moves nothing when they
differ.

`going.rs` (in `console/apps/`) decides. A file goes when all of this holds:

- It is on the list of files agents made, and is the project's own: not a link,
  and not in a library.
- It was made for this application, or this one uses it and the one it was made
  for is no longer in the project or its archive.
- No file that stays names it. That covers every other `.jsonl` file of the
  project, included or not (except hidden ones and those in a folder with a
  `CACHEDIR.TAG`), the archived ones, and every file any of them includes,
  wherever it is.

When a file that stays cannot be read, or includes one that is not there, what
it uses is not known. Then none goes, and the dialog names that file. The
application can still be deleted alone, as can one that is a link or is reached
through one, whose assets never go with it.

`trashing.rs` moves the files, each at its path in the project, into one folder
in `.concinnity/trashing`, after writing there what is to be in it
(`restore.json`). They leave the list, and the folder goes to the system's
trash. When a file cannot be moved or the trash refuses the folder, all of them
go back.

Each time the page reads a project's applications it first asks `apps/put-back`,
which puts back whatever is in `.concinnity/trashing`: after a server that
stopped partway, or once the person took the folder out of the trash.

- It never replaces a file, except an empty one. When one is in the way, nothing
  of that folder moves, and the page names it.
- Such a folder can come with a project from anyone, so only `.jsonl`, shader
  and Markdown files go back, and only into the assets folder or the archive. A
  `.jsonl` file may also go directly into the project's folder. None goes into a
  hidden folder or through a link.
