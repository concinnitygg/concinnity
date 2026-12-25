// What of the files agents made goes to the trash with an application, as
// `apps/deletable` reports it, and what the page says of it.

export interface Deletable {
  // How many files go, and how many of them someone changed since an agent did.
  files: number;
  edited: number;
  folders: { folder: string; files: number }[];
  // How many more stay, by what uses them.
  shared: { by: string; files: number }[];
  // What tells the server which files were shown.
  seen: string;
  blocked: null;
  // Whether saves go to the trash with it: those its runs kept, unless its
  // other copy, in the project or the archive, shares them.
  saves: boolean;
}

// Why none can go when what the project's other files use is not known.
export interface Blocked {
  blocked: string;
  saves?: boolean;
}

const count = (files: number) => `${files} ${files === 1 ? "file" : "files"}`;

// What stands under the choice to delete an application's assets too: how many
// go, or why none can.
export function deletableLine(found: Deletable | Blocked | null): string {
  if (!found) return "Looking for the files agents made for it.";
  if (found.blocked !== null) return `This can't be done now, as other files may use them: ${found.blocked}.`;
  if (found.files > 0) return `${count(found.files)} agents made for it. Files you added stay.`;
  return found.shared.length > 0
    ? "Everything agents made for it is used elsewhere, so there is nothing to delete with it."
    : "No files are listed as made by agents for this app, so there is nothing to delete with it.";
}

// What else to know of the files that go: those changed by hand, and those that
// stay for others.
export function deletableNotes({ edited, shared }: Deletable): string[] {
  const notes = shared.map(({ by, files }) => `${files} more ${files === 1 ? "stays" : "stay"} because ${by} uses ${files === 1 ? "it" : "them"}.`);
  if (edited > 0) notes.unshift(`${edited} of these ${edited === 1 ? "was" : "were"} changed by hand since.`);
  return notes;
}

// How `apps/put-back` left the files of deleted applications that were on their
// way to the trash or taken out of it.
export interface PutBack {
  in_the_way: string[];
  failed: string | null;
}

// What to tell the person of files that did not go back, or null when all did.
export function putBackNote({ in_the_way, failed }: PutBack): string | null {
  if (failed) return `A deleted app's files could not be put back: ${failed}`;
  if (in_the_way.length === 0) return null;
  return `A deleted app's files are waiting in .concinnity/trashing to go back, but these are in their place: ${in_the_way.join(", ")}. Move or rename them, or delete that folder.`;
}

// Sent on the window once an application is in the trash, with where its saves
// still are when they did not go with it, or null.
export const SAVES_KEPT = "concinnity:saves-kept";

// What to tell the person of saves that did not go to the trash.
export function savesKeptNote(app: string, kept: string): string {
  return `${app} is in the Trash, but its saves are not. They are still in ${kept}`;
}
