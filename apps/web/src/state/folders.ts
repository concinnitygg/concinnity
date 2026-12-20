// The project folders as the server lists them, keyed by the id it gives each,
// not by path, and which one the page has open.

export interface Folder {
  // The same for as long as the folder's path is.
  id: string;
  path: string;
  name: string;
  // The folder it is in, empty for a drive's top folder.
  parent: string;
  // The server started in it, so it stays on the list.
  started: boolean;
  // Taking it off the settings takes it off the list.
  removable: boolean;
}

// What `projects/add` answers: the folder added, and the list it is now on.
export interface Added {
  folder: Folder;
  folders: Folder[];
}

// What `projects/pick` answers.
export type Picked =
  | ({ outcome: "added" } & Added)
  | { outcome: "cancelled" }
  // No folder dialog can open on the server's machine.
  | { outcome: "unavailable"; why: string };

// Where the page keeps the id of the folder last open, across reloads.
export const OPEN_FOLDER_KEY = "concinnity.open-folder";

// The folder open: the one asked for while it is listed, else the one the
// server started in, else the first.
export function openFolder(folders: Folder[], asked: string | null): Folder | null {
  return (
    folders.find((folder) => folder.id === asked) ??
    folders.find((folder) => folder.started) ??
    folders[0] ??
    null
  );
}
