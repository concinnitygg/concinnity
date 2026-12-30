// What the page keeps with each entry of the tab's history, which outlives a
// reload: a name for it, and for the settings dialog the page it was opened
// over and the folder opened from it since. The dialog has one entry, whichever
// tab it is on, so Back closes it.

import { HOME, SETTINGS, folderOf, within } from "./routes";

export interface Entry {
  id: string;
  // The address of the page the settings were opened over, or null for any
  // other entry, and for settings opened by their own address.
  under: string | null;
  // The id of the folder last opened from the settings, or null for none.
  opened: string | null;
}

export interface Place {
  path: string;
  entry: Entry;
}

// The entry `state` holds, or null when the page did not write it.
export function entryOf(state: unknown): Entry | null {
  const { id, under, opened } = (state ?? {}) as Partial<Entry>;
  if (typeof id !== "string") return null;
  return { id, under: stringOrNull(under), opened: stringOrNull(opened) };
}

function stringOrNull(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}

// The address of the page shown at `place`: under the settings, the one they
// were opened over.
export function pageAt({ path, entry }: Place): string {
  return within(path, SETTINGS) ? (entry.under ?? HOME) : path;
}

// The id of the folder open at `place`, or null when it names none: under the
// settings, the one opened from them, else that of the page they are over.
export function folderAt(place: Place): string | null {
  return place.entry.opened ?? folderOf(pageAt(place));
}

// The place going from `from` to `path` leads to, and whether it takes the
// entry of `from`. `id` names the entry if it is a new one.
export function placeAfter(from: Place, path: string, id: string): Place & { replaces: boolean } {
  if (!within(path, SETTINGS)) return { path, entry: { id, under: null, opened: null }, replaces: false };
  if (within(from.path, SETTINGS)) return { path, entry: from.entry, replaces: true };
  return { path, entry: { id, under: from.path, opened: null }, replaces: false };
}
