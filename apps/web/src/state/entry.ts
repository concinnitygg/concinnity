// What the page keeps with each entry of the tab's history, which outlives a
// reload: a name for it, and for the settings dialog the page it was opened
// over. The dialog has one entry, whichever tab it is on, so Back closes it.

import { HOME, SETTINGS, within } from "./routes";

export interface Entry {
  id: string;
  // The address of the page the settings were opened over, or null for any
  // other entry, and for settings opened by their own address.
  under: string | null;
}

export interface Place {
  path: string;
  entry: Entry;
}

// The entry `state` holds, or null when the page did not write it.
export function entryOf(state: unknown): Entry | null {
  const { id, under } = (state ?? {}) as Partial<Entry>;
  return typeof id === "string" ? { id, under: typeof under === "string" ? under : null } : null;
}

// The address of the page shown at `place`: under the settings, the one they
// were opened over.
export function pageAt({ path, entry }: Place): string {
  return within(path, SETTINGS) ? (entry.under ?? HOME) : path;
}

// The place going from `from` to `path` leads to, and whether it takes the
// entry of `from`. `id` names the entry if it is a new one.
export function placeAfter(from: Place, path: string, id: string): Place & { replaces: boolean } {
  if (!within(path, SETTINGS)) return { path, entry: { id, under: null }, replaces: false };
  if (within(from.path, SETTINGS)) return { path, entry: from.entry, replaces: true };
  return { path, entry: { id, under: from.path }, replaces: false };
}
