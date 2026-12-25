// The tool's settings as the server describes them: the fields and the tabs
// they are on, and how a form for all projects or for one shows each.

import { COMPUTER_TAB } from "./routes";

// The scope of the settings that hold for all projects, beside a project's
// folder.
export const ALL_PROJECTS = "all";

export type FieldKind =
  | { type: "flag" }
  // On, off or unset.
  | { type: "switch" }
  | { type: "port" }
  // A whole number from 1 to `most`.
  | { type: "count"; most: number }
  // A whole number of days, from none.
  | { type: "days" }
  // The most of something, in `unit`, or unset for no limit.
  | { type: "limit"; unit: string }
  | { type: "choice"; options: { value: string; label: string }[] }
  | { type: "folder" }
  // One folder name, no path.
  | { type: "folder_name" }
  // Where each agent program is, by its id.
  | { type: "programs" };

// One setting, as the server declares it.
export interface Field {
  name: string;
  label: string;
  description: string;
  kind: FieldKind;
  // What leaving it unset means, empty for one that always has a value.
  unset: string;
  // Whether a running server takes a change at once.
  live: boolean;
  tab: string;
  // Whether a project can set its own, or it alone sets it.
  scope: "user" | "project" | "project_only";
  // Whether it is the tool's own, or what apps get when they do not choose,
  // or the most they get.
  role: "own" | "default" | "limit";
}

export interface Tab {
  id: string;
  title: string;
}

// The page's own tabs, after the server's. Neither is a form of settings.
export const FOLDERS_TAB: Tab = { id: "folders", title: "Folders" };
export const COMPUTER: Tab = { id: COMPUTER_TAB, title: "This computer" };
export const OWN_TABS = [FOLDERS_TAB, COMPUTER];

export interface Described {
  // The file they are kept in, or null when there is nowhere to keep them.
  path: string | null;
  // That file as a person reads it, the home folder as `~`.
  shown: string | null;
  tabs: Tab[];
  fields: Field[];
  values: Record<string, unknown>;
  // The fields a project sets itself.
  overridden: string[];
  // The limits a project asks to raise, by name, which stay at the person's.
  held: Record<string, unknown>;
  // What to say of a project's file that holds what is not a project's to set.
  ignored: string | null;
}

// A part of a tab, with the fields under its heading.
export interface Section {
  heading: string | null;
  note: string | null;
  fields: Field[];
}

const DEFAULTS = { heading: "Defaults", note: "Used when the app doesn't choose its own." };
const LIMITS = {
  heading: "Limits",
  note: "Caps every app you run here. An app that asks for more gets this much.",
};

// The fields of tab `tab`, with what apps are given and held to apart from each
// other where the tab has both.
export function sectionsOf(fields: Field[], tab: string): Section[] {
  const on = fields.filter((field) => field.tab === tab);
  const limits = on.filter((field) => field.role === "limit");
  if (limits.length === 0) return [{ heading: null, note: null, fields: on }];
  return [
    { ...DEFAULTS, fields: on.filter((field) => field.role !== "limit") },
    { ...LIMITS, fields: limits },
  ];
}

// How a field stands in a form for `scope`: editable, with the project's own
// value over the one for all projects, or not a project's to set.
export type Standing = "editable" | "overridden" | "user-only";

export function standingOf(field: Field, scope: string, overridden: string[]): Standing {
  if (scope === ALL_PROJECTS) return "editable";
  if (field.scope === "user") return "user-only";
  return overridden.includes(field.name) ? "overridden" : "editable";
}

// The whole number a field from `least` to `most` keeps of what was typed in
// it: the nearest one it takes, or null when that is no number.
export function wholeNumber(text: string, most: number, least = 1): number | null {
  const typed = text.trim() === "" ? NaN : Number(text);
  return Number.isFinite(typed) ? Math.min(Math.max(Math.round(typed), least), most) : null;
}

// What a number field from `least` to `most` holds once it is left with `text`
// typed: what it `had` when that is no number, and null when it was emptied and
// `clears`. A browser gives what is no number as empty text, and says so by
// calling it `bad`.
export function numberLeft(
  text: string,
  { bad, had, most, clears, least = 1 }: { bad: boolean; had: number | null; most: number; clears: boolean; least?: number },
): number | null {
  if (bad) return had;
  if (text === "" && clears) return null;
  return wholeNumber(text, most, least) ?? had;
}

// Why a limit a project asks to raise is not what it asks, or null when it is.
export function heldNote(described: Described, name: string): string | null {
  if (!(name in described.held)) return null;
  return `A project can't raise your limit for all projects, so ${String(described.values[name])} is used.`;
}

// What the settings hold a session to, for its badge, or null when nothing
// does.
export function cappedNote(capped: string[] | undefined): string | null {
  const names = (capped ?? []).map((name) => CAPS[name] ?? name);
  return names.length > 0 ? `Held back: ${names.join(", ")}` : null;
}

const CAPS: Record<string, string> = {
  limit_fps: "frame rate",
  max_memory_mb: "memory",
  job_threads: "worker threads",
};
