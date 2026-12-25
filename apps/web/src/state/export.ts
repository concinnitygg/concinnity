// The export going on or the last one, as the server tells it, and what the
// page says of it: one app is exported at a time, and the project it is in is
// left as it is until that ends.

import { isLive, type RunView } from "./agent";
import type { StatusLine, StatusState } from "./status";

// An export as `export/status` reports it.
export interface ExportView {
  // The run of status lines it reports its progress under.
  run: number;
  // The project's folder, and the file of the app as the project names it.
  folder: string;
  file: string;
  name: string;
  state: StatusState;
  // The folder it made, once done.
  path: string | null;
  // Why it failed.
  error: string | null;
}

// What `export/options` says an export would make, and the folder it goes in.
export interface ExportOptions {
  // The system it is for: this machine's.
  target: string;
  folder: string;
}

// Why nothing changes a project while an app in it is exported.
export const WAIT_FOR_EXPORT = "An app in this project is being exported. Wait until that ends.";

// `WAIT_FOR_EXPORT` while an app in `folder` is being exported, else null.
export function exportWait(view: ExportView | null, folder: string | null): string | null {
  return view?.state === "running" && view.folder === folder ? WAIT_FOR_EXPORT : null;
}

// The export of the app in `file` of `folder`, or null when the one there is
// is another's.
export function exportOf(view: ExportView | null, folder: string, file: string): ExportView | null {
  return view?.folder === folder && view.file === file ? view : null;
}

// Why an app in `folder` cannot be exported now, or null when it can.
export function exportBlocked(
  view: ExportView | null,
  runs: Record<string, RunView>,
  folder: string,
): string | null {
  if (view?.state === "running") return `${view.name} is being exported. This can start once that ends.`;
  const prompting = Object.values(runs).some((run) => run.folder === folder && isLive(run.state));
  return prompting ? "A prompt is changing this project. This can start once it ends." : null;
}

// The latest line of an export's progress, or null before it has one.
export function exportLine(view: ExportView, statuses: StatusLine[]): StatusLine | null {
  return statuses.findLast((line) => line.run === view.run) ?? null;
}

const SYSTEMS: Record<string, string> = { macos: "macOS", windows: "Windows", linux: "Linux" };

// The system an export is for, as a person knows it.
export function targetName(target: string): string {
  return `${SYSTEMS[target] ?? target} (this computer)`;
}

// What the button that shows a folder says, as the system words it.
export function showLabel(target: string | undefined): string {
  if (target === "macos") return "Show in Finder";
  if (target === "windows") return "Show in File Explorer";
  return "Open folder";
}

// `path` as a person reads it: from the project's own folder on when it is in
// `folder`, as `my-project/dist`, else whole.
export function shortPath(folder: string, path: string): string {
  const parts = (text: string) => text.split(/[\\/]+/).filter(Boolean);
  const [root, full] = [parts(folder), parts(path)];
  const inside = root.length > 0 && root.every((part, i) => full[i] === part);
  return inside ? full.slice(root.length - 1).join("/") : path;
}
