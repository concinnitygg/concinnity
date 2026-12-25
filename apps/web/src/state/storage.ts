// What Concinnity keeps on this machine's disk, as the server measures it, and
// how the settings show it: the bars, the rows, and what each button clears.

import { fmtBytes } from "../utils";

export interface Saves {
  // The app's file, as its project names it.
  app: string;
  bytes: number;
}

// What is kept for one project.
export interface ProjectUse {
  // Its folder, when what is kept says whose it is.
  folder: string | null;
  // How that folder stands: `missing` when nothing is at its path, as when
  // its disk is not attached, `unknown` when no record says whose this is,
  // and `unchecked` when it could not be looked at, so it may be there.
  state: "there" | "missing" | "unknown" | "unchecked";
  bytes: number;
  // How the server names what its builds and runs keep, and its prompts.
  outputs: string | null;
  kept: string | null;
  // What the next build or run makes again.
  build: number;
  saves: Saves[];
  // What its past prompts keep, how many there are, and how many can be undone.
  undo: number;
  prompts: number;
  undoable: number;
}

export interface Usage {
  // Concinnity's own folder.
  folder: string;
  // The disk it is on, or null when the system does not say.
  disk: { total: number; free: number } | null;
  // All the folder holds.
  bytes: number;
  projects: ProjectUse[];
  versions: { name: string; bytes: number; running: boolean }[];
  downloads: number;
  other: number;
}

// What a button clears, as the server takes it.
export type Clear =
  | { what: "build"; outputs: string }
  | { what: "saves"; outputs: string; app: string }
  | { what: "undo"; kept: string }
  | { what: "project"; outputs?: string; kept?: string };

// One kind of what the folder holds. `id` picks its color.
export interface Part {
  id: "build" | "saves" | "undo" | "versions" | "downloads" | "other";
  label: string;
  bytes: number;
}

// The folder's use by kind, the kinds that hold nothing left out.
export function partsOf(usage: Usage): Part[] {
  const sum = (of: (project: ProjectUse) => number) => usage.projects.reduce((all, project) => all + of(project), 0);
  const build = sum((project) => project.build);
  const saves = sum((project) => project.saves.reduce((all, { bytes }) => all + bytes, 0));
  const undo = sum((project) => project.undo);
  const versions = usage.versions.reduce((all, { bytes }) => all + bytes, 0);
  const parts: Part[] = [
    { id: "build", label: "Build caches", bytes: build },
    { id: "saves", label: "Saves", bytes: saves },
    { id: "undo", label: "Undo history", bytes: undo },
    { id: "versions", label: "Installed versions", bytes: versions },
    { id: "downloads", label: "Downloaded tools", bytes: usage.downloads },
    // What no row counts: the settings, the apps' pictures and the like.
    { id: "other", label: "Other", bytes: Math.max(0, usage.bytes - build - saves - undo - versions - usage.downloads) },
  ];
  return parts.filter((part) => part.bytes > 0);
}

// How wide `bytes` of `total` is drawn, as a percentage: at least a sliver, so
// a small part is still seen.
export function share(bytes: number, total: number): number {
  if (total <= 0 || bytes <= 0) return 0;
  return Math.min(100, Math.max(0.5, (bytes / total) * 100));
}

// The disk in a line: what Concinnity uses and what is free.
export function diskLine(usage: Usage): string {
  const used = `Concinnity uses ${fmtBytes(usage.bytes)}`;
  return usage.disk ? `${used}. ${fmtBytes(usage.disk.free)} of ${fmtBytes(usage.disk.total)} is free.` : `${used}.`;
}

// A project's name: the last part of its folder.
export function projectName(project: ProjectUse): string {
  const parts = (project.folder ?? "").split(/[\\/]/).filter(Boolean);
  return parts[parts.length - 1] ?? "Unknown project";
}

// What a project's past prompts keep, in a line.
export function undoLine(project: ProjectUse): string {
  if (project.prompts === 0) return "no past prompts";
  const prompts = project.prompts === 1 ? "1 past prompt" : `${project.prompts} past prompts`;
  if (project.undoable === 0) return `${prompts}, none can be undone`;
  return `${prompts}, ${project.undoable} can still be undone`;
}

// What clearing `clear` of `project` does, said before it is done.
export function clearNote(clear: Clear, project: ProjectUse): string {
  const name = projectName(project);
  switch (clear.what) {
    case "build":
      return `Clear the build cache of ${name}? Its apps take longer to open the next time, while it is built again.`;
    case "saves":
      return `Delete the saves of ${clear.app}? They can't be brought back. The app starts from the beginning the next time it runs.`;
    case "undo":
      return `Clear the undo history of ${name}? Its past prompts stay listed, but none of them can be undone.`;
    case "project":
      return `If ${project.folder} is on a drive that isn't connected, connect it instead. This deletes its build cache, saves, app settings and past prompts for good.`;
  }
}

// Where what is kept for a project sits in Concinnity's folder `folder`, said
// of one no button clears.
export function keptIn(project: ProjectUse, folder: string): string {
  const at = [project.outputs && `projects/${project.outputs}`, project.kept && `agent/${project.kept}`].filter(Boolean);
  return `Nothing says which project this is kept for, and that project may still be there, so it isn't cleared from here. It is in ${at.join(" and ")} under ${folder}.`;
}

// What to say beside a project's name of how its folder stands, or null.
export function stateNote(project: ProjectUse): string | null {
  switch (project.state) {
    case "missing":
      return "Folder not found";
    // Its name says so already.
    case "unknown":
      return null;
    case "unchecked":
      return "Folder can't be read";
    case "there":
      return null;
  }
}

// Whether what is kept for a project goes whole, not a part at a time: its
// folder is not found.
export function goesWhole(project: ProjectUse): boolean {
  return project.state === "missing";
}

// What the button that clears `clear` says, before and while it does.
export function clearLabel(clear: Clear): string {
  if (clear.what === "saves") return "Delete";
  return clear.what === "project" ? "Remove" : "Clear";
}

// What tells two things to clear apart.
export function clearKey(clear: Clear): string {
  return [clear.what, "outputs" in clear ? clear.outputs : "", "kept" in clear ? clear.kept : "", "app" in clear ? clear.app : ""].join(
    "\n",
  );
}

// What tells two projects' rows apart.
export function projectKey(project: ProjectUse): string {
  return `${project.outputs ?? ""} ${project.kept ?? ""}`;
}

// Everything kept for a project whose folder is gone.
export function wholeOf(project: ProjectUse): Clear {
  return {
    what: "project",
    ...(project.outputs ? { outputs: project.outputs } : {}),
    ...(project.kept ? { kept: project.kept } : {}),
  };
}
