// The page's addresses: a project folder's home page and the one a new
// application is asked for on there, an application's own, and the settings
// dialog, with a tab's under it. The bare forms of the first two name no
// folder, and stand for the open one's.

export const HOME = "/";
export const NEW = "/new";
export const SETTINGS = "/settings";
const PROJECT = "/project";

// The settings tabs the page links to: the agent's, which the server declares,
// and the page's own for the machine and the server.
export const AGENT_TAB = "agent";
export const COMPUTER_TAB = "computer";

export function within(path: string, root: string): boolean {
  return path === root || path.startsWith(`${root}/`);
}

// The home page of `folder`, by the id the server gives it, and the page a new
// application is asked for on there. With no folder open they name none.
export function homePath(folder: string | null): string {
  return folder === null ? HOME : `${PROJECT}/${encodeURIComponent(folder)}`;
}

export function newPath(folder: string | null): string {
  return folder === null ? NEW : `${homePath(folder)}${NEW}`;
}

export function settingsPath(tab: string): string {
  return `${SETTINGS}/${encodeURIComponent(tab)}`;
}

// The settings tab `path` names, or null when it names none.
export function settingsTab(path: string): string | null {
  return within(path, SETTINGS) ? decoded(path.slice(SETTINGS.length + 1)) : null;
}

// What a folder's own address names: the folder, or null for the open one, and
// whether it is the page a new application is asked for on.
export interface FolderRoute {
  folder: string | null;
  asksNew: boolean;
}

// The folder's page `path` is the address of, or null when it is another's.
export function folderRoute(path: string): FolderRoute | null {
  if (path === HOME || path === NEW) return { folder: null, asksNew: path === NEW };
  const asksNew = path.endsWith(NEW);
  const home = asksNew ? path.slice(0, -NEW.length) : path;
  const parts = home.split("/");
  if (parts.length !== 3 || `/${parts[1]}` !== PROJECT) return null;
  const folder = decoded(parts[2]);
  return folder === null ? null : { folder, asksNew };
}

// What an application's address names: its folder, by the id the server gives
// it, and the file that declares it.
export interface AppRoute {
  folder: string;
  file: string;
}

export function appPath(folder: string, file: string): string {
  return `/app/${encodeURIComponent(folder)}/${encodeURIComponent(file)}`;
}

// The application `path` is the address of, or null when it is another's.
export function appRoute(path: string): AppRoute | null {
  const parts = path.split("/");
  if (parts.length !== 4 || parts[0] !== "" || parts[1] !== "app") return null;
  const folder = decoded(parts[2]);
  const file = decoded(parts[3]);
  return folder && file ? { folder, file } : null;
}

// The id of the folder `path` names, or null when it names none.
export function folderOf(path: string): string | null {
  return (appRoute(path) ?? folderRoute(path))?.folder ?? null;
}

// The address to show in place of `path` while `open` is the open folder: one
// that names no folder takes that one's, and one that is no page's the home
// page's.
export function settled(path: string, open: string | null): string {
  if (within(path, SETTINGS) || folderOf(path) !== null) return path;
  return folderRoute(path)?.asksNew ? newPath(open) : homePath(open);
}

// A part of an address as it was before it was encoded, or null for one that is
// empty or that this page did not write.
function decoded(part: string): string | null {
  try {
    return decodeURIComponent(part) || null;
  } catch {
    return null;
  }
}
