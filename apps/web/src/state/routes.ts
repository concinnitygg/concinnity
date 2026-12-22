// The page's addresses: the home page, an application's own, and the settings
// dialog, with a tab's under it.

export const HOME = "/";
export const SETTINGS = "/settings";

// The settings tabs the page links to: the agent's, which the server declares,
// and the page's own for the machine and the server.
export const AGENT_TAB = "agent";
export const COMPUTER_TAB = "computer";

// The tutorials, on the site.
export const HELP = "https://concinnity.gg/docs/tutorials/";

// The id of the prompt's text box, which New app puts the cursor in.
export const PROMPT_ID = "prompt";

export function within(path: string, root: string): boolean {
  return path === root || path.startsWith(`${root}/`);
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
  try {
    const folder = decodeURIComponent(parts[2]);
    const file = decodeURIComponent(parts[3]);
    return folder && file ? { folder, file } : null;
  } catch {
    // Not an address `appPath` wrote.
    return null;
  }
}
