// The pinned third-party components as `vendor-list` reports them, and what
// the settings page offers for each.

import { callTool, type Reply } from "../api/client";

export interface License {
  name: string;
  url: string;
  // Whether the terms are an agreement to accept before downloading.
  agreement: boolean;
}

export type Installed =
  | { state: "missing" }
  | { state: "installed" }
  // An SDK installed but not staged where a run loads it.
  | { state: "unstaged" }
  // Another release than the pinned one, older or newer.
  | { state: "other"; release: string };

export interface Component {
  name: string;
  summary: string;
  // The pinned release.
  release: string;
  installed: Installed;
  licenses: License[];
  // Whether its terms must be accepted before it downloads.
  accept: boolean;
}

// The button a component offers, which installs its pinned release, or null
// when that is installed.
export function actionOf(component: Component): string | null {
  switch (component.installed.state) {
    case "missing":
      return "Download";
    case "other":
      return `Install ${component.release}`;
    case "unstaged":
      return "Stage";
    case "installed":
      return null;
  }
}

// What a component's row says of what is installed.
export function installedText(component: Component): string {
  switch (component.installed.state) {
    case "missing":
      return "Not installed";
    case "other":
      return `${component.installed.release} installed`;
    case "unstaged":
      return "Installed, not staged";
    case "installed":
      return "Installed";
  }
}

// Install the component `name`, its terms accepted when `accept` says so, and
// answer with what `vendor-fetch` replied. Throws why it did not install.
export async function install(name: string, accept = false): Promise<Reply> {
  const reply = await callTool("vendor-fetch", { name, ...(accept ? { accept: true } : {}) });
  if (!reply.ok) throw new Error(reply.error ?? `${name} did not install`);
  return reply;
}

// What a row says once `vendor-fetch` installed a component: when an SDK
// applies, or why its libraries were not staged. Null when there is nothing
// to add.
export function fetchedNote(
  name: string,
  reply: Record<string, unknown>,
): { text: string; error: boolean } | null {
  if (typeof reply.stage_error === "string") {
    return {
      text: `${name} was installed, but its libraries could not be staged: ${reply.stage_error}`,
      error: true,
    };
  }
  if (reply.next_start === true) {
    return { text: `${name} applies the next time the server starts.`, error: false };
  }
  return null;
}
