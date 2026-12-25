// What the search finds for what was typed: the open folder's applications,
// the open application's assets and the settings, each a group, with where in
// its name the match is. With nothing typed it lists the applications and the
// settings' tabs.

import type { App } from "./apps";
import { groupsOf, type Asset } from "./assets";
import { SETTINGS, appPath } from "./routes";
import type { Field, Tab } from "./settings";

// What opening a hit does: goes to an address, or filters the open
// application's assets down to it.
export type Target = { go: string } | { filter: string };

export interface Hit {
  key: string;
  // The icon it is listed with, by `TabIcon`'s name.
  icon: string;
  label: string;
  // Where it is: the folder, the kind of asset or the tab.
  hint: string;
  // Where in the label what was typed starts, or -1 when the label lacks it.
  at: number;
  target: Target;
}

export interface Found {
  name: string;
  hits: Hit[];
  // How many more it found than it lists.
  more: number;
}

// What there is to search.
export interface Searched {
  // The open folder, by its id and name, or null.
  folder: { id: string; name: string } | null;
  apps: App[];
  // The application whose page is open, or null, and its assets.
  app: App | null;
  assets: Asset[];
  tabs: Tab[];
  fields: Field[];
}

// The most hits a group lists of what was typed. With nothing typed it lists
// them all.
export const MOST = 8;

const ASSET_ICON = "tools";

export function find(typed: string, { folder, apps, app, assets, tabs, fields }: Searched): Found[] {
  const wanted = typed.trim().toLowerCase();
  const found: Found[] = [];
  const add = (name: string, hits: Hit[]) => {
    if (hits.length === 0) return;
    const listed = wanted ? best(hits) : hits;
    found.push({ name, hits: listed, more: hits.length - listed.length });
  };

  if (folder) {
    add(
      "Apps",
      apps.flatMap((one) => {
        const at = one.name.toLowerCase().indexOf(wanted);
        if (at < 0) return [];
        const go = appPath(folder.id, one.file);
        return [{ key: go, icon: "apps", label: one.name, hint: folder.name, at, target: { go } }];
      }),
    );
  }

  // Too many to list with nothing typed.
  if (app && wanted) {
    add(
      `Assets in ${app.name}`,
      groupsOf(assets, wanted).flatMap((group) =>
        group.parts.flatMap((part) =>
          part.rows.map(({ id, label }) => ({
            key: `asset ${id}`,
            icon: ASSET_ICON,
            label,
            hint: group.name,
            at: label.toLowerCase().indexOf(wanted),
            target: { filter: label },
          })),
        ),
      ),
    );
  }

  const titles = new Map(tabs.map((tab) => [tab.id, tab.title]));
  const settings: Hit[] = tabs.flatMap((tab) => {
    const at = tab.title.toLowerCase().indexOf(wanted);
    return at < 0 ? [] : [setting(`tab ${tab.id}`, tab.id, tab.title, "Settings", at)];
  });
  if (wanted) {
    for (const field of fields) {
      const at = field.label.toLowerCase().indexOf(wanted);
      const title = titles.get(field.tab);
      if (at >= 0 && title !== undefined) settings.push(setting(`field ${field.name}`, field.tab, field.label, title, at));
    }
  }
  add("Settings", settings);
  return found;
}

function setting(key: string, tab: string, label: string, hint: string, at: number): Hit {
  return { key, icon: tab, label, hint, at, target: { go: `${SETTINGS}/${tab}` } };
}

// The first `MOST` of `hits`: those that start with what was typed, then those
// with a word that does, then the rest, each in the order given.
function best(hits: Hit[]): Hit[] {
  const rank = ({ label, at }: Hit) => (at === 0 ? 0 : at > 0 && !/[a-z0-9]/i.test(label[at - 1]) ? 1 : 2);
  return [0, 1, 2].flatMap((wanted) => hits.filter((hit) => rank(hit) === wanted)).slice(0, MOST);
}

// The hit `steps` after the one at `index` in a list of `count`, going round at
// its ends.
export function stepped(index: number, steps: number, count: number): number {
  return count === 0 ? 0 : (index + steps + count) % count;
}

// Whether a key press is the one that opens the search: Cmd+K on a Mac, and
// Ctrl+K elsewhere, where Cmd+K is not the person's to give.
export function isSearchKey(
  e: { key: string; metaKey: boolean; ctrlKey: boolean; altKey: boolean; shiftKey: boolean },
  mac: boolean,
): boolean {
  return e.key.toLowerCase() === "k" && !e.altKey && !e.shiftKey && (mac ? e.metaKey && !e.ctrlKey : e.ctrlKey && !e.metaKey);
}

// That key, as a hint beside what it opens.
export function searchKeyHint(mac: boolean): string {
  return mac ? "\u2318K" : "Ctrl K";
}
