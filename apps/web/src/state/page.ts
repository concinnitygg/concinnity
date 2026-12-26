// What the page at an address shows: an application or the run that stands in
// for it, the page a new application is asked for on, or the home page. It is
// judged by what has been read so far, so nothing shows a moment that is not to
// stay.

import { goneRunOf, isLive, ownRunOf, shownRun, shownRunOf, unmadeRunOf, type RunView } from "./agent";
import type { App } from "./apps";
import { appRoute, folderOf, folderRoute, type AppRoute } from "./routes";

// What it is judged by.
export interface PageRead {
  // The address, of the page under the settings while those are `covering` it.
  at: string;
  covering: boolean;
  // The id of the open folder, and whether the folders were read yet.
  folder: string | null;
  folders: boolean;
  // Whether apps have nowhere to be kept.
  homeless: boolean;
  // The folder's applications, the files of those and of its archive's, whether
  // they are `known` and whether a read of them has answered or failed.
  apps: App[];
  had: string[];
  known: boolean;
  tried: boolean;
  // The folder's runs, newest first, whether they are known, whether a read of
  // them has answered or failed, and whether one has since the applications last
  // changed.
  runs: RunView[];
  runsKnown: boolean;
  runsTried: boolean;
  runsCurrent: boolean;
}

export interface Page {
  // The application its address names, when that is in the open folder.
  route: AppRoute | null;
  app: App | null;
  // The run an application's page shows, or the one that asks for a new one on
  // the page for that.
  run: RunView | null;
  // That run when it is about what the page is for, once it is known to be
  // this folder's: another may have an application of the same file.
  own: RunView | null;
  // Whether it is an application's page, or is taken to be until that is known.
  inApp: boolean;
  // What its address names that is not there.
  missing: "app" | "project" | null;
  // Whether it is the page a new application is asked for on.
  making: boolean;
  // The run the home page shows.
  latest: RunView | null;
}

export function pageOf(read: PageRead): Page {
  const { folder, runs, known, had } = read;
  // The page is the open folder's. Under the settings, where another
  // folder may have been opened, another's gives way to home.
  const asked = appRoute(read.at);
  const route = asked && asked.folder === folder ? asked : null;
  const app = route ? (read.apps.find((one) => one.file === route.file) ?? null) : null;
  // While the folders or the applications are not read yet the page is taken to
  // be the one its address names, so the sidebar does not come and go.
  const inApp = app !== null || (read.folders ? route !== null && !known : asked !== null);
  // One that started the application stands in for it while the application is
  // not listed, before it is and after it went.
  const runOf = app ? shownRunOf : known ? goneRunOf : ownRunOf;
  const shown = route && runOf(runs, route.file);
  const named = folderOf(read.at);
  const elsewhere = named !== null && named !== folder;
  const gone = !app && !shown && (asked !== null || elsewhere) && !(read.covering && elsewhere);
  const missing = gone && known && read.runsKnown ? (asked ? "app" : "project") : null;
  // Shown once the folder's applications and runs were both asked for.
  const latest = read.tried && read.runsTried ? shownRun(runs, known ? had : null, read.runsCurrent) : null;
  // A folder with no application, there or archived, and no run to show has,
  // for its home page, the one a new application is asked for on. That one shows
  // a run that ended with none itself.
  const unmade = unmadeRunOf(runs);
  const aside = latest === null || (latest === unmade && !isLive(latest.state));
  const empty = known && had.length === 0 && aside && !read.homeless;
  const making = (!elsewhere && folderRoute(read.at)?.asksNew === true) || (!route && !missing && folder !== null && empty);
  const run = making ? unmade : shown;
  const own = read.runsKnown && (making || run?.app === route?.file) ? run : null;
  return { route, app, run, own, inApp, missing, making, latest };
}
