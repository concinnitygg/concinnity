// The applications in one project folder, and those in its archive, read again
// when a prompt, an upload or the page itself may have changed them, when a
// session ends, and when the user comes back to the page, as they may have
// edited the files elsewhere.

import { useCallback, useEffect, useState } from "react";
import { rpc } from "../api/client";
import { APPS_MOVED, appsRev, type App, type ArchivedApp } from "../state/apps";
import { useFeed } from "../state/context";

// How the home page is laid out: for a project with applications, for a new one
// with none, or not yet known, until the first read answers.
export type Layout = "apps" | "new" | "finding";

export interface Apps {
  apps: App[];
  archived: ArchivedApp[];
  // As of the last folder read, so switching folders moves nothing until the
  // next one's applications are known.
  layout: Layout;
  // Whether the folder's own applications are known: a read of them answered.
  known: boolean;
  reread: () => void;
}

// The lists of a folder not read yet, the same arrays each time.
const NO_APPS: App[] = [];
const NO_ARCHIVED: ArchivedApp[] = [];

export function useApps(folder: string | null): Apps {
  const { state, link } = useFeed();
  const [read, setRead] = useState<{ folder: string; apps: App[]; archived: ArchivedApp[]; ok: boolean } | null>(null);
  const [asks, setAsks] = useState(0);
  const reread = useCallback(() => setAsks((n) => n + 1), []);
  const rev = appsRev(state.runs);
  const open = state.session?.open === true;

  useEffect(() => {
    window.addEventListener("focus", reread);
    window.addEventListener(APPS_MOVED, reread);
    return () => {
      window.removeEventListener("focus", reread);
      window.removeEventListener(APPS_MOVED, reread);
    };
  }, [reread]);

  useEffect(() => {
    if (link !== "live" || !folder) return;
    let current = true;
    Promise.all([rpc<App[]>("apps/list", { folder }), rpc<ArchivedApp[]>("apps/archived", { folder })]).then(
      ([apps, archived]) => current && setRead({ folder, apps, archived, ok: true }),
      // The cards stay as they were; the next read asks again.
      () => current && setRead((kept) => kept ?? { folder, apps: [], archived: [], ok: false }),
    );
    return () => {
      current = false;
    };
  }, [folder, link, rev, open, asks]);

  return {
    apps: read && read.folder === folder ? read.apps : NO_APPS,
    archived: read && read.folder === folder ? read.archived : NO_ARCHIVED,
    known: read?.folder === folder && read.ok,
    layout: !read ? "finding" : read.apps.length > 0 ? "apps" : "new",
    reread,
  };
}
