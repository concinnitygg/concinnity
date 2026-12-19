// The applications in one project folder, read again when a prompt or an upload
// may have changed them, when a session ends, and when the user comes back to
// the page, as they may have edited the files elsewhere.

import { useCallback, useEffect, useState } from "react";
import { rpc } from "../api/client";
import { appsRev, type App } from "../state/apps";
import { useFeed } from "../state/context";

// How the home page is laid out: for a project with applications, for a new one
// with none, or not yet known, until the first read answers.
export type Layout = "apps" | "new" | "finding";

export interface Apps {
  apps: App[];
  // As of the last folder read, so switching folders moves nothing until the
  // next one's applications are known.
  layout: Layout;
  reread: () => void;
}

export function useApps(folder: string | null): Apps {
  const { state, link } = useFeed();
  const [read, setRead] = useState<{ folder: string; apps: App[] } | null>(null);
  const [asks, setAsks] = useState(0);
  const reread = useCallback(() => setAsks((n) => n + 1), []);
  const rev = appsRev(state.runs);
  const open = state.session?.open === true;

  useEffect(() => {
    window.addEventListener("focus", reread);
    return () => window.removeEventListener("focus", reread);
  }, [reread]);

  useEffect(() => {
    if (link !== "live" || !folder) return;
    let current = true;
    rpc<App[]>("apps/list", { folder }).then(
      (apps) => current && setRead({ folder, apps }),
      // The cards stay as they were; the next read asks again.
      () => current && setRead((kept) => kept ?? { folder, apps: [] }),
    );
    return () => {
      current = false;
    };
  }, [folder, link, rev, open, asks]);

  return {
    apps: read && read.folder === folder ? read.apps : [],
    layout: !read ? "finding" : read.apps.length > 0 ? "apps" : "new",
    reread,
  };
}
