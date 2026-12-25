// The applications in one project folder, and those in its archive, read again
// when a prompt, an upload or the page itself may have changed them, when a
// session ends, and when the user comes back to the page, as they may have
// edited the files elsewhere. The files of a deleted one that are on their way
// to the trash still, or were taken out of it, go back first.

import { useCallback, useEffect, useState } from "react";
import { rpc } from "../api/client";
import { APPS_MOVED, appsRev, type App, type ArchivedApp } from "../state/apps";
import { useFeed } from "../state/context";
import { putBackNote, SAVES_KEPT, type PutBack } from "../state/deletable";

export interface Apps {
  apps: App[];
  archived: ArchivedApp[];
  // Whether the folder's own applications are known: a read of them answered.
  known: boolean;
  // Whether a read of them has answered or failed.
  tried: boolean;
  // Why the files of a deleted application did not go back, or null.
  stuck: string | null;
  // Where the saves of the application last moved to the trash still are, when
  // they did not go with it, or null.
  savesKept: string | null;
  reread: () => void;
}

// The lists of a folder not read yet, the same arrays each time.
const NO_APPS: App[] = [];
const NO_ARCHIVED: ArchivedApp[] = [];

export function useApps(folder: string | null): Apps {
  const { state, link } = useFeed();
  const [read, setRead] = useState<{ folder: string; apps: App[]; archived: ArchivedApp[]; ok: boolean } | null>(null);
  const [stuck, setStuck] = useState<{ folder: string; note: string | null } | null>(null);
  const [savesKept, setSavesKept] = useState<{ folder: string; note: string | null } | null>(null);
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
    const told = (event: Event) => setSavesKept((event as CustomEvent<{ folder: string; note: string | null }>).detail);
    window.addEventListener(SAVES_KEPT, told);
    return () => window.removeEventListener(SAVES_KEPT, told);
  }, []);

  useEffect(() => {
    if (link !== "live" || !folder) return;
    let current = true;
    const read = async () => {
      try {
        const back = await rpc<PutBack>("apps/put-back", { folder });
        if (current) setStuck({ folder, note: putBackNote(back) });
      } catch {
        // The project is busy: the next read asks again.
      }
      return Promise.all([rpc<App[]>("apps/list", { folder }), rpc<ArchivedApp[]>("apps/archived", { folder })]);
    };
    read().then(
      ([apps, archived]) => current && setRead({ folder, apps, archived, ok: true }),
      // The cards stay as they were; the next read asks again.
      () => current && setRead((kept) => (kept?.folder === folder ? kept : { folder, apps: [], archived: [], ok: false })),
    );
    return () => {
      current = false;
    };
  }, [folder, link, rev, open, asks]);

  return {
    apps: read && read.folder === folder ? read.apps : NO_APPS,
    archived: read && read.folder === folder ? read.archived : NO_ARCHIVED,
    known: read?.folder === folder && read.ok,
    tried: read?.folder === folder,
    stuck: stuck?.folder === folder ? stuck.note : null,
    savesKept: savesKept?.folder === folder ? savesKept.note : null,
    reread,
  };
}
