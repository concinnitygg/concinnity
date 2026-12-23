// The assets of the application whose page is open, read again each time the
// folder's applications are, as what changes one may change the other.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import type { App } from "../state/apps";
import type { Asset } from "../state/assets";
import { why } from "../utils";

export interface Assets {
  // Those last read, or null before any were.
  assets: Asset[] | null;
  // What was wrong in the application's files when they were, so some of its
  // assets may be missing.
  problems: string[];
  // Why the last read failed, or null when it did not.
  failed: string | null;
}

const UNREAD: Assets = { assets: null, problems: [], failed: null };

// `app` is one `useApps` lists, a new object each time it reads them.
export function useAssets(folder: string | null, app: App | null): Assets {
  const [read, setRead] = useState<(Assets & { of: string }) | null>(null);
  const of = JSON.stringify([folder, app?.file]);

  useEffect(() => {
    if (!folder || !app) return;
    let current = true;
    const of = JSON.stringify([folder, app.file]);
    rpc<{ assets: Asset[]; problems: string[] }>("apps/assets", { folder, file: app.file }).then(
      ({ assets, problems }) => current && setRead({ of, assets, problems, failed: null }),
      // Those read before stay, under why these were not.
      (e) => current && setRead((kept) => ({ ...(kept?.of === of ? kept : UNREAD), of, failed: why(e) })),
    );
    return () => {
      current = false;
    };
  }, [folder, app]);

  return read?.of === of ? read : UNREAD;
}
