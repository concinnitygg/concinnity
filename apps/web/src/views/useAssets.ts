// The assets of the open application and of each the sidebar shows them for,
// read again each time the folder's applications are, as what changes one may
// change the other. One no longer shown keeps what was read, and is read again
// once it is shown if the applications were since.

import { useEffect, useRef, useState } from "react";
import { rpc } from "../api/client";
import type { App } from "../state/apps";
import type { Asset } from "../state/assets";
import type { Folder } from "../state/folders";
import { appPath } from "../state/routes";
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

export const UNREAD: Assets = { assets: null, problems: [], failed: null };

// `apps` are those `useApps` lists in `folder`, new objects each time it reads
// them, and `wanted` says which to read the assets of. What was read is by the
// address of the application's page.
export function useAssets(
  folder: Folder | null,
  apps: App[],
  wanted: (page: string) => boolean,
): Record<string, Assets> {
  const [read, setRead] = useState<Record<string, Assets>>({});
  // What each was last read for.
  const asked = useRef(new Map<string, App>());

  useEffect(() => {
    if (!folder) return;
    for (const app of apps) {
      const page = appPath(folder.id, app.file);
      if (!wanted(page) || asked.current.get(page) === app) continue;
      asked.current.set(page, app);
      const keep = (next: (kept: Assets) => Assets) => {
        if (asked.current.get(page) !== app) return;
        setRead((read) => ({ ...read, [page]: next(read[page] ?? UNREAD) }));
      };
      rpc<{ assets: Asset[]; problems: string[] }>("apps/assets", { folder: folder.path, file: app.file }).then(
        ({ assets, problems }) => keep(() => ({ assets, problems, failed: null })),
        // Those read before stay, under why these were not.
        (e) => keep((kept) => ({ ...kept, failed: why(e) })),
      );
    }
  }, [folder, apps, wanted]);

  return read;
}
