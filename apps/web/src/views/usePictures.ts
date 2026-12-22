// A picture for each application of a folder that has one: one the page took
// since it loaded, else the one the server keeps, which is the preview the
// application names or one taken on an earlier visit. Held once for the cards
// and the sidebar alike. The server's is read again for an application whose
// picture comes from somewhere new.

import { useCallback, useEffect, useRef, useState } from "react";
import { rpc } from "../api/client";
import type { App } from "../state/apps";
import { pictureKey, type Captures } from "./useCaptures";

// The pictures, and a call that takes one the page has just taken.
export function usePictures(
  folder: string | null,
  apps: App[],
): [Captures, (key: string, png: string) => void] {
  const [kept, setKept] = useState<Captures>({});
  const [shots, setShots] = useState<Captures>({});
  const taken = useCallback((key: string, png: string) => setShots((had) => ({ ...had, [key]: png })), []);
  // Where the picture asked for came from, by the application's key.
  const asked = useRef(new Map<string, string>());
  const wanted = JSON.stringify(apps.filter((app) => app.preview).map((app) => [app.file, app.preview]));

  useEffect(() => {
    if (!folder) return;
    for (const [file, from] of JSON.parse(wanted) as [string, string][]) {
      const key = pictureKey(folder, file);
      if (asked.current.get(key) === from) continue;
      asked.current.set(key, from);
      rpc<{ png: string | null }>("apps/preview", { folder, file }).then(
        ({ png }) => {
          if (png) setKept((had) => ({ ...had, [key]: png }));
        },
        // One that cannot be read leaves plain art, and is asked for again.
        () => asked.current.delete(key),
      );
    }
  }, [folder, wanted]);

  // Of the server's, only those of applications that still have one.
  const shown: Captures = {};
  if (folder) {
    for (const app of apps) {
      const key = pictureKey(folder, app.file);
      const png = shots[key] ?? (app.preview ? kept[key] : undefined);
      if (png) shown[key] = png;
    }
  }
  return [shown, taken];
}
