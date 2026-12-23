// A picture for each application of a folder that has one: one the page took
// since it loaded, else the one the server keeps, which is the preview the
// application names or one taken on an earlier visit. Held once for the cards,
// the header's app menu and an application's page alike. The server's is read
// again for an application whose picture comes from somewhere new, and a picture
// goes with its application: one that leaves the folder takes its picture along,
// so a new one at the same file starts without.

import { useCallback, useEffect, useRef, useState } from "react";
import { rpc } from "../api/client";
import type { App } from "../state/apps";
import { pictureKey, type Captures } from "./useCaptures";

// `pictures` without those whose key is not in `keys`; the same object when
// there is none to drop.
function only(pictures: Captures, keys: Set<string>): Captures {
  const kept = Object.entries(pictures).filter(([key]) => keys.has(key));
  return kept.length === Object.keys(pictures).length ? pictures : Object.fromEntries(kept);
}

// The keys of the applications `apps` of `folder`.
function keysOf(folder: string | null, apps: App[]): Set<string> {
  return new Set(folder ? apps.map((app) => pictureKey(folder, app.file)) : []);
}

// The pictures, and a call that takes one the page has just taken. `apps` are
// the folder's as last read: a new list is a new array.
export function usePictures(
  folder: string | null,
  apps: App[],
): [Captures, (key: string, png: string) => void] {
  const [kept, setKept] = useState<Captures>({});
  const [shots, setShots] = useState<Captures>({});
  const taken = useCallback((key: string, png: string) => setShots((had) => ({ ...had, [key]: png })), []);
  // The read asked for last, by the application's key: where its picture came
  // from, and which read it is.
  const asked = useRef(new Map<string, { from: string; read: number }>());
  const reads = useRef(0);
  // The list the pictures were last held to.
  const [held, setHeld] = useState({ folder, apps });
  if (held.folder !== folder || held.apps !== apps) {
    const keys = keysOf(folder, apps);
    setHeld({ folder, apps });
    setKept(only(kept, keys));
    setShots(only(shots, keys));
  }

  useEffect(() => {
    const keys = keysOf(folder, apps);
    for (const key of asked.current.keys()) {
      if (!keys.has(key)) asked.current.delete(key);
    }
    if (!folder) return;
    for (const { file, preview } of apps) {
      const key = pictureKey(folder, file);
      if (!preview || asked.current.get(key)?.from === preview) continue;
      const read = ++reads.current;
      asked.current.set(key, { from: preview, read });
      // An answer counts only while its read is the last asked for, so a slow
      // one never replaces a newer picture, or gives one to a later application.
      const latest = () => asked.current.get(key)?.read === read;
      rpc<{ png: string | null }>("apps/preview", { folder, file }).then(
        ({ png }) => {
          if (png && latest()) setKept((had) => ({ ...had, [key]: png }));
        },
        // One that cannot be read leaves plain art, and is asked for again
        // when the applications are next read.
        () => {
          if (latest()) asked.current.delete(key);
        },
      );
    }
  }, [folder, apps]);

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
