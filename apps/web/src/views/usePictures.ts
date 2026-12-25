// A picture for each application of a folder that has one: the last of the one
// the page took and the one the server keeps, which is the preview the
// application names or one taken of it. Held once for the cards, the header's
// app menu and an application's page alike. The server's is read again for an
// application whose picture comes from somewhere new or from another time, as
// after an agent's look at its work or an undo. A picture goes with its
// application, or once the server has none of it: one that leaves the folder
// takes its picture along, so a new one at the same file starts without.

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

// The keys of the applications `apps` of `folder` that have a picture.
function keysOf(folder: string | null, apps: App[]): Set<string> {
  return new Set(folder ? apps.filter((app) => app.preview).map((app) => pictureKey(folder, app.file)) : []);
}

// The pictures, and a call that takes one the page has just taken. `apps` are
// the folder's as last read: a new list is a new array.
export function usePictures(
  folder: string | null,
  apps: App[],
): [Captures, (key: string, png: string) => void] {
  const [kept, setKept] = useState<Captures>({});
  const [shots, setShots] = useState<Captures>({});
  // The read asked for last, by the application's key: where its picture came
  // from and when it was taken, and which read it is.
  const asked = useRef(new Map<string, { from: string; read: number }>());
  const taken = useCallback((key: string, png: string) => {
    // A read still going may answer with an older one.
    asked.current.delete(key);
    setShots((had) => ({ ...had, [key]: png }));
  }, []);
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
    for (const { file, preview, taken: at } of apps) {
      const key = pictureKey(folder, file);
      const from = `${preview} ${at ?? ""}`;
      if (!preview || asked.current.get(key)?.from === from) continue;
      const read = ++reads.current;
      asked.current.set(key, { from, read });
      // An answer counts only while its read is the last asked for, so a slow
      // one never replaces a newer picture, or gives one to a later application.
      const latest = () => asked.current.get(key)?.read === read;
      rpc<{ png: string | null }>("apps/preview", { folder, file }).then(
        ({ png }) => {
          if (!png || !latest()) return;
          setKept((had) => ({ ...had, [key]: png }));
          setShots((had) => only(had, new Set(Object.keys(had).filter((shot) => shot !== key))));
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
