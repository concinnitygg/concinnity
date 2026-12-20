// Pictures for the cards of applications that name no preview, each taken from
// the session its card started once it has played a while, so the card shows
// what the application looks like. The server keeps each one for the next
// visit; a session gives one at most.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import { captureOf, type App, type Phase } from "../state/apps";
import type { SessionStatus } from "../state/feed";

// How long a session plays before its picture is taken, past what a start
// shows while it loads.
const SETTLE_MS = 5000;

// The pictures taken since the page loaded, a PNG in base64 by the folder and
// file of the application, as `pictureKey` spells them.
export type Captures = Record<string, string>;

export function pictureKey(folder: string, file: string): string {
  return `${folder}\n${file}`;
}

// Take a picture for `app`, in `folder`, whose session `phase` says how it goes.
export function useCaptures(
  folder: string,
  app: App | null,
  phase: Phase,
  session: SessionStatus | null,
): Captures {
  const [shots, setShots] = useState<Captures>({});
  const pid = app && captureOf(app, phase, session);
  const due = app && pid !== null ? JSON.stringify([folder, app.file, pid]) : null;

  useEffect(() => {
    if (!due) return;
    const [at, file] = JSON.parse(due) as [string, string, number];
    // A picture asked for is kept when it arrives, even after the session
    // has stopped; one not yet asked for is not taken.
    const timer = setTimeout(() => {
      rpc<{ png: string }>("apps/capture", { folder: at, file }).then(
        ({ png }) => setShots((kept) => ({ ...kept, [pictureKey(at, file)]: png })),
        // The card keeps what it shows; the next play takes another.
        () => {},
      );
    }, SETTLE_MS);
    return () => clearTimeout(timer);
  }, [due]);

  return shots;
}
