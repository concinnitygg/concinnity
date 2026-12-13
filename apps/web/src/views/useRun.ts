// The last run a card had, started from the page or by another client. Kept
// by the page's shell, so it outlives the home page.

import { useState } from "react";
import type { SessionStatus } from "../state/feed";
import { liveRun, sameRun, type Run } from "./play";

export function useRun(session: SessionStatus | null): [Run | null, (run: Run) => void] {
  const [run, setRun] = useState<Run | null>(null);
  // An open session no card is on takes the last run's place too.
  const open = session?.open === true;
  const live = open ? liveRun(session) : null;
  if (open && !sameRun(live, run)) setRun(live);
  return [run, setRun];
}
