// The failed runs the person was already led to, by id, kept in the tab. Their
// "!" is gone from the header and the sidebar.

import { useState } from "react";
import { keepInTab, readTab } from "../state/tab";
import { RING_MS } from "./point";

const SEEN = "concinnity.failed-seen";

function readSeen(): string[] {
  const kept = readTab(SEEN);
  return Array.isArray(kept) ? kept : [];
}

export function useSeenFailures(): [string[], (run: string) => void] {
  const [seen, setSeen] = useState(readSeen);
  const see = (run: string) => {
    keepInTab(SEEN, [...readSeen(), run]);
    // The name moves into its place, so not under a double click.
    window.setTimeout(() => setSeen((had) => [...had, run]), RING_MS);
  };
  return [seen, see];
}
