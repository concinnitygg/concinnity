import { createContext, useContext } from "react";
import type { Link } from "../api/events";
import type { RunView } from "./agent";
import { EMPTY, type FeedState, type Patch } from "./feed";

// What `server/info` says of the server.
export interface ServerInfo {
  version: string;
  folder: string;
  // When it started, in milliseconds since the epoch.
  started: number;
  // Why that folder is no place to keep apps, or null when it is one.
  unfit: string | null;
}

export interface Feed {
  state: FeedState;
  link: Link;
  server: ServerInfo | null;
  // Read something the feed also reports, such as a session's status, and fold
  // it in unless the feed has reported newer since. A `rereadable` read changes
  // nothing, so it is made again when an event comes during it.
  know: (read: () => Promise<Patch>, rereadable?: boolean) => Promise<void>;
  // Fold in runs read from `agent/status`, where not older than the feed's.
  addRuns: (runs: RunView[]) => void;
}

export const FeedContext = createContext<Feed>({
  state: EMPTY,
  link: "connecting",
  server: null,
  know: async () => {},
  addRuns: () => {},
});

export function useFeed(): Feed {
  return useContext(FeedContext);
}
