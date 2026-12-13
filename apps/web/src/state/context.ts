import { createContext, useContext } from "react";
import type { Link } from "../api/events";
import { EMPTY, type FeedState, type Patch } from "./feed";

// What `server/info` says of the server.
export interface ServerInfo {
  version: string;
  folder: string;
  mcp: boolean;
}

export interface Feed {
  state: FeedState;
  link: Link;
  server: ServerInfo | null;
  // Read something the feed also reports, such as a session's status, and fold
  // it in unless the feed has reported newer since.
  know: (read: () => Promise<Patch>) => Promise<void>;
}

export const FeedContext = createContext<Feed>({
  state: EMPTY,
  link: "connecting",
  server: null,
  know: async () => {},
});

export function useFeed(): Feed {
  return useContext(FeedContext);
}
