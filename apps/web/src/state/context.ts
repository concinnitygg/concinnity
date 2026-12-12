import { createContext, useContext } from "react";
import type { Link } from "../api/events";
import { EMPTY, type Action, type FeedState } from "./feed";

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
  // Fold in what the page read itself, such as a session's status.
  know: (patch: Extract<Action, { type: "known" }>["patch"]) => void;
}

export const FeedContext = createContext<Feed>({
  state: EMPTY,
  link: "connecting",
  server: null,
  know: () => {},
});

export function useFeed(): Feed {
  return useContext(FeedContext);
}
