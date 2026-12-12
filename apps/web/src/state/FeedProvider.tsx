// Holds the feed's state for the whole page: follows `/events`, and reads what
// the feed may not have kept (the session, the config and the projects) when
// each connection starts.

import { useEffect, useReducer, useState, type ReactNode } from "react";
import { callTool, rpc } from "../api/client";
import { follow, type Link } from "../api/events";
import { FeedContext, type Feed, type ServerInfo } from "./context";
import { EMPTY, reduce, type SessionStatus } from "./feed";

export function FeedProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(reduce, EMPTY);
  const [link, setLink] = useState<Link>("connecting");
  const [server, setServer] = useState<ServerInfo | null>(null);

  useEffect(() => {
    const catchUp = async () => {
      try {
        const [info, projects, config, status] = await Promise.all([
          rpc<ServerInfo>("server/info"),
          rpc<string[]>("projects/list"),
          rpc<{ values: Record<string, unknown> }>("config/get"),
          callTool("session-status"),
        ]);
        setServer(info);
        const session = status as unknown as SessionStatus;
        dispatch({ type: "known", patch: { projects, config: config.values, session } });
      } catch {
        // The link reports why; the next connection catches up again.
      }
    };
    return follow(
      (event) => dispatch({ type: "event", event }),
      (next, fresh) => {
        setLink(next);
        if (fresh) {
          dispatch({ type: "fresh" });
          void catchUp();
        }
      },
    );
  }, []);

  const know = (patch: Parameters<Feed["know"]>[0]) => dispatch({ type: "known", patch });

  return (
    <FeedContext.Provider value={{ state, link, server, know }}>{children}</FeedContext.Provider>
  );
}
