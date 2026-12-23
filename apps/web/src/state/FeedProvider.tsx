// Holds the feed's state for the whole page: follows `/events`, and reads what
// the feed may not have kept (the session, the settings, the projects and the export) when
// each connection starts.

import { useCallback, useEffect, useReducer, useRef, useState, type ReactNode } from "react";
import { callTool, rpc } from "../api/client";
import { follow, type Link } from "../api/events";
import { FeedContext, type ServerInfo } from "./context";
import type { ExportView } from "./export";
import type { Folder } from "./folders";
import { EMPTY, reduce, type Patch, type SessionStatus } from "./feed";
import type { RunView } from "./agent";
import { readKnown } from "./known";

export function FeedProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(reduce, EMPTY);
  const [link, setLink] = useState<Link>("connecting");
  const [server, setServer] = useState<ServerInfo | null>(null);
  // Counts connections, so a read begun on an earlier one is dropped.
  const connection = useRef(0);
  // Numbers reads as they begin.
  const reads = useRef(0);

  // Read `patch` and fold it in, unless a new connection began meanwhile.
  const know = async (read: () => Promise<Patch>, rereadable = false) => {
    const from = connection.current;
    const seq = () => rpc<number>("feed/state-seq");
    const known = await readKnown(read, seq, () => ++reads.current, rereadable);
    if (from === connection.current) dispatch({ type: "known", ...known });
  };

  useEffect(() => {
    const catchUp = async () => {
      try {
        setServer(await rpc<ServerInfo>("server/info"));
        await know(async () => {
          const [projects, settings, exported, status] = await Promise.all([
            rpc<Folder[]>("projects/list"),
            rpc<{ values: Record<string, unknown> }>("settings/get"),
            rpc<ExportView | null>("export/status"),
            callTool("session-status"),
          ]);
          return {
            projects,
            settings: settings.values,
            export: exported,
            session: status as unknown as SessionStatus,
          };
        }, true);
      } catch {
        // The link reports why; the next connection catches up again.
      }
    };
    return follow(
      (event) => dispatch({ type: "event", event }),
      (next, fresh) => {
        setLink(next);
        if (fresh) {
          connection.current += 1;
          dispatch({ type: "fresh" });
          void catchUp();
        }
      },
    );
  }, []);

  const addRuns = useCallback((runs: RunView[]) => dispatch({ type: "runs", runs }), []);

  return (
    <FeedContext.Provider value={{ state, link, server, know, addRuns }}>{children}</FeedContext.Provider>
  );
}
