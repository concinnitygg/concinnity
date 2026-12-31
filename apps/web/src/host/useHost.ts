// The machine as `host/info` describes it, read once the server answers, and
// again on `reread`.

import { useCallback, useEffect, useState } from "react";
import { rpc } from "../api/client";
import type { HostInfo } from "./info";

export interface HostRead {
  // Null until it is read.
  host: HostInfo | null;
  reread: () => void;
}

// `api` is the open session's graphics API, whose choice can change the GPU
// the server reports.
export function useHost(live: boolean, api: string | undefined): HostRead {
  const [host, setHost] = useState<HostInfo | null>(null);
  const [reads, setReads] = useState(0);
  const reread = useCallback(() => setReads((n) => n + 1), []);

  useEffect(() => {
    if (!live) return;
    let current = true;
    rpc<HostInfo>("host/info").then(
      (info) => {
        if (current) setHost(info);
      },
      // The link reports why; the next connection or `reread` reads again.
      () => {},
    );
    return () => {
      current = false;
    };
  }, [live, api, reads]);

  return { host, reread };
}
