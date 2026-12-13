// The machine as `host/info` describes it, read once the server answers.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import type { HostInfo } from "./info";

// `api` is the open session's graphics API, whose choice can change the GPU
// the server reports.
export function useHost(live: boolean, api: string | undefined): HostInfo | null {
  const [host, setHost] = useState<HostInfo | null>(null);

  useEffect(() => {
    if (!live) return;
    let current = true;
    rpc<HostInfo>("host/info").then(
      (info) => {
        if (current) setHost(info);
      },
      // The link reports why; the next connection reads again.
      () => {},
    );
    return () => {
      current = false;
    };
  }, [live, api]);

  return host;
}
