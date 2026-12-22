// The agent programs the server knows, read again when a path changes, as a
// program may then be found where it was not, and when asked, as after the
// person installs one or signs in.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import { pathsKey, type AgentStatus, type ProgramSettings } from "../state/agent";
import { useFeed } from "../state/context";

// The status, null until read, and a call that reads it again. It is read
// while `on`, and again each time `on` comes back.
export function useAgentStatus(on = true): [AgentStatus | null, () => void] {
  const { state } = useFeed();
  const [status, setStatus] = useState<AgentStatus | null>(null);
  const [asked, setAsked] = useState(0);
  const paths = pathsKey((state.settings?.agents ?? {}) as ProgramSettings);
  useEffect(() => {
    if (!on) return;
    let current = true;
    rpc<AgentStatus>("agent/status", {}).then(
      (read) => current && setStatus(read),
      () => current && setStatus(null),
    );
    return () => {
      current = false;
    };
  }, [on, paths, asked]);
  return [status, () => setAsked((n) => n + 1)];
}
