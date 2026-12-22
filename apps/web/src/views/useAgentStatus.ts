// The agent programs the server knows and the runs of the open folder's
// prompt, read once for the whole page: the sidebar, the prompt and the
// settings all show it. It is read again when the folder or the link changes,
// when a path changes, as a program may then be found where it was not, when
// the settings open or close, and when asked, as after the person installs a
// program or signs in.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import { pathsKey, type AgentStatus, type ProgramSettings, type RunView } from "../state/agent";
import { useFeed } from "../state/context";
import { why } from "../utils";

// What `agent/status` answers for a folder.
export interface FolderStatus extends AgentStatus {
  // The folder as the server names it, which its runs carry.
  folder: string | null;
  live: RunView | null;
  runs: RunView[];
}

export interface AgentRead {
  // Null until first read. A read that fails leaves the last one.
  status: FolderStatus | null;
  // Why the last read failed, or null.
  failed: string | null;
  recheck: () => void;
  // Whether a read asked for with `recheck` has yet to answer.
  checking: boolean;
}

// `folder` is the path of the open project folder, and `settings` whether the
// settings are open.
export function useAgentStatus(folder: string | null, settings: boolean): AgentRead {
  const { state, link, addRuns } = useFeed();
  const [status, setStatus] = useState<FolderStatus | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [asked, setAsked] = useState(0);
  // The last `asked` a read has answered.
  const [answered, setAnswered] = useState(0);
  const paths = pathsKey((state.settings?.agents ?? {}) as ProgramSettings);

  useEffect(() => {
    if (link !== "live") return;
    let current = true;
    rpc<FolderStatus>("agent/status", folder ? { folder } : {}).then(
      (read) => {
        if (!current) return;
        setStatus(read);
        setFailed(null);
        setAnswered(asked);
        addRuns(read.live ? [...read.runs, read.live] : read.runs);
      },
      (e: unknown) => {
        if (!current) return;
        setFailed(why(e));
        setAnswered(asked);
      },
    );
    return () => {
      current = false;
    };
  }, [folder, link, paths, settings, asked, addRuns]);

  return { status, failed, recheck: () => setAsked((n) => n + 1), checking: answered !== asked };
}
