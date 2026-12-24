// The agent programs the server knows and the runs of the open folder's
// prompt, read once for the whole page: the sidebar, the prompt and the
// settings all show it. It is read again when the folder or the link changes,
// when a path changes, as a program may then be found where it was not, when
// the settings open or close, when the folder's applications change, as a run's
// undo may then be refused, and when asked, as after the person installs a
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
  // Null until first read. A read that fails leaves the last one, which may be
  // another folder's.
  status: FolderStatus | null;
  // Whether `status` is the open folder's.
  own: boolean;
  // Whether a read for the open folder has answered or failed.
  tried: boolean;
  // Whether one has since the folder's applications last changed. Until then an
  // undo may be offered that would now be refused.
  current: boolean;
  // Why the last read failed, or null.
  failed: string | null;
  recheck: () => void;
  // Whether a read asked for with `recheck` has yet to answer.
  checking: boolean;
}

// `folder` is the path of the open project folder, and `settings` whether the
// settings are open. `places` changes with the folder's applications, and is
// null until they are known.
export function useAgentStatus(folder: string | null, settings: boolean, places: string | null): AgentRead {
  const { state, link, addRuns } = useFeed();
  // The last read, and the folder it was asked about, as the page names it.
  const [last, setLast] = useState<{ of: string | null; status: FolderStatus } | null>(null);
  const [tried, setTried] = useState<{ of: string | null; moves: number } | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [asked, setAsked] = useState(0);
  // The last `asked` a read has answered.
  const [answered, setAnswered] = useState(0);
  // How many times the applications changed, but for their first read.
  const [seen, setSeen] = useState({ folder, places, moves: 0 });
  if (seen.folder !== folder || (places !== null && seen.places !== places)) {
    const moved = seen.folder === folder && seen.places !== null;
    setSeen({ folder, places, moves: seen.moves + (moved ? 1 : 0) });
  }
  const paths = pathsKey((state.settings?.agents ?? {}) as ProgramSettings);

  useEffect(() => {
    if (link !== "live") return;
    let current = true;
    rpc<FolderStatus>("agent/status", folder ? { folder } : {}).then(
      (read) => {
        if (!current) return;
        setLast({ of: folder, status: read });
        setTried({ of: folder, moves: seen.moves });
        setFailed(null);
        setAnswered(asked);
        addRuns(read.live ? [...read.runs, read.live] : read.runs);
      },
      (e: unknown) => {
        if (!current) return;
        setFailed(why(e));
        setTried({ of: folder, moves: seen.moves });
        setAnswered(asked);
      },
    );
    return () => {
      current = false;
    };
  }, [folder, link, paths, settings, seen.moves, asked, addRuns]);

  return {
    status: last?.status ?? null,
    own: last?.of === folder,
    tried: tried?.of === folder,
    current: tried?.of === folder && tried.moves === seen.moves,
    failed,
    recheck: () => setAsked((n) => n + 1),
    checking: answered !== asked,
  };
}
