// The prompt for one project folder: whether an agent can run, the folder's
// runs, and what the user does to them.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import { blocked, isLive, runsOf, type AgentStatus, type RunView, type TaskView } from "../state/agent";
import { useFeed } from "../state/context";
import { why } from "../utils";

interface Status {
  agent: AgentStatus;
  // The folder as the server names it, which its runs carry.
  folder: string | null;
  live: RunView | null;
  runs: RunView[];
}

export interface Agent {
  // Why no prompt can be sent now, or null.
  blocked: string | null;
  // The folder's runs, newest first.
  runs: RunView[];
  failed: string | null;
  busy: boolean;
  // Whether a prompt's run is going on, in any folder.
  running: boolean;
  prompt: (text: string) => Promise<boolean>;
  answer: (run: RunView, text: string) => Promise<void>;
  stop: (run: RunView) => Promise<void>;
  undo: (run: RunView) => Promise<void>;
  preview: (run: RunView, task: TaskView) => Promise<void>;
  // Whether a preview is opening.
  previewing: boolean;
}

export function useAgent(folder: string | null): Agent {
  const { state, link, addRuns } = useFeed();
  const [status, setStatus] = useState<Status | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [previewing, setPreviewing] = useState(false);
  // A changed setting can find the agent where it was not.
  const claudePath = state.config?.claude_path ?? null;

  useEffect(() => {
    if (link !== "live") return;
    let current = true;
    rpc<Status>("agent/status", folder ? { folder } : {}).then(
      (read) => {
        if (!current) return;
        setStatus(read);
        addRuns(read.live ? [...read.runs, read.live] : read.runs);
      },
      (e: unknown) => current && setFailed(why(e)),
    );
    return () => {
      current = false;
    };
  }, [folder, link, claudePath, addRuns]);

  const runs = runsOf(state.runs, status?.folder ?? null);
  const live = Object.values(state.runs).some((run) => isLive(run.state));

  // Call `method`, showing why it failed.
  const act = async (method: string, params: Record<string, unknown>): Promise<boolean> => {
    setBusy(true);
    setFailed(null);
    try {
      await rpc(method, params);
      return true;
    } catch (e) {
      setFailed(why(e));
      return false;
    } finally {
      setBusy(false);
    }
  };

  // Open a task's preview. The run's own buttons stay live meanwhile.
  const preview = async (run: RunView, task: TaskView): Promise<void> => {
    setPreviewing(true);
    setFailed(null);
    try {
      await rpc("agent/preview", { folder: run.folder, prompt: run.id, task: task.id });
    } catch (e) {
      setFailed(why(e));
    } finally {
      setPreviewing(false);
    }
  };

  return {
    blocked: folder ? blocked(status?.agent ?? null, live) : "No project folder is open",
    runs,
    failed,
    busy,
    running: live,
    prompt: (text) => act("agent/prompt", { folder, text }),
    answer: async (run, text) => void (await act("agent/answer", { run: run.id, text })),
    stop: async (run) => void (await act("agent/stop", { run: run.id })),
    undo: async (run) => void (await act("agent/undo", { folder, run: run.id })),
    preview,
    previewing,
  };
}
