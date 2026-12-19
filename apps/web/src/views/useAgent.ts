// The prompt for one project folder: whether an agent can run, which agent
// program and model it runs, the folder's runs, and what the user does to
// them.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import {
  blocked,
  isLive,
  pickedProvider,
  runsOf,
  type AgentSettings,
  type AgentStatus,
  type Provider,
  type RunView,
  type TaskView,
} from "../state/agent";
import { useFeed } from "../state/context";
import { why } from "../utils";

interface Status extends AgentStatus {
  // The folder as the server names it, which its runs carry.
  folder: string | null;
  live: RunView | null;
  runs: RunView[];
}

// What the prompt runs: the agent program, and its model and effort, each
// unset for the program's own default.
export interface Pick {
  providers: Provider[];
  provider: Provider | null;
  model: string | null;
  effort: string | null;
  // The model kept for program `id`, or null for its default.
  modelOf: (id: string) => string | null;
  // Run program `id` with `model`, or its default for null.
  choose: (id: string, model: string | null) => void;
  setEffort: (effort: string | null) => void;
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
  pick: Pick;
  prompt: (text: string) => Promise<boolean>;
  // Answer the question `agent` asked: the coordinator's or a task's.
  answer: (run: RunView, agent: TaskView, text: string) => Promise<void>;
  stop: (run: RunView) => Promise<void>;
  undo: (run: RunView) => Promise<void>;
  // Close a finished run's line for good.
  dismiss: (run: RunView) => Promise<void>;
  preview: (run: RunView, task: TaskView) => Promise<void>;
  // Whether a preview is opening.
  previewing: boolean;
}

export function useAgent(folder: string | null): Agent {
  const { state, link, addRuns, know } = useFeed();
  const [status, setStatus] = useState<Status | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [previewing, setPreviewing] = useState(false);
  const picked = typeof state.config?.agent === "string" ? state.config.agent : null;
  const settings = (state.config?.agents ?? {}) as Record<string, AgentSettings>;
  // A changed path can find a program where it was not.
  const paths = JSON.stringify(Object.entries(settings).map(([id, s]) => [id, s.path ?? null]));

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
  }, [folder, link, paths, addRuns]);

  const runs = runsOf(state.runs, status?.folder ?? null);
  const live = Object.values(state.runs).some((run) => isLive(run.state));
  const provider = pickedProvider(status, picked);
  const chosen = provider ? (settings[provider.id] ?? {}) : {};

  // Keep `values` in the config, showing why that failed.
  const keep = (values: Record<string, unknown>) => {
    setFailed(null);
    know(async () => {
      const changed = await rpc<{ values: Record<string, unknown> }>("config/set", { values });
      return { config: changed.values };
    }).catch((e: unknown) => setFailed(why(e)));
  };

  // Keep one of the picked program's settings, or clear it for its default.
  const keepSetting = (key: "effort", value: string | null) => {
    if (!provider) return;
    const next: AgentSettings = { ...chosen };
    if (value) next[key] = value;
    else delete next[key];
    keep({ agents: { ...settings, [provider.id]: next } });
  };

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
    blocked: folder ? blocked(status, provider, live, chosen.effort ?? null) : "No project folder is open",
    runs,
    failed,
    busy,
    running: live,
    pick: {
      providers: status?.providers ?? [],
      provider,
      model: chosen.model ?? null,
      effort: chosen.effort ?? null,
      modelOf: (id) => settings[id]?.model ?? null,
      choose: (id, model) => {
        const next: AgentSettings = { ...settings[id] };
        if (model) next.model = model;
        else delete next.model;
        keep({ agent: id, agents: { ...settings, [id]: next } });
      },
      setEffort: (effort) => keepSetting("effort", effort),
    },
    prompt: (text) =>
      act("agent/prompt", {
        folder,
        text,
        provider: provider?.id,
        model: chosen.model,
        effort: chosen.effort,
      }),
    answer: async (run, agent, text) => void (await act("agent/answer", { run: run.id, task: agent.id, text })),
    stop: async (run) => void (await act("agent/stop", { run: run.id })),
    undo: async (run) => void (await act("agent/undo", { folder, run: run.id })),
    dismiss: async (run) => void (await act("agent/dismiss", { folder: run.folder, run: run.id })),
    preview,
    previewing,
  };
}
