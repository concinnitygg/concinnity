// The prompt for one project folder: whether an agent can run, which agent
// program and model it runs, the folder's runs, and what the user does to
// them.

import { useEffect, useState } from "react";
import { rpc, setSettings } from "../api/client";
import {
  blocked,
  isLive,
  pathsKey,
  pickedProvider,
  runsOf,
  withSetting,
  type AgentStatus,
  type ProgramSettings,
  type Provider,
  type RunView,
  type TaskView,
} from "../state/agent";
import { useFeed } from "../state/context";
import { why } from "../utils";
import { useAction } from "./useAction";

// How long the page waits for the agent programs before it says it is
// looking: a quick answer needs no word.
const LOOKING_GRACE_MS = 400;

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
  // Whether to keep `blocked` unsaid for now: the agent programs are still
  // being looked for, and a quick answer needs no word.
  hushed: boolean;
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
  const slow = useLate(status === null, LOOKING_GRACE_MS);
  const [failed, setFailed] = useState<string | null>(null);
  const [busy, act] = useAction<true>(setFailed);
  const [previewing, open] = useAction<true>(setFailed);
  const picked = typeof state.settings?.agent === "string" ? state.settings.agent : null;
  const settings = (state.settings?.agents ?? {}) as ProgramSettings;
  const paths = pathsKey(settings);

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

  // Keep `values` in the settings, showing why that failed.
  const keep = (values: Record<string, unknown>) => {
    setFailed(null);
    know(() => setSettings(values)).catch((e: unknown) => setFailed(why(e)));
  };

  // Call `method`, showing why it failed.
  const call = (method: string, params: Record<string, unknown>) => act(true, () => rpc(method, params));

  // Open a task's preview. The run's own buttons stay live meanwhile.
  const preview = async (run: RunView, task: TaskView): Promise<void> => {
    await open(true, () => rpc("agent/preview", { folder: run.folder, prompt: run.id, task: task.id }));
  };

  return {
    blocked: !status || folder ? blocked(status, provider, live, chosen.effort ?? null) : "No project folder is open",
    hushed: status === null && !slow,
    runs,
    failed,
    busy: busy !== null,
    running: live,
    pick: {
      providers: status?.providers ?? [],
      provider,
      model: chosen.model ?? null,
      effort: chosen.effort ?? null,
      modelOf: (id) => settings[id]?.model ?? null,
      choose: (id, model) => keep({ agent: id, agents: withSetting(settings, id, "model", model) }),
      setEffort: (effort) => {
        if (provider) keep({ agents: withSetting(settings, provider.id, "effort", effort) });
      },
    },
    prompt: (text) =>
      call("agent/prompt", {
        folder,
        text,
        provider: provider?.id,
        model: chosen.model,
        effort: chosen.effort,
      }),
    answer: async (run, agent, text) => void (await call("agent/answer", { run: run.id, task: agent.id, text })),
    stop: async (run) => void (await call("agent/stop", { run: run.id })),
    undo: async (run) => void (await call("agent/undo", { folder, run: run.id })),
    dismiss: async (run) => void (await call("agent/dismiss", { folder: run.folder, run: run.id })),
    preview,
    previewing: previewing !== null,
  };
}

// Whether `on` has held for `ms` milliseconds.
function useLate(on: boolean, ms: number): boolean {
  const [late, setLate] = useState(false);
  useEffect(() => {
    if (!on) return;
    const timer = window.setTimeout(() => setLate(true), ms);
    return () => {
      window.clearTimeout(timer);
      setLate(false);
    };
  }, [on, ms]);
  return on && late;
}
