// The prompt for one project folder: whether an agent can run, which agent
// program and model it runs, the folder's runs, and what the user does to
// them. It works from the page's one read of the agent programs.

import { useEffect, useState } from "react";
import { rpc, setSettings } from "../api/client";
import {
  blocked,
  isLive,
  namedAgent,
  pickedProvider,
  runsOf,
  withSetting,
  type ProgramSettings,
  type Provider,
  type RunView,
  type TaskView,
} from "../state/agent";
import { useFeed } from "../state/context";
import { why } from "../utils";
import { useAction } from "./useAction";
import type { AgentRead } from "./useAgentStatus";

// How long the page waits for the agent programs before it says it is
// looking: a quick answer needs no word.
const LOOKING_GRACE_MS = 400;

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

// What a prompt is sent about: an application, by its file, or a new one,
// with the label of the starter picked for it, if any.
export type PromptOn = { app: string } | { starter: string | null };

export interface Agent {
  // Why no prompt can be sent now, or null.
  blocked: string | null;
  // Whether to keep `blocked` unsaid for now: the agent programs are still
  // being looked for, and a quick answer needs no word.
  hushed: boolean;
  // The folder's runs, newest first, and whether they have been read yet.
  runs: RunView[];
  known: boolean;
  // Why the last prompt was not sent, or the agent programs or their settings
  // not read or kept, or null.
  failed: string | null;
  // Forget why the last prompt was not sent, as the bar it was in closes.
  forget: () => void;
  // Why what was last asked of `run` failed, or null.
  failedOn: (run: RunView) => string | null;
  busy: boolean;
  // Whether a prompt's run is going on, in any folder.
  running: boolean;
  pick: Pick;
  prompt: (text: string, on: PromptOn) => Promise<boolean>;
  // Answer the question `agent` asked: the coordinator's or a task's.
  answer: (run: RunView, agent: TaskView, text: string) => Promise<void>;
  stop: (run: RunView) => Promise<void>;
  undo: (run: RunView) => Promise<void>;
  // Send `run`'s prompt again, about `on`.
  retry: (run: RunView, on: PromptOn) => Promise<void>;
  // Close a finished run's line for good.
  dismiss: (run: RunView) => Promise<void>;
  preview: (run: RunView, task: TaskView) => Promise<void>;
  // Whether a preview is opening.
  previewing: boolean;
}

export function useAgent(folder: string | null, read: AgentRead): Agent {
  const { state, know } = useFeed();
  const { status } = read;
  const slow = useLate(status === null, LOOKING_GRACE_MS);
  const [failed, setFailed] = useState<string | null>(null);
  const [busy, act] = useAction<true>(setFailed);
  // What was asked of a run fails apart from a send, and is shown with that
  // run alone. Asking anything of a run clears it.
  const [runFailed, setRunFailed] = useState<{ run: string; why: string } | null>(null);
  const cleared = () => setRunFailed(null);
  const [acting, did] = useAction<true>(cleared);
  const [previewing, open] = useAction<true>(cleared);
  const picked = namedAgent(state.settings);
  const settings = (state.settings?.agents ?? {}) as ProgramSettings;

  const runs = runsOf(state.runs, status?.folder ?? null);
  const live = Object.values(state.runs).some((run) => isLive(run.state));
  const provider = pickedProvider(status, picked);
  const chosen = provider ? (settings[provider.id] ?? {}) : {};

  // Keep `values` in the settings, showing why that failed.
  const keep = (values: Record<string, unknown>) => {
    setFailed(null);
    know(() => setSettings(values)).catch((e: unknown) => setFailed(why(e)));
  };

  // Call `method` about `run` as `action`, keeping with the run why that
  // failed.
  const ask = async (action: typeof did, run: RunView, method: string, params: Record<string, unknown>) => {
    await action(true, () =>
      rpc(method, params).catch((e: unknown) => setRunFailed({ run: run.id, why: why(e) })),
    );
  };
  const call = (run: RunView, method: string, params: Record<string, unknown>) => ask(did, run, method, params);

  // What sends the prompt `text` about `on` with the program picked.
  const sent = (text: string, on: PromptOn) => ({
    folder,
    ...("app" in on ? { app: on.app } : { new: true, starter: on.starter ?? undefined }),
    text,
    provider: provider?.id,
    model: chosen.model,
    effort: chosen.effort,
  });

  // Open a task's preview. The run's own buttons stay live meanwhile.
  const preview = (run: RunView, task: TaskView) =>
    ask(open, run, "agent/preview", { folder: run.folder, prompt: run.id, task: task.id });

  return {
    blocked: !status || folder ? blocked(status, provider, live, chosen.effort ?? null) : "No project folder is open",
    hushed: status === null && !slow,
    runs,
    known: status !== null,
    failed: failed ?? read.failed,
    forget: () => setFailed(null),
    failedOn: (run) => (runFailed?.run === run.id ? runFailed.why : null),
    busy: busy !== null || acting !== null,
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
    prompt: (text, on) => act(true, () => rpc("agent/prompt", sent(text, on))),
    retry: (run, on) => call(run, "agent/prompt", sent(run.prompt, on)),
    answer: (run, agent, text) => call(run, "agent/answer", { run: run.id, task: agent.id, text }),
    stop: (run) => call(run, "agent/stop", { run: run.id }),
    undo: (run) => call(run, "agent/undo", { folder, run: run.id }),
    dismiss: (run) => call(run, "agent/dismiss", { folder: run.folder, run: run.id }),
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
