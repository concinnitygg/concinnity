// The setup dialog: the step it is open at, if it is, and what of it is still
// to do. It is asked for at a step, or opens by itself, on the first step still
// to do, while one is and the person has not asked never to see it. Once open it
// stays until it is closed, whatever gets done meanwhile, and a page that closed
// it does not open it again. Nothing is judged before the settings, the agent
// programs and the server are all read.

import { useState } from "react";
import { setSettings } from "../api/client";
import type { AgentStatus } from "../state/agent";
import { useFeed } from "../state/context";
import { setupHidden, unfinished, type Step } from "../state/setup";

export interface Setup {
  step: Step | null;
  // Whether it opened by itself.
  unasked: boolean;
  // What of it is still to do, said while it is closed.
  todo: Step[];
  ask: (step: Step) => void;
  // Close it, and with `hide` never open it unasked or say it is unfinished
  // again. A setting that cannot be kept leaves it closed for this page all
  // the same.
  close: (hide: boolean) => void;
}

// `status` is how the agent programs stand, once read. While `covered`, as by
// the settings, it neither shows nor opens.
export function useSetup(status: AgentStatus | null, covered: boolean): Setup {
  const { state, server, know } = useFeed();
  const [wanted, setWanted] = useState<Step | null>(null);
  const [opened, setOpened] = useState<Step | null>(null);
  const [closed, setClosed] = useState(false);
  const read = state.settings !== null && status !== null && server !== null;
  const undone = read ? unfinished(status) : [];
  const needed = undone.length > 0 && !setupHidden(state.settings);
  if (needed && !closed && opened === null && !covered) setOpened(undone[0]);
  const step = covered ? null : (wanted ?? (closed ? null : opened));
  return {
    step,
    unasked: wanted === null,
    todo: needed && step === null ? undone : [],
    ask: setWanted,
    close: (hide) => {
      setWanted(null);
      setClosed(true);
      if (hide) know(() => setSettings({ setup_hidden: true })).catch(() => {});
    },
  };
}
