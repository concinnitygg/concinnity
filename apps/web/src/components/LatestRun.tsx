// The run of the folder's prompt that the page shows, with what the person
// does to it: answer it, stop it, undo it, send its prompt again or close its
// line. Why the last of those failed is said on the run's own line.

import type { RunView } from "../state/agent";
import type { PromptOn } from "../views/useAgent";
import { waitFor } from "../state/upload";
import type { Prompt } from "../views/usePrompt";
import { RunStatus } from "./RunStatus";

export function LatestRun({ prompt, run }: { prompt: Prompt; run: RunView }) {
  const { agent, uploads } = prompt;
  // Sent again about the application it was about, while that is still
  // there: one started for it went with it when nothing of the run is kept.
  const again: PromptOn = run.app && (!run.new_app || run.undoable) ? { app: run.app } : { starter: null };
  return (
    <RunStatus
      run={run}
      busy={agent.busy}
      undoBlocked={waitFor(null, uploads.busy)}
      retryBlocked={agent.blocked}
      failed={agent.failedOn(run)}
      onAnswer={(asker, answer) => void agent.answer(run, asker, answer)}
      onStop={() => void agent.stop(run)}
      onUndo={() => void agent.undo(run)}
      onRetry={() => void agent.retry(run, again)}
      onDismiss={() => void agent.dismiss(run)}
    />
  );
}
