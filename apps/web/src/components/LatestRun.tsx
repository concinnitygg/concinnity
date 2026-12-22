// The run of the folder's prompt that the page shows, with what the person
// does to it: answer it, stop it, preview a task, undo it or close its
// line, and why the last of those failed.

import { previewBlocked, type RunView } from "../state/agent";
import { useFeed } from "../state/context";
import { waitFor } from "../state/upload";
import type { Prompt } from "../views/usePrompt";
import { RunStatus } from "./RunStatus";

export function LatestRun({ prompt, run }: { prompt: Prompt; run: RunView }) {
  const { state } = useFeed();
  const { agent, uploads } = prompt;
  const failed = agent.failedOn(run);
  return (
    <>
      <RunStatus
        run={run}
        busy={agent.busy}
        undoBlocked={waitFor(null, uploads.busy)}
        previews={{
          open: (task) => void agent.preview(run, task),
          blocked: agent.previewing ? "Opening the preview" : previewBlocked(state.session),
        }}
        onAnswer={(asker, answer) => void agent.answer(run, asker, answer)}
        onStop={() => void agent.stop(run)}
        onUndo={() => void agent.undo(run)}
        onDismiss={() => void agent.dismiss(run)}
      />
      {failed && (
        <p className="strip is-failed" role="alert">
          {failed}
        </p>
      )}
    </>
  );
}
