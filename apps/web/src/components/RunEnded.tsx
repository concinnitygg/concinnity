// What came of a run that has ended, in one quiet line under its prompt: how it
// ended, or why what was last asked of it did not happen, in plain words; then
// what can be done. Undo is offered only while it would work, and a run that
// failed can be tried again. What the server said, and the run's tasks, open
// under it. The line stays until the user dismisses it.

import type { Ref } from "react";
import { resultDetail, resultLine, undoBarred, undoRefused, type RunView } from "../state/agent";
import { plural } from "../state/crew";
import { CloseButton } from "./CloseButton";
import { TaskLines } from "./TaskLines";

export function RunEnded({
  ref,
  run,
  open,
  onOpen,
  busy,
  undoBlocked,
  retryBlocked,
  failed,
  onUndo,
  onRetry,
  onDismiss,
}: {
  // The line itself, for what leads to it.
  ref?: Ref<HTMLElement>;
  run: RunView;
  // Whether its details are open, and how to open or close them.
  open: boolean;
  onOpen: (open: boolean) => void;
  // Whether a call is in flight.
  busy: boolean;
  // Why Undo must wait, such as files on their way in.
  undoBlocked: string | null;
  // Why its prompt cannot be sent again now, or null.
  retryBlocked: string | null;
  // Why what was last asked of it failed, or null.
  failed: string | null;
  onUndo: () => void;
  // Send its prompt again.
  onRetry: () => void;
  onDismiss: () => void;
}) {
  const refused = failed === null ? null : (undoRefused(failed) ?? "That didn't work");
  const barred = undoBarred(run);
  const result = resultLine(run);
  const line = refused ?? (barred ? `${result} \u00b7 ${barred}` : result);
  // What the line leaves unsaid: all the run said, and why an ask failed.
  const said = resultDetail(run);
  const detail = [failed, said && !result.endsWith(said) ? said : null].filter(Boolean).join("\n\n");
  const tasks = run.tasks ?? [];
  return (
    <section ref={ref} tabIndex={-1} className="run-ended" role="status" data-k="ended">
      <div className="strip-row">
        <span className="strip-text" title={line}>
          {line}
        </span>
        {(detail || tasks.length > 0) && (
          <button type="button" className="strip-link" aria-expanded={open} onClick={() => onOpen(!open)}>
            {detail || tasks.length === 0 ? "Details" : plural(tasks.length, "task")}
          </button>
        )}
        {run.state === "failed" && (
          <button
            type="button"
            className="strip-button"
            disabled={busy || retryBlocked !== null}
            title={retryBlocked ?? undefined}
            onClick={onRetry}
          >
            Try again
          </button>
        )}
        {run.undoable && !barred && !refused && (
          <button
            type="button"
            className="strip-button"
            disabled={busy || undoBlocked !== null}
            title={undoBlocked ?? undefined}
            onClick={onUndo}
          >
            Undo
          </button>
        )}
        <CloseButton className="strip-close" small onClick={onDismiss} />
      </div>
      {open && (
        <div className="strip-detail">
          {detail && <p>{detail}</p>}
          {tasks.length > 0 && <TaskLines label="Tasks" tasks={tasks} />}
        </div>
      )}
    </section>
  );
}
