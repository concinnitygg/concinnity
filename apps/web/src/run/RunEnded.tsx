// What came of a run that has ended, under its prompt: what its agents say to the
// person, then one quiet line of what it changed, or how it ended, or why what was
// last asked of it did not happen, in plain words; then what can be done. Undo is
// offered only while it would work, and a run that failed can be tried again. What
// it used, what the server said and the run's tasks open under it. An answer that
// changed nothing has no line. It stays until the user dismisses it.

import type { Ref } from "react";
import { CloseButton } from "../shared/CloseButton";
import { replyOf, resultDetail, resultLine, spendText, undoBarred, undoRefused, type RunView, type TaskView } from "../state/agent";
import { Reply } from "./Reply";
import { TaskLines } from "./TaskLines";

export function RunEnded({
  ref,
  run,
  bare,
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
  // All of it, for what leads to it.
  ref?: Ref<HTMLElement>;
  run: RunView;
  // Whether what it says is all there is to show.
  bare: boolean;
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
  const reply = replyOf(run);
  // What the line leaves unsaid.
  const spent = spendText(run.spend);
  const detail = [failed, resultDetail(run), spent && `Used ${spent}`].filter(Boolean).join("\n\n");
  const tasks = run.tasks ?? [];
  // Every agent that ran, the coordinator and the planner first.
  const agents = [run.coordinator, run.planner, ...tasks].filter((agent): agent is TaskView => !!agent);
  return (
    <section ref={ref} tabIndex={-1} className="run-ended" role="status" data-k="ended">
      {reply && <Reply text={reply} />}
      {!bare && (
        <div className="run-line">
          <div className="strip-row">
            <span className="strip-text" title={line}>
              {line}
            </span>
            {(detail || agents.length > 0) && (
              <button type="button" className="strip-link" aria-expanded={open} onClick={() => onOpen(!open)}>
                Details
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
              {agents.length > 0 && <TaskLines label="Agents" tasks={agents} />}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
