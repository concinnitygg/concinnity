// The run a page shows, kept to a line or two: while it runs, how
// it stands and its Stop, or a question with the answers it offers; once it
// ends, one quiet line on how it ended, with what can be done about it, until
// the user dismisses it. A run with several tasks shows a card for each over
// the line while it runs. Once it has ended, the cards and what the server
// said of it wait behind Details. Its full story is kept for a log of runs.

import { useState } from "react";
import {
  askingAgent,
  isLive,
  lineTask,
  liveLine,
  liveStep,
  resultDetail,
  resultLine,
  runningTasks,
  showsCards,
  undoBarred,
  undoRefused,
  type RunView,
  type TaskView,
} from "../state/agent";
import { PreviewButton, type Previews } from "./PreviewButton";
import { TaskCards } from "./TaskCards";

export function RunStatus({
  run,
  busy,
  undoBlocked,
  retryBlocked,
  failed,
  previews,
  onAnswer,
  onStop,
  onUndo,
  onRetry,
  onDismiss,
}: {
  run: RunView;
  // Whether a call is in flight.
  busy: boolean;
  // Why Undo must wait, such as files on their way in.
  undoBlocked: string | null;
  // Why its prompt cannot be sent again now, or null.
  retryBlocked: string | null;
  // Why what was last asked of it failed, or null.
  failed: string | null;
  previews: Previews;
  // Answer the question `asker` asked.
  onAnswer: (asker: TaskView, text: string) => void;
  onStop: () => void;
  onUndo: () => void;
  // Send its prompt again.
  onRetry: () => void;
  onDismiss: () => void;
}) {
  const live = isLive(run.state);
  return (
    <>
      {live && showsCards(run) && <TaskCards run={run} previews={previews} />}
      {live || askingAgent(run)?.asked ? (
        <Line run={run} busy={busy} previews={previews} onAnswer={onAnswer} onStop={onStop} />
      ) : (
        <Ended
          run={run}
          busy={busy}
          undoBlocked={undoBlocked}
          retryBlocked={retryBlocked}
          failed={failed}
          previews={previews}
          onUndo={onUndo}
          onRetry={onRetry}
          onDismiss={onDismiss}
        />
      )}
    </>
  );
}

// The line of a run going on: its question, or how it stands.
function Line({
  run,
  busy,
  previews,
  onAnswer,
  onStop,
}: {
  run: RunView;
  busy: boolean;
  previews: Previews;
  // Answer the question `asker` asked.
  onAnswer: (asker: TaskView, text: string) => void;
  onStop: () => void;
}) {
  const asking = askingAgent(run);
  if (asking?.asked) {
    return (
      <Ask
        key={`${asking.id} ${asking.asked.question}`}
        run={run}
        asker={asking}
        busy={busy}
        onAnswer={(text) => onAnswer(asking, text)}
        onStop={onStop}
      />
    );
  }
  const task = lineTask(run);
  return (
    <div className={`strip is-${run.state}`} role="status" aria-label={run.prompt}>
      <span className="strip-pulse" aria-hidden="true" />
      <span className="strip-state">{liveLine(run)}</span>
      <span className="strip-text">{liveStep(run)}</span>
      {task && <PreviewButton task={task} previews={previews} />}
      <button type="button" className="strip-button" disabled={busy} onClick={onStop}>
        Stop
      </button>
    </div>
  );
}

// A run that has ended, in one quiet line: how it ended, or why what was
// last asked of it did not happen, in plain words; then what can be done.
// Undo is offered only while it would work, and a run that failed can be
// tried again. What the server said, and the run's tasks, open under it.
function Ended({
  run,
  busy,
  undoBlocked,
  retryBlocked,
  failed,
  previews,
  onUndo,
  onRetry,
  onDismiss,
}: {
  run: RunView;
  busy: boolean;
  undoBlocked: string | null;
  retryBlocked: string | null;
  failed: string | null;
  previews: Previews;
  onUndo: () => void;
  onRetry: () => void;
  onDismiss: () => void;
}) {
  const [open, setOpen] = useState(false);
  const task = lineTask(run);
  const refused = failed === null ? null : (undoRefused(failed) ?? "That didn't work");
  const barred = undoBarred(run);
  const result = resultLine(run);
  const line = refused ?? (barred ? `${result} \u00b7 ${barred}` : result);
  // What the line leaves unsaid: all the run said, and why an ask failed.
  const said = resultDetail(run);
  const detail = [failed, said && !result.endsWith(said) ? said : null].filter(Boolean).join("\n\n");
  const cards = showsCards(run);
  return (
    <div className="strip strip-list is-ended" role="status" aria-label={run.prompt}>
      <div className="strip-row">
        <span className="strip-text" title={line}>
          {line}
        </span>
        {task && <PreviewButton task={task} previews={previews} />}
        {(detail || cards) && (
          <button type="button" className="strip-link" aria-expanded={open} onClick={() => setOpen(!open)}>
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
        <button type="button" className="strip-close" aria-label="Dismiss" onClick={onDismiss}>
          &times;
        </button>
      </div>
      {open && (
        <div className="strip-detail">
          {detail && <p>{detail}</p>}
          {cards && <TaskCards run={run} previews={previews} />}
        </div>
      )}
    </div>
  );
}

// The run's question: a big button for each answer it offers, a line for
// another, and its Stop.
function Ask({
  run,
  asker,
  busy,
  onAnswer,
  onStop,
}: {
  run: RunView;
  // The coordinator or the task that asks.
  asker: TaskView;
  busy: boolean;
  onAnswer: (text: string) => void;
  onStop: () => void;
}) {
  const [text, setText] = useState("");
  const asked = asker.asked;
  if (!asked) return null;
  // With several tasks at once, the user is told which one asks.
  const named = asker.id !== run.id && runningTasks(run).length > 1;
  const send = () => {
    if (text.trim()) onAnswer(text.trim());
  };
  return (
    <div className="strip strip-ask is-asking" aria-label={run.prompt}>
      <div className="strip-row">
        <span className="strip-pulse" aria-hidden="true" />
        <span className="strip-question">
          {named && <span className="strip-state">{asker.title}</span>}
          {asked.question}
        </span>
        <button type="button" className="strip-button" disabled={busy} onClick={onStop}>
          Stop
        </button>
      </div>
      {asked.choices.length > 0 && (
        <div className="strip-choices">
          {asked.choices.map((choice) => (
            <button key={choice} type="button" disabled={busy} onClick={() => onAnswer(choice)}>
              {choice}
            </button>
          ))}
        </div>
      )}
      <div className="strip-reply">
        <input
          aria-label="Your answer"
          placeholder={asked.choices.length > 0 ? "Or answer in your own words" : "Your answer"}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
        />
        <button type="button" className="strip-button" disabled={busy || !text.trim()} onClick={send}>
          Answer
        </button>
      </div>
    </div>
  );
}
