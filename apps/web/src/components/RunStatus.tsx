// The latest run over the prompt bar, kept to a line or two: while it runs, how
// it stands and its Stop, or a question with the answers it offers; once it
// ends, how it ended with its Undo, until the user dismisses it. A run with
// several tasks shows a card for each over the line. Its full story is kept
// for a log of runs.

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
  typedOf,
  type RunView,
  type TaskView,
} from "../state/agent";
import { PreviewButton, type Previews } from "./PreviewButton";
import { TaskCards } from "./TaskCards";

export function RunStatus({
  run,
  busy,
  undoBlocked,
  previews,
  onAnswer,
  onStop,
  onUndo,
  onDismiss,
}: {
  run: RunView;
  // Whether a call is in flight.
  busy: boolean;
  // Why Undo must wait, such as files on their way in.
  undoBlocked: string | null;
  previews: Previews;
  // Answer the question `asker` asked.
  onAnswer: (asker: TaskView, text: string) => void;
  onStop: () => void;
  onUndo: () => void;
  onDismiss: () => void;
}) {
  return (
    <>
      {showsCards(run) && <TaskCards run={run} previews={previews} />}
      <Line
        run={run}
        busy={busy}
        undoBlocked={undoBlocked}
        previews={previews}
        onAnswer={onAnswer}
        onStop={onStop}
        onUndo={onUndo}
        onDismiss={onDismiss}
      />
    </>
  );
}

// The run's own line: its question, how it stands, or how it ended.
function Line({
  run,
  busy,
  undoBlocked,
  previews,
  onAnswer,
  onStop,
  onUndo,
  onDismiss,
}: {
  run: RunView;
  busy: boolean;
  undoBlocked: string | null;
  previews: Previews;
  // Answer the question `asker` asked.
  onAnswer: (asker: TaskView, text: string) => void;
  onStop: () => void;
  onUndo: () => void;
  onDismiss: () => void;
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
  const preview = task && <PreviewButton task={task} previews={previews} />;
  if (isLive(run.state)) {
    return (
      <div className={`strip is-${run.state}`} role="status" aria-label={typedOf(run.prompt)}>
        <span className="strip-pulse" aria-hidden="true" />
        <span className="strip-state">{liveLine(run)}</span>
        <span className="strip-text">{liveStep(run)}</span>
        {preview}
        <button type="button" className="strip-button" disabled={busy} onClick={onStop}>
          Stop
        </button>
      </div>
    );
  }
  return (
    <div className={`strip is-${run.state}`} role="status" aria-label={typedOf(run.prompt)}>
      <Result run={run} />
      {preview}
      {run.undoable && (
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
  );
}

// How the run ended, in a line that opens to all it said when that was cut.
function Result({ run }: { run: RunView }) {
  const line = resultLine(run);
  const detail = resultDetail(run);
  if (!detail || line.endsWith(detail)) return <span className="strip-text">{line}</span>;
  return (
    <details className="strip-result">
      <summary className="strip-text">{line}</summary>
      <p>{detail}</p>
    </details>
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
    <div className="strip strip-ask is-asking" aria-label={typedOf(run.prompt)}>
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
