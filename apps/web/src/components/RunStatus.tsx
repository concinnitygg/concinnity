// The latest run over the prompt bar, kept to a line or two: while it runs, how
// it stands and its Stop, or its question with the answers it offers; once it
// ends, how it ended with its Undo, until the user dismisses it. Its full story
// is kept for a log of runs.

import { useState } from "react";
import { claimText, isLive, resultDetail, resultLine, stateLabel, type RunView } from "../state/agent";

export function RunStatus({
  run,
  busy,
  undoBlocked,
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
  onAnswer: (text: string) => void;
  onStop: () => void;
  onUndo: () => void;
  onDismiss: () => void;
}) {
  if (run.asked) {
    return <Ask key={run.asked.question} run={run} busy={busy} onAnswer={onAnswer} onStop={onStop} />;
  }
  if (isLive(run.state)) {
    const where = claimText(run.claim);
    return (
      <div className={`strip is-${run.state}`} role="status" aria-label={run.prompt}>
        <span className="strip-pulse" aria-hidden="true" />
        <span className="strip-state">
          {stateLabel(run.state)}
          {where && ` in ${where}`}
        </span>
        <span className="strip-text">{run.steps.at(-1) ?? run.said ?? run.prompt}</span>
        <button type="button" className="strip-button" disabled={busy} onClick={onStop}>
          Stop
        </button>
      </div>
    );
  }
  return (
    <div className={`strip is-${run.state}`} role="status" aria-label={run.prompt}>
      <span className="strip-text" title={resultDetail(run)}>
        {resultLine(run)}
      </span>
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

// The run's question: a big button for each answer it offers, a line for
// another, and its Stop.
function Ask({
  run,
  busy,
  onAnswer,
  onStop,
}: {
  run: RunView;
  busy: boolean;
  onAnswer: (text: string) => void;
  onStop: () => void;
}) {
  const [text, setText] = useState("");
  const asked = run.asked;
  if (!asked) return null;
  const send = () => {
    if (text.trim()) onAnswer(text.trim());
  };
  return (
    <div className="strip strip-ask is-asking" aria-label={run.prompt}>
      <div className="strip-row">
        <span className="strip-pulse" aria-hidden="true" />
        <span className="strip-question">{asked.question}</span>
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
