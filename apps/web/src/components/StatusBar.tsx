// A slim bar along the bottom of the page with the latest status line and its
// progress. Clicking it opens that run's earlier lines and the errors logged
// while it ran.

import { useState } from "react";
import { useFeed } from "../state/context";
import { latestRun, progressWidth, runErrors } from "../state/status";

export function StatusBar() {
  const { state } = useFeed();
  const [open, setOpen] = useState(false);
  const run = latestRun(state.statuses);
  const latest = run[run.length - 1];
  if (!latest) return null;
  const errors = runErrors(state.logs, state.runStarts[latest.run]?.at);
  const width = progressWidth(latest);

  return (
    <footer className={`statusbar is-${latest.state}`}>
      {open && (
        <ol className="statusbar-history" aria-label="This run's status">
          {run.map((line) => (
            <li key={line.seq} className={`is-${line.state}`}>
              {line.line}
            </li>
          ))}
          {errors.map((error) => (
            <li key={`log-${error.seq}`} className="is-failed">
              {error.message}
            </li>
          ))}
        </ol>
      )}
      <button
        type="button"
        className="statusbar-line"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <span className="statusbar-dot" aria-hidden="true" />
        <span className="statusbar-text" role="status">
          {latest.line}
        </span>
        {errors.length > 0 && (
          <span className="statusbar-errors">
            {errors.length} {errors.length === 1 ? "error" : "errors"}
          </span>
        )}
      </button>
      {latest.state === "running" && (
        <div className="statusbar-progress" aria-hidden="true">
          <div
            className={width ? "statusbar-fill" : "statusbar-fill is-unknown"}
            style={width ? { width } : undefined}
          />
        </div>
      )}
    </footer>
  );
}
