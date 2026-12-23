// The prompts an application was asked before the one its page shows, in a line
// each.

import { stateLabel, tallyText, type RunView } from "../state/agent";

export function EarlierRuns({ runs }: { runs: RunView[] }) {
  if (runs.length === 0) return null;
  return (
    <div className="run-earlier" data-k="earlier">
      <h3>Earlier</h3>
      <ul className="task-lines">
        {runs.map((run) => (
          <li key={run.id}>
            <span className="task-line-title" title={run.prompt}>
              {run.prompt}
            </span>
            <small>{[stateLabel(run.state), tallyText(run)].filter(Boolean).join(" \u00b7 ")}</small>
          </li>
        ))}
      </ul>
    </div>
  );
}
