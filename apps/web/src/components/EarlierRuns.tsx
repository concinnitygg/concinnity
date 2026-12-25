// The prompts an application was asked before the one its page shows, folded in
// one line. It opens to a line each, the newest last, next to the one shown, and
// each of those to all that was asked and what came of it. A new prompt folds
// them again, so it is in sight under them.

import { useState } from "react";
import { resultDetail, stateLabel, tallyText, type RunView } from "../state/agent";
import { plural } from "../state/crew";
import { Fold } from "./Fold";

// `runs` has the newest first.
export function EarlierRuns({ runs }: { runs: RunView[] }) {
  const [open, setOpen] = useState<string | null>(null);
  if (runs.length === 0) return null;
  return (
    <Fold name="earlier" label={plural(runs.length, "earlier message")}>
      <ul className="task-lines run-earlier" aria-label="Earlier messages">
        {runs.toReversed().map((run) => (
          <li key={run.id}>
            <button type="button" aria-expanded={run.id === open} onClick={() => setOpen(run.id === open ? null : run.id)}>
              <span className="task-line-title">{run.prompt}</span>
              <small>{[stateLabel(run.state), tallyText(run)].filter(Boolean).join(" \u00b7 ")}</small>
            </button>
            {run.id === open && <p className="run-said">{resultDetail(run) ?? "It said nothing"}</p>}
          </li>
        ))}
      </ul>
    </Fold>
  );
}
