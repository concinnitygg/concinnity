// The prompts asked before the one a page shows, folded in one line. It opens to
// a line each, the newest last, next to the one shown, and each of those to all
// that was asked and what came of it. A new prompt folds them again, so it is in
// sight under them.

import { useState } from "react";
import { Fold } from "../shared/Fold";
import { filesText, onlyAnswered, replyOf, resultDetail, resultLine, stateLabel, type RunView } from "../state/agent";
import { plural } from "../state/crew";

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
              <small>{[run.state !== "done" && stateLabel(run.state), filesText(run.files)].filter(Boolean).join(" \u00b7 ")}</small>
            </button>
            {run.id === open && <p className="run-said">{saidOf(run)}</p>}
          </li>
        ))}
      </ul>
    </Fold>
  );
}

// All of what came of a run: its reply, its line but for an answer's, and the
// rest.
function saidOf(run: RunView): string {
  return [replyOf(run), !onlyAnswered(run) && resultLine(run), resultDetail(run)].filter(Boolean).join("\n\n");
}
