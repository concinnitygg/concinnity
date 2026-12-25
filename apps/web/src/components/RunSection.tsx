// A prompt's run as a page shows it: the prompt itself at the head, held at the
// top while the page scrolls, then what its agents do while it goes on, or once
// it ends the application and how it ended, with what the person does to it. The
// prompt comes from the bar it was sent in, and the agents from the prompt.

import { useRef, useState, type ReactNode, type Ref } from "react";
import { askingAgent, isLive, type RunView } from "../state/agent";
import { crewOf } from "../state/crew";
import { waitFor } from "../state/upload";
import type { PromptOn } from "../views/useAgent";
import { useMoves } from "../views/useMoves";
import type { Prompt } from "../views/usePrompt";
import { AskPanel } from "./AskPanel";
import { CrewView } from "./CrewView";
import { EarlierRuns } from "./EarlierRuns";
import { RunEnded } from "./RunEnded";
import { RunMessage } from "./RunMessage";
import { RunTime } from "./RunTime";

// Each run is shown by one of its own, keyed by the run's id.
export function RunSection({
  ref,
  prompt,
  run,
  about,
  earlier = [],
  onRetried,
  onDismissed,
  children,
}: {
  // The section itself, for a page that brings it into sight.
  ref?: Ref<HTMLElement>;
  prompt: Prompt;
  run: RunView;
  // The application it is about, or null to name none.
  about?: ReactNode;
  // The prompts before it that the page lists.
  earlier?: RunView[];
  // Told its prompt was sent again, and the id of the new run.
  onRetried?: (run: string) => void;
  // Told its line is being closed.
  onDismissed?: () => void;
  // The application itself, under the agents or in their place.
  children?: ReactNode;
}) {
  const { agent, uploads, exporting } = prompt;
  const live = isLive(run.state);
  const asker = askingAgent(run);
  const [details, setDetails] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useMoves(box, signature(run, details), run.prompt);
  // Sent again about the application it was about, while that is still
  // there: one started for it went with it when nothing of the run is kept.
  const again: PromptOn = run.app && (!run.new_app || run.undoable) ? { app: run.app } : { starter: null };
  const retry = async () => {
    const id = await agent.retry(run, again);
    if (id !== null) onRetried?.(id);
  };
  const failed = agent.failedOn(run);
  return (
    <section ref={ref} className="run" aria-label="Prompt">
      <div ref={box} className="run-box">
        <RunMessage
          text={run.prompt}
          time={<RunTime started={run.started} ended={run.ended} live={live} />}
          busy={agent.busy}
          onStop={live ? () => void agent.stop(run) : undefined}
        />
        {about && <p className="run-about">About {about}</p>}
        {live && failed && <p className="strip is-failed">{failed}</p>}
        {live && asker?.asked && (
          <AskPanel
            key={`${asker.id} ${asker.asked.question}`}
            run={run}
            asker={asker}
            busy={agent.busy}
            onAnswer={(text) => void agent.answer(run, asker, text)}
          />
        )}
        {live && <CrewView run={run} places={agent.workers} />}
        {children && (
          <div className="run-app" data-k="app">
            {children}
          </div>
        )}
        {!live && (
          <RunEnded
            run={run}
            open={details}
            onOpen={setDetails}
            busy={agent.busy}
            undoBlocked={waitFor(exporting, uploads.busy)}
            retryBlocked={agent.blocked ?? exporting}
            failed={failed}
            onUndo={() => void agent.undo(run)}
            onRetry={() => void retry()}
            onDismiss={() => {
              onDismissed?.();
              void agent.dismiss(run);
            }}
          />
        )}
        <EarlierRuns runs={earlier} />
      </div>
    </section>
  );
}

// What of a run decides which cards and lines there are, and in what order.
function signature(run: RunView, details: boolean): string {
  const { planner, cards, waiting, over } = crewOf(run);
  const ids = [cards, waiting, over].map((tasks) => tasks.map((task) => task.id).join());
  return [isLive(run.state), planner !== null, askingAgent(run)?.id, details, ...ids].join(" ");
}
