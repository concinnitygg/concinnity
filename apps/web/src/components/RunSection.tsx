// A prompt's run as a page shows it: the application first, if the page has it,
// then what was asked before, folded, and the prompt itself with what its agents
// do under it, or once it ended what came of it and what the person does to that.
// While it goes on the application and the prompt are held at the top as the page
// scrolls. The prompt comes from the bar it was sent in, and the agents from the
// prompt.

import { useRef, useState, type ReactNode, type Ref } from "react";
import { askingAgent, isLive, onlyAnswered, type RunView } from "../state/agent";
import { crewOf } from "../state/crew";
import { waitFor } from "../state/upload";
import type { PromptOn } from "../views/useAgent";
import { useHeldHeight } from "../views/useHeldHeight";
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
  pointed,
  prompt,
  run,
  about,
  stops,
  earlier = [],
  onRetried,
  onDismissed,
  children,
}: {
  // The question an agent asks, or how the prompt ended, for what leads to it.
  pointed?: Ref<HTMLElement>;
  prompt: Prompt;
  run: RunView;
  // The application it is about, or null to name none.
  about?: ReactNode;
  // Whether it can be stopped here, as the page has no other way to.
  stops: boolean;
  // The prompts before it that the page lists.
  earlier?: RunView[];
  // Told its prompt was sent again, and the id of the new run.
  onRetried?: (run: string) => void;
  // Told its line is being closed.
  onDismissed?: () => void;
  // The application itself, over the prompts.
  children?: ReactNode;
}) {
  const { agent, uploads, exporting } = prompt;
  const live = isLive(run.state);
  const asker = askingAgent(run);
  const [details, setDetails] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useMoves(box, signature(run, details), run.prompt);
  // What is held under one, and what the page scrolls to, stop short of them
  // (`run.css`).
  const heldApp = useHeldHeight("--app-height");
  const heldMessage = useHeldHeight("--message-height");
  // Sent again about the application it was about, while that is still
  // there: one started for it went with it when nothing of the run is kept.
  const again: PromptOn = run.app && (!run.new_app || run.undoable) ? { app: run.app } : { starter: null };
  const retry = async () => {
    const id = await agent.retry(run, again);
    if (id !== null) onRetried?.(id);
  };
  const failed = agent.failedOn(run);
  const dismiss = () => {
    onDismissed?.();
    void agent.dismiss(run);
  };
  // An answer has no line under it, unless there is something to say there.
  const bare = onlyAnswered(run) && failed === null;
  return (
    <section className="run" aria-label="Prompt">
      <div ref={box} className="run-box">
        {children && (
          <div ref={heldApp} className={`run-app${live ? " is-held" : ""}`} data-k="app">
            {children}
          </div>
        )}
        <EarlierRuns runs={earlier} />
        <RunMessage
          ref={heldMessage}
          text={run.prompt}
          time={live && <RunTime started={run.started} />}
          held={live}
          busy={agent.busy}
          onStop={live && stops && agent.known ? () => void agent.stop(run) : undefined}
          onDismiss={bare ? dismiss : undefined}
        >
          {!live && (
            <RunEnded
              ref={pointed}
              run={run}
              bare={bare}
              open={details}
              onOpen={setDetails}
              busy={agent.busy}
              undoBlocked={waitFor(exporting, uploads.busy)}
              retryBlocked={agent.blocked ?? exporting}
              failed={failed}
              onUndo={() => void agent.undo(run)}
              onRetry={() => void retry()}
              onDismiss={dismiss}
            />
          )}
        </RunMessage>
        {about && <p className="run-about">About {about}</p>}
        {/* Else the bar says it, beside its Stop. */}
        {live && (stops || !agent.known) && failed && <p className="strip is-failed">{failed}</p>}
        {live && asker?.asked && (
          <AskPanel
            ref={pointed}
            key={`${asker.id} ${asker.asked.question}`}
            run={run}
            asker={asker}
            busy={agent.busy}
            onAnswer={(text) => void agent.answer(run, asker, text)}
          />
        )}
        {live && <CrewView run={run} places={agent.workers} />}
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
