// The prompt: a bar that asks an agent to change an application of the open
// project folder, or to make a new one, and takes files to add to the folder.
// It is held at the bottom of the page over what it is about, or stands in the
// page that asks for a new application, which says what it is about. Its text
// is kept by whoever shows it.

import { WAIT_FOR_RUN } from "../state/agent";
import type { App } from "../state/apps";
import type { Starter } from "../state/starters";
import { waitFor } from "../state/upload";
import { useHeldHeight } from "../views/useHeldHeight";
import type { Prompt } from "../views/usePrompt";
import { PromptBar } from "./PromptBar";

// What the bar is about: an application, or a new one of a kind, or of none
// when that is null.
export type Asking = { app: App } | { starter: Starter | null };

interface Props {
  prompt: Prompt;
  asking: Asking;
  // That the prompt going on waits for an answer its page does not ask for, or
  // null.
  unanswered: string | null;
  // What is typed in it.
  text: string;
  onText: (text: string) => void;
  // Told the prompt is about to go.
  onSending: () => void;
  // Told the prompt went, and the id of its run.
  onSent: (run: string) => void;
  // Stop the prompt going on about it, or null when none is.
  onStop: ((byKeyboard: boolean) => void) | null;
  // Why what was last asked of that one failed, or null.
  stopFailed: string | null;
  // The bar takes the cursor each time this changes to more than 0.
  cue: number;
  // Whether its page says what it is about, so the bar does not.
  bare?: boolean;
}

// The bar held at the bottom of the page.
export function PromptDock(props: Props) {
  // What the page scrolls to stops short of it (`run.css`).
  const dock = useHeldHeight("--dock-height");

  return (
    <div ref={dock} className="dock">
      <PromptAsk {...props} />
    </div>
  );
}

// The bar where its page puts it.
export function PromptAsk({
  prompt,
  asking,
  unanswered,
  text,
  onText,
  onSending,
  onSent,
  onStop,
  stopFailed,
  cue,
  bare,
}: Props) {
  const { agent, uploads, uploadBlocked, exporting } = prompt;
  const about = "app" in asking ? asking.app : null;
  const starter = "app" in asking ? null : (asking.starter?.label ?? null);
  const blocked = agent.blocked === WAIT_FOR_RUN ? (unanswered ?? WAIT_FOR_RUN) : agent.blocked;
  return (
    <PromptBar
      about={about}
      starter={starter}
      bare={bare}
      text={text}
      onText={onText}
      pick={agent.pick}
      blocked={waitFor(blocked ?? exporting, uploads.busy)}
      hushed={agent.hushed}
      busy={agent.busy}
      onSend={async (text) => {
        onSending();
        const run = await agent.prompt(text, about ? { app: about.file } : { starter });
        if (run !== null) onSent(run);
        return run !== null;
      }}
      onStop={onStop}
      uploads={uploads}
      uploadBlocked={uploadBlocked}
      cue={cue}
    >
      {agent.failed && <p className="strip is-failed">{agent.failed}</p>}
      {stopFailed && <p className="strip is-failed">{stopFailed}</p>}
    </PromptBar>
  );
}
