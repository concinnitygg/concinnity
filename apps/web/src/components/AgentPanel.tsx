// The prompt: a bar that asks an agent to change an application of the open
// project folder, or to make a new one, and takes files to add to the folder.
// The bar names what it is about and the prompt is sent about that. Its text
// is kept by whoever shows it, who is told once it is sent.

import type { App } from "../state/apps";
import type { Starter } from "../state/starters";
import { waitFor } from "../state/upload";
import type { Prompt } from "../views/usePrompt";
import { PromptBar } from "./PromptBar";

// What the bar is about: an application, or a new one from a starter, or
// from nothing when that is null.
export type Asking = { app: App } | { starter: Starter | null };

export function AgentPanel({
  prompt,
  asking,
  text,
  onText,
  onSent,
  onClose,
  eager,
  cue,
}: {
  prompt: Prompt;
  asking: Asking;
  // What is typed in it.
  text: string;
  onText: (text: string) => void;
  // Told the prompt went.
  onSent: () => void;
  // Close the bar, where it can be closed by itself.
  onClose?: () => void;
  // Whether it takes the cursor as it opens, and again each time `cue`
  // changes.
  eager?: boolean;
  cue?: number;
}) {
  const { agent, uploads, uploadBlocked } = prompt;
  const about = "app" in asking ? asking.app : null;
  const starter = "app" in asking ? null : asking.starter;

  return (
    <PromptBar
      about={about}
      starter={starter?.label ?? null}
      text={text}
      onText={onText}
      pick={agent.pick}
      blocked={waitFor(agent.blocked, uploads.busy)}
      hushed={agent.hushed}
      busy={agent.busy}
      onSend={async (text) => {
        const sent = await agent.prompt(text, about ? { app: about.file } : { starter: starter?.label ?? null });
        if (sent) onSent();
        return sent;
      }}
      uploads={uploads}
      uploadBlocked={uploadBlocked}
      onClose={onClose}
      eager={eager}
      cue={cue}
    >
      {agent.failed && <p className="strip is-failed">{agent.failed}</p>}
    </PromptBar>
  );
}
