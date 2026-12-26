// The page a new application is asked for on, in one group before the person:
// the question, the prompt that answers it, and what it can start from. In a
// folder that is no place for apps, or with none open, it asks for one first.
// A prompt sent from it is shown here until its plan names the application:
// alone while it goes on, and over the question once it ended with none.

import type { ReactNode, RefObject } from "react";
import { FolderNeeded } from "../components/FolderNeeded";
import { RunSection } from "../components/RunSection";
import { SessionNotices } from "../components/SessionNotices";
import { SessionPanel } from "../components/SessionPanel";
import { Wizard } from "../components/Wizard";
import { isLive, type RunView } from "../state/agent";
import type { Draft } from "../state/drafts";
import { useHeldHeight } from "./useHeldHeight";
import type { Prompt } from "./usePrompt";
import type { SessionControl } from "./useSession";

export function NewView({
  homeless,
  why,
  control,
  bar,
  prompt,
  run,
  pointed,
  onRetried,
  draft,
  onDraft,
  onCue,
}: {
  // Whether apps have nowhere to be kept, and why, if the server says.
  homeless: boolean;
  why: string | null;
  control: SessionControl;
  // The prompt's bar.
  bar: ReactNode;
  prompt: Prompt;
  // The folder's latest prompt, when it asks for an application that is not
  // made, or null.
  run: RunView | null;
  // Holds the question an agent asks, or how the prompt ended, for what leads to
  // it.
  pointed: RefObject<HTMLElement | null>;
  // Told the prompt was sent again, and the id of its new run.
  onRetried: (run: string) => void;
  // What was typed and picked and not sent, and how to keep it.
  draft: Draft | undefined;
  onDraft: (draft: Draft) => void;
  // Put the cursor in the prompt.
  onCue: () => void;
}) {
  const live = run !== null && isLive(run.state);
  return (
    <div className="stage is-new">
      <SessionNotices session={control.session} failed={control.failed} />
      <SessionPanel control={control} />
      {run && <RunSection key={run.id} pointed={pointed} prompt={prompt} run={run} stops onRetried={onRetried} />}
      {live ? null : homeless ? (
        <FolderNeeded why={why} />
      ) : (
        <div className="new">
          <h2>What do you want to make?</h2>
          <HeldBar>{bar}</HeldBar>
          <Wizard draft={draft} onDraft={onDraft} onCue={onCue} />
        </div>
      )}
    </div>
  );
}

// The bar, held at the top of the page while what is under it scrolls. What
// the page scrolls to stops short of it (`wizard.css`).
function HeldBar({ children }: { children: ReactNode }) {
  const held = useHeldHeight("--bar-height");
  return (
    <div ref={held} className="new-bar">
      {children}
    </div>
  );
}
