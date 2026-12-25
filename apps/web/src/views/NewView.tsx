// The page a new application is asked for on, in one group before the person:
// the question, the prompt that answers it, and what it can start from. In a
// folder that is no place for apps, or with none open, it asks for one first.

import type { ReactNode } from "react";
import { FolderNeeded } from "../components/FolderNeeded";
import { SessionNotices } from "../components/SessionNotices";
import { SessionPanel } from "../components/SessionPanel";
import { Wizard } from "../components/Wizard";
import type { Draft } from "../state/drafts";
import { useHeldHeight } from "./useHeldHeight";
import type { SessionControl } from "./useSession";

export function NewView({
  homeless,
  why,
  control,
  bar,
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
  // What was typed and picked and not sent, and how to keep it.
  draft: Draft | undefined;
  onDraft: (draft: Draft) => void;
  // Put the cursor in the prompt.
  onCue: () => void;
}) {
  return (
    <div className="stage is-new">
      <SessionNotices session={control.session} failed={control.failed} />
      <SessionPanel control={control} />
      {homeless ? (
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
