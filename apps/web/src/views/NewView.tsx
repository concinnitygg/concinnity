// The page a new application is asked for on: what it can start from, over the
// prompt, which the page holds at its bottom. In a folder that is no place for
// apps, or with none open, it asks for one first.

import { FolderNeeded } from "../components/FolderNeeded";
import { SessionNotices } from "../components/SessionNotices";
import { SessionPanel } from "../components/SessionPanel";
import { Wizard } from "../components/Wizard";
import type { Draft } from "../state/drafts";
import type { SessionControl } from "./useSession";

export function NewView({
  homeless,
  why,
  control,
  draft,
  onDraft,
  onCue,
}: {
  // Whether apps have nowhere to be kept, and why, if the server says.
  homeless: boolean;
  why: string | null;
  control: SessionControl;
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
      {homeless ? <FolderNeeded why={why} /> : <Wizard draft={draft} onDraft={onDraft} onCue={onCue} />}
    </div>
  );
}
