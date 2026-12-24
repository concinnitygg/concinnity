// What was typed in a prompt bar and not sent, by what the bar was about.

import { useState } from "react";
import { withDraft, withoutGone, type Draft, type Drafts } from "../state/drafts";

// `files` are the applications `folder` has, archived ones included, or null
// while that is not settled. A draft about one the folder no longer has is
// dropped: one moved to the trash, or undone with its prompt.
export function useDrafts(
  folder: string | null,
  files: string[] | null,
): [Drafts, (key: string, to: Draft | null) => void] {
  const [drafts, setDrafts] = useState<Drafts>({});
  const current = files ? withoutGone(drafts, folder, files) : drafts;
  if (current !== drafts) setDrafts(current);
  return [drafts, (key, to) => setDrafts((drafts) => withDraft(drafts, key, to))];
}
