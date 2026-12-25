// What was typed in a prompt bar and not sent, by what the bar was about, kept
// in the tab so a reload loses none of it.

import { useEffect, useState } from "react";
import { keepInTab, readTab } from "../state/tab";
import { withDraft, withoutGone, type Draft, type Drafts } from "../state/drafts";

const KEPT = "concinnity.drafts";

// `files` are the applications `folder` has, archived ones included, or null
// while that is not settled. A draft about one the folder no longer has is
// dropped: one moved to the trash, or undone with its prompt.
export function useDrafts(
  folder: string | null,
  files: string[] | null,
): [Drafts, (key: string, to: Draft | null) => void] {
  const [drafts, setDrafts] = useState(() => (readTab(KEPT) ?? {}) as Drafts);
  const current = files ? withoutGone(drafts, folder, files) : drafts;
  if (current !== drafts) setDrafts(current);
  useEffect(() => keepInTab(KEPT, drafts), [drafts]);
  return [drafts, (key, to) => setDrafts((drafts) => withDraft(drafts, key, to))];
}
