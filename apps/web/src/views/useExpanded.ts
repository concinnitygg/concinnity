// Which applications the sidebar shows the assets of, following the page.

import { useState } from "react";
import { NONE_EXPANDED, toggled, wentTo, type Expanded } from "../state/expanded";

export interface ExpandedView {
  expanded: Expanded;
  toggle: (app: string) => void;
  // Expand the application whose page is open, if it was collapsed.
  expandOpen: () => void;
}

// `at` is the address of the open application's page, or null.
export function useExpanded(at: string | null): ExpandedView {
  const [kept, setKept] = useState(NONE_EXPANDED);
  const expanded = kept.at === at ? kept : wentTo(kept, at);
  if (expanded !== kept) setKept(expanded);
  return {
    expanded,
    toggle: (app) => setKept((now) => toggled(now, app)),
    expandOpen: () => setKept((now) => wentTo(now, now.at)),
  };
}
