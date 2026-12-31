// Which applications the sidebar shows the assets of: the one opened last, and
// each the person expanded by hand. Each is named by its page's address.

export interface Expanded {
  // The application whose page is open, or null.
  at: string | null;
  // The one expanded because its page was opened, until another's is.
  opened: string | null;
  // Those expanded by hand, which stay so until collapsed by hand.
  byHand: string[];
}

export const NONE_EXPANDED: Expanded = { at: null, opened: null, byHand: [] };

export function isExpanded({ opened, byHand }: Expanded, app: string): boolean {
  return app === opened || byHand.includes(app);
}

// Once the page of `app` is the open one, or no application's is.
export function wentTo(expanded: Expanded, app: string | null): Expanded {
  return { ...expanded, at: app, opened: app ?? expanded.opened };
}

// Once the person expanded or collapsed `app`.
export function toggled(expanded: Expanded, app: string): Expanded {
  const { opened, byHand } = expanded;
  if (!isExpanded(expanded, app)) return { ...expanded, byHand: [...byHand, app] };
  return { ...expanded, opened: opened === app ? null : opened, byHand: byHand.filter((one) => one !== app) };
}
