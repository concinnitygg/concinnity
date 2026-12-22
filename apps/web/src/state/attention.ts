// What the page asks the person to look at: the link to the server, then the
// agent program a prompt would run.

import type { Link } from "../api/events";
import { blocked, pickedProvider, type AgentStatus } from "./agent";
import { AGENT_TAB, COMPUTER_TAB } from "./routes";

export interface Attention {
  level: "warn" | "error";
  why: string;
  // The settings tab that deals with it.
  tab: string;
}

// What needs attention, or null when nothing does. `picked` is the agent
// program the settings name, if any. Nothing is said of the agent until
// `status` is read, and nothing of a folder no prompt can run in, which no
// setting changes.
export function attention(link: Link, status: AgentStatus | null, picked: string | null): Attention | null {
  if (link === "lost") {
    return { level: "error", why: "The page lost the server and is trying to reach it again.", tab: COMPUTER_TAB };
  }
  const why = status && blocked({ ...status, refusal: null }, pickedProvider(status, picked), false);
  return why ? { level: "warn", why, tab: AGENT_TAB } : null;
}
