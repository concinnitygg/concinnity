// What the page asks the person to look at: the link to the server, then the
// agent program a prompt would run.

import type { Link } from "../api/events";
import { blocked, pickedProvider, type AgentStatus } from "./agent";

export interface Attention {
  level: "warn" | "error";
  why: string;
  // The settings tab that deals with it, or null for none in particular.
  tab: string | null;
}

// What needs attention, or null when nothing does. `picked` is the agent
// program the settings name, if any. Nothing is said of the agent until
// `status` is read.
export function attention(link: Link, status: AgentStatus | null, picked: string | null): Attention | null {
  if (link === "lost") {
    return { level: "error", why: "The page lost the server and is trying to reach it again.", tab: null };
  }
  const why = status && blocked(status, pickedProvider(status, picked), false);
  return why ? { level: "warn", why, tab: "agent" } : null;
}
