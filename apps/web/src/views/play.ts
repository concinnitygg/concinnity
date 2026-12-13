// What the play button stands for: where the session is between stopped and
// playing, and what the page says of it.

import type { SessionStatus } from "../state/feed";

// The call the button made that has not been answered.
export type Busy = "open" | "close" | null;

export type Phase = "waiting" | "ready" | "starting" | "running" | "stopping";

export function phaseOf(session: SessionStatus | null, busy: Busy): Phase {
  if (busy === "open") return "starting";
  if (busy === "close") return "stopping";
  if (!session) return "waiting";
  return session.open ? "running" : "ready";
}

// How the last session ended, when it is worth saying: one the page closed
// itself ended as asked.
export function endNote(session: SessionStatus | null): string | null {
  if (!session || session.open) return null;
  // `ended` goes on to tell a client what to call next.
  const end = session.ended?.split(";")[0] ?? session.end;
  if (!end || end === "closed") return null;
  return end.charAt(0).toUpperCase() + end.slice(1);
}

export function caption(phase: Phase, session: SessionStatus | null): string {
  switch (phase) {
    case "waiting":
      return "Waiting for the server";
    case "starting":
      return "Starting";
    case "stopping":
      return "Stopping";
    case "running":
      return session?.play ? "Playing" : "Open, drawing when a client asks";
    case "ready":
      return endNote(session) ?? "Ready";
  }
}
