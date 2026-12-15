// What the home page's cards stand for: what each one plays, where the session
// is between stopped and playing, and what the page says of it.

import type { Reply } from "../api/client";
import type { SessionStatus } from "../state/feed";

// What a card plays.
export interface Card {
  id: string;
  title: string;
}

// The demo, which the server downloads.
export const DEMO: Card = { id: "demo", title: "Demo" };

// The cards the page shows.
export const CARDS: Card[] = [DEMO];

// What `demo/preview` answers: the demo's PNG in base64, or null when it has
// none.
export interface PreviewReply {
  png: string | null;
}

// The image a card shows for a preview reply, or null for its plain art.
export function previewSrc(reply: PreviewReply): string | null {
  return reply.png ? `data:image/png;base64,${reply.png}` : null;
}

// How a card runs what it plays: for a person to play, or through its
// benchmark.
export type Mode = "play" | "bench";

// The card a session is on and how it runs.
export interface Run {
  id: string;
  mode: Mode;
}

// The run an open session is, or none when no card plays what it is on.
export function liveRun(session: SessionStatus): Run | null {
  return session.demo ? { id: DEMO.id, mode: session.bench ? "bench" : "play" } : null;
}

export function sameRun(a: Run | null, b: Run | null): boolean {
  return a?.id === b?.id && a?.mode === b?.mode;
}

// The call a card made that has not been answered.
export type Busy = "open" | "close" | null;

export type Phase =
  | "waiting"
  | "ready"
  | "starting"
  | "running"
  | "not_responding"
  | "stopping"
  | "crashed";

export function phaseOf(session: SessionStatus | null, busy: Busy): Phase {
  if (busy === "open") return "starting";
  if (busy === "close") return "stopping";
  if (!session) return "waiting";
  if (!session.open) return session.state === "crashed" ? "crashed" : "ready";
  switch (session.state) {
    case "starting":
    case "not_responding":
    case "stopping":
      return session.state;
    default:
      return "running";
  }
}

// Whether a card offers to restart its session: while it runs and nothing is
// in flight.
export function restartable(phase: Phase, busy: Busy): boolean {
  return phase === "running" && busy === null;
}

// What one card shows: the session's phase on the card it is on, and ready on
// every other once the server answers.
export function cardPhase(id: string, live: string | null, phase: Phase): Phase {
  if (id === live) return phase;
  return phase === "waiting" ? "waiting" : "ready";
}

// One of a card's two buttons, as it reads and acts now.
export interface Action {
  label: string;
  enabled: boolean;
  // Whether it is waiting on the server.
  busy: boolean;
  // Whether pressing it stops the session it started.
  stops: boolean;
}

const START: Record<Mode, string> = { play: "Play", bench: "Bench" };

// The button for `mode` on a card in `phase`, whose session runs as `running`.
// The button that started a session follows it and stops it; the other waits.
export function actionOf(mode: Mode, phase: Phase, running: Mode): Action {
  const idle = { label: START[mode], busy: false, stops: false };
  if (phase === "ready" || phase === "crashed") return { ...idle, enabled: true };
  if (phase === "waiting" || mode !== running) return { ...idle, enabled: false };
  switch (phase) {
    case "starting":
      return { label: "Starting", enabled: false, busy: true, stops: false };
    case "running":
    case "not_responding":
      return { label: "Stop", enabled: true, busy: false, stops: true };
    case "stopping":
      return { label: "Stopping", enabled: false, busy: true, stops: true };
  }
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

// The component an open was refused for lacking, or null for any other reply.
export function missingTool(reply: Reply): string | null {
  return reply.code === "missing_tool" && typeof reply.component === "string" ? reply.component : null;
}

// What a card says when a shader tool it needs is missing, and while it
// downloads.
export function missingNote(component: string, downloading: boolean): string {
  const tool = component === "tint" ? "WebGPU shader translator" : "shader compiler";
  return downloading ? `Installing the ${tool}` : `The ${tool} isn't installed`;
}

// What a card says while a session it is not on holds the machine.
export const TAKEN = "Another session is open";

export function caption(phase: Phase, session: SessionStatus | null): string {
  switch (phase) {
    case "waiting":
      return "Waiting for the server";
    case "starting":
      return "Starting";
    case "stopping":
      return "Stopping";
    case "running":
      if (session?.bench) return "Benchmarking";
      return session?.play ? "Playing" : "Open, drawing when a client asks";
    case "not_responding":
      return "Not responding";
    case "ready":
    case "crashed":
      return endNote(session) ?? "Ready";
  }
}

// What a crashed session's process last wrote to stderr, or null when there is
// none to show.
export function crashOutput(session: SessionStatus | null): string | null {
  if (session?.open !== false || session.state !== "crashed") return null;
  const lines = session.stderr_tail ?? [];
  return lines.length > 0 ? lines.join("\n") : null;
}
