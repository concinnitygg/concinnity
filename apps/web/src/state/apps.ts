// The applications in a project folder and the session that runs one: which
// card the session is on, where it is between stopped and playing, and what
// the page says of it.

import type { Reply } from "../api/client";
import { baseName } from "../utils";
import { askingAgent, isLive, type RunView } from "./agent";
import type { SessionStatus } from "./feed";

// An application as `apps/list` reports it.
export interface App {
  // The name its `AppConfig` declares.
  name: string;
  // The file that declares it, as the project names it.
  file: string;
  // Where its card's picture comes from: the preview image it names, one taken
  // while it played or as an agent looked at it, or neither.
  preview: "named" | "captured" | null;
  // When a captured one was taken, which changes with each new one.
  taken?: number;
}

// An application in the project's archive, as `apps/archived` reports it.
export interface ArchivedApp {
  name: string;
  // The file it was archived from, which restoring puts it back at.
  file: string;
}

// How a card runs its application: for a person to play, or through its
// benchmark.
export type Mode = "play" | "bench";

// The call about the session that has not been answered.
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

// The session, and the process it runs in, from which the page takes a picture
// for the card of `app`, which `phase` says how it goes, or null when it takes
// none: one the card started and that plays, not a benchmark a picture would
// stall, for an application that names no preview of its own.
export function captureOf(app: App, phase: Phase, session: SessionStatus | null): number | null {
  if (app.preview === "named" || phase !== "running" || !session?.play || session.bench) return null;
  return session.pid ?? null;
}

// What tells `session-open` to run `app`, one of `apps`: its name, or its file
// when another has the same name.
export function opens(app: App, apps: App[]): { app: string } | { file: string } {
  const shared = apps.filter((other) => other.name === app.name).length > 1;
  return shared ? { file: app.file } : { app: app.name };
}

// The file of the application among `apps`, those in `folder`, that the
// session runs or last ran, or null when it is on something else.
export function appOf(session: SessionStatus | null, folder: string | null, apps: App[]): string | null {
  if (!session || session.demo || session.look || !folder || session.project !== folder) return null;
  const named = apps.filter((app) =>
    session.file ? app.file === session.file : session.app ? app.name === session.app : true,
  );
  return named.length === 1 ? named[0].file : null;
}

// Whether what `session` reports, such as its errors, is for the page of the
// application in `file`, one of `apps`, those in `folder`. An agent's look names
// no application: while open it is for the one the prompt going on is about,
// which `prompting` says this is.
export function reportsOn(
  session: SessionStatus | null,
  folder: string,
  apps: App[],
  file: string,
  prompting: boolean,
): boolean {
  if (session?.look) return session.open && prompting;
  return appOf(session, folder, apps) === file;
}

// The file of the application among `apps`, those in `folder`, that is on: the
// one being started, else the one the session runs or last ran.
export function onOf(
  starting: { folder: string; file: string } | null,
  session: SessionStatus | null,
  folder: string | null,
  apps: App[],
): string | null {
  if (starting) return starting.folder === folder ? starting.file : null;
  return appOf(session, folder, apps);
}

// Why an application in `phase` cannot be archived or trashed now, or null
// when it can.
export function changeBlocked(phase: Phase): string | null {
  return phase === "ready" || phase === "waiting" || phase === "crashed" ? null : "Stop it first";
}

// What an application is busy with: a session runs it, or a prompt still going
// is about it or has changed its file, or waits for an answer about it.
export type Work = "running" | "changing" | "asking";

// The applications among `apps`, those in `folder`, that are at work, by file.
export function workOf(
  session: SessionStatus | null,
  runs: Record<string, RunView>,
  folder: string | null,
  apps: App[],
): Map<string, Work> {
  const work = new Map<string, Work>();
  for (const run of Object.values(runs)) {
    if (run.folder !== folder || !isLive(run.state)) continue;
    // A task's files are listed once it is over, and what it writes before that.
    const changed = new Set([...run.files.map(({ path }) => path), ...(run.changing ?? [])]);
    for (const { file } of apps) {
      if (file === run.app && askingAgent(run)) work.set(file, "asking");
      else if (file === run.app || changed.has(file)) work.set(file, "changing");
    }
  }
  const on = session?.open ? appOf(session, folder, apps) : null;
  // The agents wait until they are answered, so that is said first.
  if (on && work.get(on) !== "asking") work.set(on, "running");
  return work;
}

// That the prompt going on waits for an answer, naming what it is about, or null
// when none does or it is about the application in `file` of `folder`, whose
// page asks for the answer. `apps` are those in `folder`.
export function answerWait(
  runs: Record<string, RunView>,
  folder: string | null,
  apps: App[],
  file: string | null,
): string | null {
  const run = Object.values(runs).find((one) => isLive(one.state) && askingAgent(one));
  if (!run) return null;
  if (run.folder !== folder) return "A prompt in another project needs your answer";
  if (run.app === undefined) return `${run.new ? "Your new app" : "A prompt"} needs your answer`;
  if (run.app === file) return null;
  return `${apps.find((app) => app.file === run.app)?.name ?? "Your new app"} needs your answer`;
}

// What an open session runs, as a person knows it.
export function sessionName(session: SessionStatus): string {
  if (session.demo) return "Demo";
  return session.app ?? baseName(session.file ?? session.project ?? session.world ?? "");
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

// What the page says of a session in `phase`, or null when there is nothing to
// say.
export function caption(phase: Phase, session: SessionStatus | null): string | null {
  switch (phase) {
    case "starting":
      return "Starting";
    case "stopping":
      return "Stopping";
    case "running":
      if (session?.bench) return "Benchmarking";
      return session?.play ? "Playing" : "Open, drawing when a client asks";
    case "not_responding":
      return "Not responding";
    case "waiting":
    case "ready":
    case "crashed":
      return endNote(session);
  }
}

// Why no application can start now, or null when one can: one session is open
// at a time.
export function startBlocked(session: SessionStatus | null, busy: Busy): string | null {
  if (!session) return "Waiting for the server";
  if (busy === "open") return "A session is starting";
  if (busy === "close") return "The session is stopping";
  if (!session.open) return null;
  return session.look ? "The agent is looking at its work" : `${sessionName(session)} is open. Stop it first.`;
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

// Changes whenever an application comes to a folder or its archive, or leaves.
export function placesKey(apps: App[], archived: ArchivedApp[]): string {
  return JSON.stringify([apps, archived].map((list) => list.map((one) => one.file)));
}

// Changes whenever a prompt's run may have added or removed an application. One
// that asks for a new one has it from when its plan names it. A run has its last
// state while its agent still closes. The server takes an unused application away
// after that, and only then says when the run ended.
export function appsRev(runs: Record<string, RunView>): string {
  return Object.values(runs)
    .map((run) => `${run.folder} ${run.id} ${run.app} ${run.state} ${run.ended} ${run.files.length}`)
    .sort()
    .join("\n");
}
