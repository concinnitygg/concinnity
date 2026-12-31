// What the header and the sidebar say beside an application's name of the prompt
// about it: that its agents work, that one asks something, or that something is
// wrong.

import { askingAgent, isLive, ownRunOf, type RunView } from "./agent";
import type { App } from "./apps";
import { crewOf, headline, plural } from "./crew";

// `issue` is a question that says the request will not be built as asked.
export type Signal = "working" | "question" | "issue" | "failed";

// What to say of `run`, or null for nothing. `seen` holds the ids of the failed
// runs the person was already led to.
export function signalOf(run: RunView, seen: string[]): Signal | null {
  if (run.state === "failed") return seen.includes(run.id) ? null : "failed";
  if (!isLive(run.state)) return null;
  const asked = askingAgent(run)?.asked;
  if (!asked) return "working";
  return asked.issue ? "issue" : "question";
}

// The same in words.
export function signalText(run: RunView, signal: Signal): string {
  const crew = crewOf(run);
  switch (signal) {
    case "working":
      return headline(run, crew).says;
    case "question":
      return "An agent needs your answer";
    case "issue": {
      // No task starts while an issue is open.
      const held = crew.waiting.length;
      const waits = `${plural(held, "task")} ${held === 1 ? "waits" : "wait"} for your answer`;
      return `There's an issue with your request${held > 0 ? `. ${waits}` : ""}`;
    }
    case "failed":
      return "Your last prompt didn't finish";
  }
}

// An application's signal, and the same in words.
export interface AppSignal {
  name: string;
  signal: Signal;
  says: string;
}

// The signals of those of `apps` that have one, by file. `runs` are their
// folder's, newest first.
export function signalsOf(apps: App[], runs: RunView[], seen: string[]): Map<string, AppSignal> {
  return new Map(
    apps.flatMap(({ name, file }) => {
      const run = ownRunOf(runs, file);
      const signal = run && signalOf(run, seen);
      return signal ? [[file, { name, signal, says: signalText(run, signal) }] as const] : [];
    }),
  );
}

// From what most needs the person: an issue holds every task back, a question
// at least one, and nothing waits for them once a prompt failed.
const NEED: Signal[] = ["issue", "question", "failed", "working"];

// The one of `signals` that most needs the person, or null when there is none.
export function neediest(signals: AppSignal[]): AppSignal | null {
  const need = ({ signal }: AppSignal) => NEED.indexOf(signal);
  return signals.reduce<AppSignal | null>((most, one) => (most && need(most) <= need(one) ? most : one), null);
}
