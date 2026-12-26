// What the header says beside an application's name of the prompt about it: that
// its agents work, that one asks something, or that something is wrong.

import { askingAgent, isLive, type RunView } from "./agent";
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
