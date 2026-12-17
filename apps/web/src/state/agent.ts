// The prompt's runs as the page knows them: from the feed's `agent` events and
// from `agent/status`. Each run carries a revision the server raises on every
// change, so an older copy never replaces a newer one.

export type RunState =
  | "starting"
  | "working"
  | "asking"
  | "checking"
  | "done"
  | "failed"
  | "stopped"
  | "undone";

export interface Question {
  question: string;
  choices: string[];
}

export type FileChangeKind = "added" | "changed" | "removed";

export interface FileChange {
  path: string;
  change: FileChangeKind;
}

export interface Spend {
  usd: number;
  // Whether it is an estimate at list price, as under a subscription.
  estimate: boolean;
}

// One run, as the server reports it.
export interface RunView {
  id: string;
  folder: string;
  prompt: string;
  state: RunState;
  rev: number;
  started: number;
  ended: number | null;
  steps: string[];
  said: string | null;
  asked: Question | null;
  spend: Spend;
  summary: string | null;
  decisions: string[];
  // The files its agent changed, which an undo puts back.
  files: FileChange[];
  // The files something else changed while it ran, which no undo touches.
  others: FileChange[];
  error: string | null;
  undoable: boolean;
}

// Where the agent program is, and whether it is signed in.
export interface AgentStatus {
  found: { path: string; version: string } | null;
  login: { state: "in"; method: string } | { state: "out" } | { state: "unknown"; why: string } | null;
}

// Runs by their id.
export type Runs = Record<string, RunView>;

// `runs` with each of `views` folded in where it is newer.
export function foldRuns(runs: Runs, views: RunView[]): Runs {
  let next = runs;
  for (const view of views) {
    const kept = next[view.id];
    if (kept && kept.rev >= view.rev) continue;
    if (next === runs) next = { ...runs };
    next[view.id] = view;
  }
  return next;
}

// The runs of `folder`, newest first.
export function runsOf(runs: Runs, folder: string | null): RunView[] {
  return Object.values(runs)
    .filter((run) => folder === null || run.folder === folder)
    .sort((a, b) => b.started - a.started || Number(b.id) - Number(a.id));
}

// Whether the run is still going.
export function isLive(state: RunState): boolean {
  return state === "starting" || state === "working" || state === "asking" || state === "checking";
}

const LABELS: Record<RunState, string> = {
  starting: "Starting",
  working: "Working",
  asking: "Needs your answer",
  checking: "Checking",
  done: "Done",
  failed: "Failed",
  stopped: "Stopped",
  undone: "Undone",
};

export function stateLabel(state: RunState): string {
  return LABELS[state];
}

// What a run has cost, as a person reads it.
export function spendText(spend: Spend): string {
  if (spend.usd <= 0) return "";
  const amount = spend.usd < 0.01 ? "<$0.01" : `$${spend.usd.toFixed(2)}`;
  return spend.estimate ? `about ${amount}` : amount;
}

// Whether a run's line shows over the bar: a run the user stopped or undid
// says nothing they do not know, unless it left changes to undo.
export function worthShowing(run: RunView): boolean {
  return !(run.state === "stopped" || run.state === "undone") || run.undoable;
}

// The longest summary a finished run's line shows.
export const SUMMARY_CHARS = 140;

// A finished run in one line: how it ended, what it changed and cost, and what
// it said, cut to fit. A run the user stopped needs no word on how it ended.
export function resultLine(run: RunView): string {
  const parts = run.state === "stopped" ? [] : [stateLabel(run.state)];
  const n = run.files.length;
  if (n > 0) parts.push(n === 1 ? "1 file changed" : `${n} files changed`);
  const spend = spendText(run.spend);
  if (spend) parts.push(spend);
  const said = run.error ?? run.summary;
  if (said) {
    const line = said.replace(/\s+/g, " ").trim();
    parts.push(line.length > SUMMARY_CHARS ? `${line.slice(0, SUMMARY_CHARS - 3).trimEnd()}...` : line);
  }
  return parts.join(" \u00b7 ");
}

// Why no prompt can be sent, or null when one can.
export function blocked(agent: AgentStatus | null, live: boolean): string | null {
  if (!agent) return "Looking for Claude Code";
  if (!agent.found) return "Claude Code was not found. Install it, or set where it is in Settings.";
  if (agent.login?.state === "out") return "Claude Code is not signed in. Run claude auth login.";
  if (live) return "A prompt is running";
  return null;
}
