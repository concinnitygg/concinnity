// The log and the status lines the feed carries, and the status bar's view of
// them: the latest run of status lines, and the errors logged while it ran.

export interface LogEntry {
  seq: number;
  level: string;
  target: string;
  message: string;
  at: number;
}

// Where a long task stands.
export type StatusState = "running" | "done" | "failed";

// One status line of a long task. Every line of one task shares its `run`.
export interface StatusLine {
  seq: number;
  run: number;
  line: string;
  // How much of the task is done, from 0 to 1, when it can say.
  progress: number | null;
  state: StatusState;
  at: number;
}

// Every line of the latest run, oldest first.
export function latestRun(statuses: StatusLine[]): StatusLine[] {
  const last = statuses[statuses.length - 1];
  if (!last) return [];
  return statuses.filter((line) => line.run === last.run);
}

// The errors logged since a run began at `start`.
export function runErrors(logs: LogEntry[], start: number | undefined): LogEntry[] {
  if (start === undefined) return [];
  return logs.filter((line) => line.level === "ERROR" && line.at >= start);
}

// A progress fraction as a CSS width, or null when the line cannot say.
export function progressWidth(line: StatusLine): string | null {
  if (line.state !== "running" || line.progress === null) return null;
  return `${Math.round(Math.min(1, Math.max(0, line.progress)) * 100)}%`;
}
