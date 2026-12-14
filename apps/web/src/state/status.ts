// The status bar's view of the feed: the latest run of status lines, and the
// errors logged while it ran.

import type { LogEntry, StatusLine } from "./feed";

// Every line of the latest run, oldest first.
export function latestRun(statuses: StatusLine[]): StatusLine[] {
  const last = statuses[statuses.length - 1];
  if (!last) return [];
  return statuses.filter((line) => line.run === last.run);
}

// The errors logged since `run` began.
export function runErrors(logs: LogEntry[], run: StatusLine[]): LogEntry[] {
  const first = run[0];
  if (!first) return [];
  return logs.filter((line) => line.level === "ERROR" && line.at >= first.at);
}

// A progress fraction as a CSS width, or null when the line cannot say.
export function progressWidth(line: StatusLine): string | null {
  if (line.state !== "running" || line.progress === null) return null;
  return `${Math.round(Math.min(1, Math.max(0, line.progress)) * 100)}%`;
}
