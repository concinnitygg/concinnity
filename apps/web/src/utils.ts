// Formatting shared by the views.

// A time of day, from milliseconds since the epoch.
export function fmtTime(ms: number): string {
  return new Date(ms).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

// A duration in milliseconds, in the unit that reads best.
export function fmtDuration(ms: number): string {
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)} s`;
}

// What went wrong, as a person reads it.
export function why(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}
