// The levels the server's log carries, least severe first.

export const LEVELS = ["INFO", "WARN", "ERROR"] as const;

export type Level = (typeof LEVELS)[number];

// Whether `level` is `floor` or more severe. A level the page does not know
// counts as the least.
export function atLeast(level: string, floor: Level): boolean {
  return Math.max(LEVELS.indexOf(level as Level), 0) >= LEVELS.indexOf(floor);
}
