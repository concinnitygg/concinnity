/** One row of a terminal session: a command that is typed out, or a line it prints. */
export type Step = { kind: "command"; text: string } | { kind: "output"; pauseMs?: number };

export interface Pace {
  /** The wait before a command starts typing. */
  beforeCommandMs: number;
  /** The time each typed character takes. */
  typeMs: number;
  /** The wait after a command's last character. */
  afterCommandMs: number;
  /** The wait before an output line that names none of its own. */
  outputMs: number;
}

/** Shows a step at a time, with the first `chars` characters of a command. */
export interface Cue {
  atMs: number;
  step: number;
  chars: number;
}

/** The cues that play `steps` in order: each command a character at a time, then its output. */
export function schedule(steps: readonly Step[], pace: Pace): Cue[] {
  const cues: Cue[] = [];
  let atMs = 0;
  steps.forEach((step, index) => {
    if (step.kind === "output") {
      atMs += step.pauseMs ?? pace.outputMs;
      cues.push({ atMs, step: index, chars: 0 });
      return;
    }
    atMs += pace.beforeCommandMs;
    for (let chars = 0; chars <= step.text.length; chars++) {
      cues.push({ atMs: atMs + chars * pace.typeMs, step: index, chars });
    }
    atMs += step.text.length * pace.typeMs + pace.afterCommandMs;
  });
  return cues;
}
