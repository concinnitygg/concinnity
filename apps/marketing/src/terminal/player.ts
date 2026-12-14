import { schedule, type Cue, type Pace, type Step } from "./schedule";

const PACE: Pace = { beforeCommandMs: 700, typeMs: 45, afterCommandMs: 380, outputMs: 90 };

// The share of the terminal that must be on screen before it plays.
const VISIBLE = 0.45;

interface Row {
  element: HTMLElement;
  // A command's text and the element it is typed into.
  command?: { text: string; code: HTMLElement };
}

/** Plays the session in `root` when it scrolls into view, and again from its replay button. */
export function initTerminal(root: HTMLElement): void {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    return;
  }
  const rows = [...root.querySelectorAll<HTMLElement>("[data-row]")].map(readRow);
  const cues = schedule(rows.map(stepOf), PACE);
  let timers: number[] = [];

  const play = () => {
    timers.forEach(clearTimeout);
    rows.forEach(hide);
    timers = cues.map((cue) => setTimeout(() => show(rows, cue), cue.atMs));
  };

  rows.forEach(hide);
  root.classList.add("is-live");
  root.querySelector("[data-replay]")?.addEventListener("click", play);

  const observer = new IntersectionObserver(
    (entries) => {
      if (entries.some((entry) => entry.isIntersecting)) {
        observer.disconnect();
        play();
      }
    },
    { threshold: VISIBLE },
  );
  observer.observe(root);
}

function readRow(element: HTMLElement): Row {
  const code = element.dataset.row === "command" ? element.querySelector("code") : null;
  return code ? { element, command: { text: code.textContent, code } } : { element };
}

function stepOf(row: Row): Step {
  if (row.command) {
    return { kind: "command", text: row.command.text };
  }
  const pause = row.element.dataset.pause;
  return { kind: "output", pauseMs: pause === undefined ? undefined : Number(pause) };
}

function hide(row: Row): void {
  row.element.classList.add("is-pending");
  row.element.classList.remove("is-typing");
  if (row.command) {
    row.command.code.textContent = "";
  }
}

function show(rows: readonly Row[], cue: Cue): void {
  for (const row of rows) {
    row.element.classList.remove("is-typing");
  }
  const row = rows[cue.step];
  row.element.classList.remove("is-pending");
  if (row.command) {
    row.command.code.textContent = row.command.text.slice(0, cue.chars);
    row.element.classList.add("is-typing");
  }
}
