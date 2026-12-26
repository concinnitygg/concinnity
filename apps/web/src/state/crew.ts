// A run's agents as the page draws them: a card for each at work, the tasks
// that wait, those that are over, and what is said of them all.

import { isLive, spendText, stateLabel, type RunView, type TaskView } from "./agent";

export interface Crew {
  // The agent that reads the prompt or plans its tasks, while one does.
  lead: TaskView | null;
  // The tasks with a card: each one running, and one that just failed until
  // the rest is planned again.
  cards: TaskView[];
  waiting: TaskView[];
  // The tasks that ended, in a line each.
  over: TaskView[];
  // The tasks that count toward the whole: not those skipped, nor a failed one
  // a later plan makes up for.
  counted: TaskView[];
}

export function crewOf(run: RunView): Crew {
  const tasks = run.tasks ?? [];
  const live = (agent?: TaskView | null) => (agent && isLive(agent.state) ? agent : null);
  const lead = live(run.planner) ?? live(run.coordinator);
  const newest = Math.max(0, ...tasks.map((task) => task.plan ?? 0));
  const fresh = (task: TaskView) =>
    task.state === "failed" && !lead && isLive(run.state) && (task.plan ?? 0) === newest;
  // A fix handed to the planner never counts: the planner's tasks take its
  // place.
  const madeUp = (task: TaskView) =>
    task.state === "failed" && (task.fix === "handed" || (isLive(run.state) && !fresh(task)));
  const cards = tasks.filter((task) => isLive(task.state) || fresh(task));
  return {
    lead,
    cards,
    waiting: tasks.filter((task) => task.state === "pending"),
    over: tasks.filter((task) => !cards.includes(task) && task.state !== "pending" && task.state !== "skipped"),
    counted: tasks.filter((task) => task.state !== "skipped" && !madeUp(task)),
  };
}

// `n` of `one`: "1 agent", "2 agents".
export function plural(n: number, one: string): string {
  return `${n} ${one}${n === 1 ? "" : "s"}`;
}

// What a run going on says of its agents: how many work, how far they are and
// the tokens they have all used.
export function headline(run: RunView, crew: Crew): { says: string; rest: string } {
  const { lead, cards, counted } = crew;
  const spent = spendText(run.spend);
  const withSpent = (rest: string) => [rest, spent].filter(Boolean).join(" \u00b7 ");
  if (lead && lead === run.coordinator) {
    return {
      says: lead.state === "asking" ? "Waiting for your answer" : "Reading your message",
      rest: withSpent("One agent answers it, or sends it on"),
    };
  }
  if (lead) {
    // A fix handed to the planner was never planned, and one that failed on
    // its own was the first plan.
    const again = (run.tasks ?? []).some((task) => task.fix !== "handed");
    const asks = lead.state === "asking";
    return {
      says: asks ? "Waiting for your answer" : again ? "Planning again" : "Planning the work",
      rest: withSpent(
        again
          ? "A task didn't work, so its part is being planned another way"
          : "One agent reads the request and splits it into tasks",
      ),
    };
  }
  const working = cards.filter((task) => isLive(task.state) && task.state !== "asking").length;
  const asking = cards.some((task) => task.state === "asking");
  const failed = counted.filter((task) => task.state === "failed").length;
  const done = `${counted.filter((task) => task.state === "done").length} of ${plural(counted.length, "task")} done`;
  return {
    says: working > 0 ? `${plural(working, "agent")} working` : asking ? "Waiting for your answer" : stateLabel(run.state),
    rest: withSpent(counted.length === 0 ? "" : failed > 0 ? `${done}, ${failed} didn't work` : done),
  };
}

// What the planner's card says it did once the tasks are planned: those that
// count toward the whole, but for the look at the whole at the end, which is not
// of its plan.
export function plannedText({ counted }: Crew): string {
  const planned = counted.filter((task) => !task.polish && !task.fix);
  return `Planned ${plural(planned.length, "task")}`;
}

// What the coordinator's card says it did once it sent the prompt on.
export function sentText(run: RunView): string {
  return (run.tasks ?? []).some((task) => task.fix) ? "Sent a small fix to a worker" : "Sent it to the planner";
}

// The places the cards are in, by task id or null for a free one, now that
// `ids` have a card. A card stays in its place while it lasts, and a new one
// takes the first that is free, else one more at the end. A place left free is
// kept while no more than `places` are there, for the next task to take; past
// that they go from the last one back, so the fewest cards move up. The same
// array when nothing changed.
export function seated(had: (string | null)[], ids: string[], places: number): (string | null)[] {
  const next = had.map((id) => (id !== null && ids.includes(id) ? id : null));
  for (const id of ids) {
    if (next.includes(id)) continue;
    const free = next.indexOf(null);
    if (free < 0) next.push(id);
    else next[free] = id;
  }
  for (let i = next.length - 1; i >= 0 && next.length > places; i--) {
    if (next[i] === null) next.splice(i, 1);
  }
  return next.length === had.length && next.every((id, i) => id === had[i]) ? had : next;
}
