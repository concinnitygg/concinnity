// The agents of a run going on: how many work and how far they are, the
// coordinator, a card for each agent at work on a branch from it, the tasks that
// wait in a line that opens, and those that are over in a line each. A full card
// is always an agent, so the cards can be counted.

import { useState } from "react";
import { claimText, isLive, stateLabel, tallyText, taskFailureText, type RunView, type TaskView } from "../state/agent";
import { crewOf, headline, plannedText, plural, seated } from "../state/crew";
import { isKept, keep } from "../state/kept";
import { Caret } from "./Caret";
import { TaskLines, TaskMark, TaskMore } from "./TaskLines";

export function CrewView({
  run,
  places,
}: {
  run: RunView;
  // How many of its tasks may run at once.
  places: number;
}) {
  const crew = crewOf(run);
  const { cards, waiting, over, counted } = crew;
  const { says, rest } = headline(run, crew);
  const [had, setSeats] = useState<(string | null)[]>([]);
  const seats = seated(
    had,
    cards.map((task) => task.id),
    // No more places than there are tasks to fill them.
    Math.min(places, cards.length + waiting.length),
  );
  if (seats !== had) setSeats(seats);
  return (
    <>
      <div className="crew-sum">
        <strong role="status">{says}</strong>
        <span>{rest}</span>
        {counted.length > 0 && (
          <span
            className="crew-marks"
            role="img"
            aria-label={counted.map((task) => `${task.title}: ${stateLabel(task.state)}`).join(", ")}
          >
            {counted.map((task) => (
              <TaskMark key={task.id} state={task.state} />
            ))}
          </span>
        )}
      </div>
      {run.coordinator && <CoordinatorCard task={run.coordinator} planned={plannedText(crew)} />}
      {cards.length > 0 && (
        <ul className="agents" aria-label="Agents at work">
          {seats.map((id, i) => {
            const task = cards.find((task) => task.id === id);
            return task ? (
              <li key={task.id}>
                <AgentCard task={task} />
              </li>
            ) : (
              <li key={`free ${i}`} className="is-free" aria-hidden="true" />
            );
          })}
        </ul>
      )}
      {waiting.length > 0 && <UpNext tasks={waiting} />}
      {over.length > 0 && <TaskLines label={plural(over.length, "ended task")} tasks={over} />}
    </>
  );
}

// Kept while the tasks that wait are listed.
const LISTED = "concinnity.up-next";

// The tasks that wait: how many, in a line that opens to a list of them. It
// stays open or closed from one prompt to the next.
function UpNext({ tasks }: { tasks: TaskView[] }) {
  const [open, setOpen] = useState(() => isKept(LISTED));
  const toggle = () => {
    setOpen(!open);
    keep(LISTED, !open);
  };
  return (
    <div className="crew-next" data-k="next">
      <button type="button" aria-expanded={open} onClick={toggle}>
        Up next: {plural(tasks.length, "task")}
        <Caret />
      </button>
      {open && (
        <ul aria-label="Up next">
          {tasks.map((task) => (
            <li key={task.id}>
              <TaskMark state={task.state} />
              {task.title}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

// The agent that plans the tasks, which the others branch from: what it does
// while it plans, and then how many it planned. It is as tall either way, so
// nothing under it moves. It opens as an agent's card does.
function CoordinatorCard({ task, planned }: { task: TaskView; planned: string }) {
  const [open, setOpen] = useState(false);
  const planning = isLive(task.state);
  const now = planning ? (task.steps.at(-1) ?? task.said ?? "Reading your request") : planned;
  return (
    <article className={`agent is-coordinator is-${task.state}`} data-k="coordinator" data-spawn="">
      <CardHead
        task={task}
        title="Coordinator"
        says={planning && task.state !== "asking" ? stateLabel("planning") : stateLabel(task.state)}
        open={open}
        onOpen={setOpen}
      />
      <p className="agent-row">
        {/* A new step fades in, in place. */}
        <span key={now} className="agent-now" title={now}>
          {now}
        </span>
        <span>{tallyText(task)}</span>
      </p>
      {open && <TaskMore task={task} brief />}
    </article>
  );
}

// One agent at work: what it does now and just did, where, and what it has
// used. It opens to its earlier steps, what it said and the files it changed.
function AgentCard({ task }: { task: TaskView }) {
  const [open, setOpen] = useState(false);
  const failed = task.state === "failed";
  const now = failed ? taskFailureText(task.error) : (task.steps.at(-1) ?? task.said ?? "Starting");
  return (
    <article className={`agent is-${task.state}`} data-k={task.id} data-spawn="">
      <CardHead task={task} title={task.title} says={stateLabel(task.state)} open={open} onOpen={setOpen} />
      <p key={now} className="agent-now" title={now}>
        {now}
      </p>
      {open ? <TaskMore task={task} brief /> : <p className="agent-prev">{task.steps.at(-2)}</p>}
      <p className="agent-meta">
        <span className="agent-where">{claimText(task.claim)}</span>
        <span>{tallyText(task)}</span>
      </p>
    </article>
  );
}

// An agent's name and how it stands. All of the card opens it.
function CardHead({
  task,
  title,
  says,
  open,
  onOpen,
}: {
  task: TaskView;
  title: string;
  says: string;
  open: boolean;
  onOpen: (open: boolean) => void;
}) {
  return (
    <header>
      <TaskMark state={task.state} />
      <h3>
        <button type="button" aria-expanded={open} title={title} onClick={() => onOpen(!open)}>
          {title}
        </button>
      </h3>
      <span className="agent-state">{says}</span>
    </header>
  );
}
