// The agents of a run going on: how many work and how far they are, the
// coordinator or the planner, a card for each agent at work on a branch from it, the tasks that
// wait in a line that opens, and those that are over in a line each. A full card
// is always an agent, so the cards can be counted.

import { useState } from "react";
import {
  claimText,
  isLive,
  shownState,
  stateLabel,
  tallyText,
  taskFailureText,
  type RunState,
  type RunView,
  type TaskView,
} from "../state/agent";
import { crewOf, headline, plannedText, plural, seated, sentText } from "../state/crew";
import { Fold } from "./Fold";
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
  const { cards, waiting, over } = crew;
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
      </div>
      {run.planner ? (
        <LeadCard task={run.planner} title="Planner" doing="Planning" did={plannedText(crew)} />
      ) : (
        run.coordinator && <LeadCard task={run.coordinator} title="Coordinator" doing="Reading" did={sentText(run)} />
      )}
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

// The tasks that wait: how many, in a line that opens to a list of them.
function UpNext({ tasks }: { tasks: TaskView[] }) {
  return (
    <Fold name="next" kept="concinnity.up-next" label={`Up next: ${plural(tasks.length, "task")}`}>
      <ul className="crew-next" aria-label="Up next">
        {tasks.map((task) => (
          <li key={task.id}>
            <TaskMark state={task.state} />
            {task.title}
          </li>
        ))}
      </ul>
    </Fold>
  );
}

// The agent the others branch from, the coordinator until it passes the prompt
// to the planner: what it is `doing` while it works, and then what it `did`. It
// is as tall either way, so nothing under it moves. It opens as an agent's card
// does.
function LeadCard({ task, title, doing, did }: { task: TaskView; title: string; doing: string; did: string }) {
  const [open, setOpen] = useState(false);
  const planning = isLive(task.state);
  const now = planning ? (task.steps.at(-1) ?? task.said ?? "Reading your request") : did;
  return (
    <article className={`agent is-coordinator is-${task.state}`} data-k="coordinator" data-spawn="">
      <CardHead
        state={task.state}
        title={title}
        says={planning && task.state !== "asking" ? doing : stateLabel(task.state)}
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
// A small fix handed to the planner reads as passed on, not as failed.
function AgentCard({ task }: { task: TaskView }) {
  const [open, setOpen] = useState(false);
  const state = shownState(task);
  const ended = task.state === "failed";
  const now = ended ? taskFailureText(task) : (task.steps.at(-1) ?? task.said ?? "Starting");
  const says = task.fix === "handed" ? "Passed to the planner" : stateLabel(state);
  return (
    <article className={`agent is-${state}`} data-k={task.id} data-spawn="">
      <CardHead state={state} title={task.title} says={says} open={open} onOpen={setOpen} />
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
  state,
  title,
  says,
  open,
  onOpen,
}: {
  state: RunState;
  title: string;
  says: string;
  open: boolean;
  onOpen: (open: boolean) => void;
}) {
  return (
    <header>
      <TaskMark state={state} />
      <h3>
        <button type="button" aria-expanded={open} title={title} onClick={() => onOpen(!open)}>
          {title}
        </button>
      </h3>
      <span className="agent-state">{says}</span>
    </header>
  );
}
