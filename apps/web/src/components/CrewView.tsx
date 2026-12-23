// The agents of a run going on: how many work and how far they are, a card for
// each one, the tasks that wait as chips, and those that are over in a line
// each. A full card is always an agent, so the cards can be counted.

import { useState } from "react";
import { claimText, stateLabel, tallyText, taskFailureText, type RunView, type TaskView } from "../state/agent";
import { crewOf, headline, plural, seated } from "../state/crew";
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
  const { planner, cards, waiting, over, counted } = crew;
  const { says, rest } = headline(run, crew);
  const [had, setSeats] = useState<(string | null)[]>([]);
  const seats = seated(
    had,
    cards.map((task) => task.id),
    // No more places than there are tasks to fill them.
    Math.min(places, cards.length + waiting.length),
  );
  if (seats !== had) setSeats(seats);
  // Once a task fails nothing starts until the rest is planned again.
  const filling = waiting.length > 0 && cards.length > 0 && !cards.some((task) => task.state === "failed");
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
      <div className="agents">
        {planner ? (
          <AgentCard
            task={planner}
            title="Planner"
            where="Splits the work into tasks"
            thing="planner"
            says={planner.state === "asking" ? undefined : stateLabel("planning")}
          />
        ) : (
          seats.map((id, i) => {
            const task = cards.find((task) => task.id === id);
            if (task) return <AgentCard key={task.id} task={task} title={task.title} where={claimText(task.claim)} />;
            return filling ? (
              <p key={i} className="agent-free">
                Free until the next task is ready
              </p>
            ) : null;
          })
        )}
      </div>
      {waiting.length > 0 && (
        <div className="crew-next">
          <span id="crew-next">Up next</span>
          <ul aria-labelledby="crew-next">
            {waiting.map((task) => (
              <li key={task.id} data-k={task.id} data-spawn="">
                <TaskMark state={task.state} />
                {task.title}
              </li>
            ))}
          </ul>
        </div>
      )}
      {over.length > 0 && <TaskLines label={plural(over.length, "ended task")} tasks={over} />}
    </>
  );
}

// One agent at work: what it does now and just did, where, and what it has
// used. It opens to its earlier steps, what it said and the files it changed.
function AgentCard({
  task,
  title,
  where,
  thing = task.id,
  says = stateLabel(task.state),
}: {
  task: TaskView;
  title: string;
  where: string | null;
  // What the page's motion knows it by.
  thing?: string;
  // How it stands, in a word.
  says?: string;
}) {
  const [open, setOpen] = useState(false);
  const failed = task.state === "failed";
  const now = failed ? taskFailureText(task.error) : (task.steps.at(-1) ?? task.said ?? "Starting");
  return (
    <article className={`agent is-${task.state}`} data-k={thing} data-spawn="">
      <header>
        <TaskMark state={task.state} />
        <h3>
          <button type="button" aria-expanded={open} title={title} onClick={() => setOpen(!open)}>
            {title}
          </button>
        </h3>
        <span className="agent-state">{says}</span>
      </header>
      {/* A new step fades in, in place. */}
      <p key={now} className="agent-now" title={now}>
        {now}
      </p>
      {open ? <TaskMore task={task} brief /> : <p className="agent-prev">{task.steps.at(-2)}</p>}
      <p className="agent-meta">
        <span className="agent-where">{where}</span>
        <span>{tallyText(task)}</span>
      </p>
    </article>
  );
}
