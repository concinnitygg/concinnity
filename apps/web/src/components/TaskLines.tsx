// A run's tasks in a line each: how it stands, its title, what it changed and
// used, and how long it worked. A line opens to the task's steps, what it said and the files it
// changed. What the agents are told stays hidden.

import { useState } from "react";
import { shownState, stateLabel, tallyText, tookText, type RunState, type TaskView } from "../state/agent";

export function TaskLines({ label, tasks }: { label: string; tasks: TaskView[] }) {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <ul className="task-lines" aria-label={label}>
      {tasks.map((task) => (
        <li key={task.id} data-k={task.id} data-spawn="">
          <button type="button" aria-expanded={task.id === open} onClick={() => setOpen(task.id === open ? null : task.id)}>
            <TaskMark state={shownState(task)} />
            <span className="task-line-title">{task.title}</span>
            <small>
              {[task.state !== "done" && (task.fix === "handed" ? "Passed to the planner" : stateLabel(task.state)), tallyText(task), tookText(task)]
                .filter(Boolean)
                .join(" \u00b7 ")}
            </small>
          </button>
          {task.id === open && <TaskMore task={task} />}
        </li>
      ))}
    </ul>
  );
}

// A dot that says how a task stands, to who sees it.
export function TaskMark({ state }: { state: RunState }) {
  return <span className={`mark is-${state}`} aria-hidden="true" />;
}

// The rest of a task: its earlier steps, the latest first, what it said and
// the files it changed. One that failed says why in full, unless `brief`.
export function TaskMore({ task, brief = false }: { task: TaskView; brief?: boolean }) {
  const said = (brief ? null : task.error) ?? task.summary ?? task.said;
  const steps = task.steps.slice(0, -1).reverse();
  return (
    <div className="task-more">
      {said && <p>{said}</p>}
      {steps.length > 0 ? (
        <ul>
          {steps.map((step, i) => (
            <li key={i}>{step}</li>
          ))}
        </ul>
      ) : (
        <p>No earlier steps</p>
      )}
      {task.files.length > 0 && (
        <ul>
          {task.files.map((file) => (
            <li key={file.path}>
              <code>{file.path}</code> {file.change}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
