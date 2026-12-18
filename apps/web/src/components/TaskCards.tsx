// A card for each task of a run with several: its title, how it stands, where
// it works and what it cost, opening to its latest steps, what it said and the
// files it changed, with a button to preview it. What the agents are told stays
// hidden.

import { useState } from "react";
import { claimText, isLive, spendText, stateLabel, type RunView, type TaskView } from "../state/agent";
import { PreviewButton, type Previews } from "./PreviewButton";

export function TaskCards({ run, previews }: { run: RunView; previews: Previews }) {
  const [open, setOpen] = useState<string | null>(null);
  const tasks = run.tasks ?? [];
  const opened = tasks.find((task) => task.id === open) ?? null;
  return (
    <div className="tasks" aria-label="Tasks">
      <ol className="task-row">
        {tasks.map((task) => (
          <li key={task.id}>
            <button
              type="button"
              className={`task-card is-${task.state}${task.id === open ? " is-open" : ""}`}
              aria-expanded={task.id === open}
              title={stateLabel(task.state)}
              onClick={() => setOpen(task.id === open ? null : task.id)}
            >
              <span className={`task-dot${isLive(task.state) ? " is-live" : ""}`} aria-hidden="true" />
              <span className="task-title">{task.title}</span>
              <TaskMeta task={task} />
            </button>
            {task.preview && <PreviewButton task={task} previews={previews} />}
          </li>
        ))}
      </ol>
      {opened && <TaskDetail task={opened} />}
    </div>
  );
}

// Where a task works and what it cost, in a few words.
function TaskMeta({ task }: { task: TaskView }) {
  const meta = [claimText(task.claim), spendText(task.spend)].filter(Boolean).join(" \u00b7 ");
  return meta ? <span className="task-meta">{meta}</span> : null;
}

// One task opened: its latest steps, what it said, and the files it changed.
function TaskDetail({ task }: { task: TaskView }) {
  const said = task.error ?? task.summary ?? task.said;
  return (
    <div className="strip strip-list task-detail">
      <div className="strip-row">
        <span className="strip-state">{task.title}</span>
        <span className="strip-text">{stateLabel(task.state)}</span>
      </div>
      {said && <p className="task-said">{said}</p>}
      {task.steps.length > 0 && (
        <ul className="task-steps">
          {task.steps.map((step, i) => (
            <li key={i}>{step}</li>
          ))}
        </ul>
      )}
      {task.files.length > 0 && (
        <ul className="task-files">
          {task.files.map((file) => (
            <li key={file.path}>
              <code>{file.path}</code> <span>{file.change}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
