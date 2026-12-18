// The button that opens one task's areas on a stage of their own, to fly
// around while the worker goes on.

import type { TaskView } from "../state/agent";

// What previewing a task takes: how to open one, and why none can open now.
export interface Previews {
  open: (task: TaskView) => void;
  blocked: string | null;
}

export function PreviewButton({ task, previews }: { task: TaskView; previews: Previews }) {
  return (
    <button
      type="button"
      className="strip-button"
      disabled={previews.blocked !== null}
      title={previews.blocked ?? `Fly around ${task.title}`}
      onClick={() => previews.open(task)}
    >
      Preview
    </button>
  );
}
