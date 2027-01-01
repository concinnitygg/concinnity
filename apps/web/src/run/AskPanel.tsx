// The question a run's agent waits on: a big button for each answer it offers,
// and a line for another.

import { useState, type Ref } from "react";
import { runningTasks, type RunView, type TaskView } from "../state/agent";

export function AskPanel({
  ref,
  run,
  asker,
  busy,
  onAnswer,
}: {
  // The panel itself, for what leads to it.
  ref?: Ref<HTMLElement>;
  run: RunView;
  // The coordinator, the planner or the task that asks.
  asker: TaskView;
  // Whether a call is in flight.
  busy: boolean;
  onAnswer: (text: string) => void;
}) {
  const [text, setText] = useState("");
  const { asked } = asker;
  if (!asked) return null;
  const others = runningTasks(run).filter((task) => task.id !== asker.id && !task.asked).length;
  const send = () => {
    if (text.trim()) onAnswer(text.trim());
  };
  return (
    <section ref={ref} tabIndex={-1} className="ask" data-k="ask" aria-label="Question">
      <p className="ask-who" role="status">
        {asker.id === run.id ? "The coordinator" : asker.id === run.planner?.id ? "The planner" : asker.title} asks.
        {others > 0 && ` The other ${others === 1 ? "agent keeps" : "agents keep"} working.`}
      </p>
      <p className="ask-question">{asked.question}</p>
      {asked.choices.length > 0 && (
        <div className="ask-choices">
          {asked.choices.map((choice) => (
            <button key={choice} type="button" disabled={busy} onClick={() => onAnswer(choice)}>
              {choice}
            </button>
          ))}
        </div>
      )}
      <div className="ask-reply">
        <input
          aria-label="Your answer"
          placeholder={asked.choices.length > 0 ? "Or answer in your own words" : "Your answer"}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && !e.nativeEvent.isComposing && send()}
        />
        <button type="button" className="strip-button" disabled={busy || !text.trim()} onClick={send}>
          Answer
        </button>
      </div>
    </section>
  );
}
