// The prompt, held at the bottom of the page over what it is about: a bar that
// asks an agent to change an application of the open project folder, or to make
// a new one, and takes files to add to the folder. Its text is kept by whoever
// shows it.

import { useLayoutEffect, useRef } from "react";
import type { App } from "../state/apps";
import type { Starter } from "../state/starters";
import { waitFor } from "../state/upload";
import type { Prompt } from "../views/usePrompt";
import { PromptBar } from "./PromptBar";

// What the bar is about: an application, or a new one of a kind, or of none
// when that is null.
export type Asking = { app: App } | { starter: Starter | null };

export function PromptDock({
  prompt,
  asking,
  text,
  onText,
  onSending,
  onSent,
  cue,
}: {
  prompt: Prompt;
  asking: Asking;
  // What is typed in it.
  text: string;
  onText: (text: string) => void;
  // Told the prompt is about to go.
  onSending: () => void;
  // Told the prompt went, and the id of its run.
  onSent: (run: string) => void;
  // The bar takes the cursor each time this changes to more than 0.
  cue: number;
}) {
  const { agent, uploads, uploadBlocked, exporting } = prompt;
  const about = "app" in asking ? asking.app : null;
  const starter = "app" in asking ? null : (asking.starter?.label ?? null);

  // How tall the bar is, which grows with its text: what the page scrolls to,
  // such as a choice the keyboard goes to, stops short of it (`run.css`).
  const dock = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const bar = dock.current;
    const view = bar?.parentElement;
    if (!bar || !view) return;
    const watch = new ResizeObserver(() => {
      view.style.setProperty("--dock-height", `${bar.offsetHeight}px`);
    });
    watch.observe(bar);
    return () => {
      watch.disconnect();
      view.style.removeProperty("--dock-height");
    };
  }, []);

  return (
    <div ref={dock} className="dock">
      <PromptBar
        about={about}
        starter={starter}
        text={text}
        onText={onText}
        pick={agent.pick}
        blocked={waitFor(agent.blocked ?? exporting, uploads.busy)}
        hushed={agent.hushed}
        busy={agent.busy}
        onSend={async (text) => {
          onSending();
          const run = await agent.prompt(text, about ? { app: about.file } : { starter });
          if (run !== null) onSent(run);
          return run !== null;
        }}
        uploads={uploads}
        uploadBlocked={uploadBlocked}
        cue={cue}
      >
        {agent.failed && <p className="strip is-failed">{agent.failed}</p>}
      </PromptBar>
    </div>
  );
}
