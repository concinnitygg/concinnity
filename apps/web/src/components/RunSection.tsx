// A prompt's run under a heading that says what it is: at work, or what it
// left, the application it is about named when the page is not that one's,
// then the run itself, with what the person does to it.

import type { ReactNode, Ref } from "react";
import { isLive, type RunView } from "../state/agent";
import type { Prompt } from "../views/usePrompt";
import { LatestRun } from "./LatestRun";

export function RunSection({
  ref,
  prompt,
  run,
  about,
}: {
  // The section itself, for a page that brings it into sight.
  ref?: Ref<HTMLElement>;
  prompt: Prompt;
  run: RunView;
  // The application it is about, as the heading names it, or null to name none.
  about: ReactNode;
}) {
  return (
    <section ref={ref} className="runsection" aria-labelledby="runsection-title">
      <h2 id="runsection-title">
        {heading(run)} {about && <>{about}: </>}
        <q>{run.prompt}</q>
      </h2>
      <LatestRun prompt={prompt} run={run} />
    </section>
  );
}

function heading(run: RunView): string {
  if (isLive(run.state)) return "Working on";
  return run.files.length > 0 ? "Last change:" : "Last prompt:";
}
