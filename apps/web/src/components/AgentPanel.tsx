// The prompt: a bar that asks an agent to build something in the open project
// folder and takes files to add to it. At home the latest run's status is in a
// line over it. On an application's page the bar names the application, what
// it sends says which one it is about, and the run is shown on the page.

import { promptAbout, shownRun } from "../state/agent";
import type { App } from "../state/apps";
import { waitFor } from "../state/upload";
import type { Prompt } from "../views/usePrompt";
import { LatestRun } from "./LatestRun";
import { PromptBar } from "./PromptBar";

export function AgentPanel({
  prompt,
  about,
}: {
  prompt: Prompt;
  // The application whose page the bar is on, or null at home.
  about: App | null;
}) {
  const { agent, uploads, uploadBlocked } = prompt;
  const run = about ? null : shownRun(agent.runs);

  return (
    <PromptBar
      about={about}
      pick={agent.pick}
      blocked={waitFor(agent.blocked, uploads.busy)}
      hushed={agent.hushed}
      busy={agent.busy}
      onSend={(text) => agent.prompt(about ? promptAbout(about, text) : text)}
      uploads={uploads}
      uploadBlocked={uploadBlocked}
    >
      {agent.failed && <p className="strip is-failed">{agent.failed}</p>}
      {run && <LatestRun prompt={prompt} run={run} />}
    </PromptBar>
  );
}
