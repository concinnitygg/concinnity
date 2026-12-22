// The prompt: a bar that asks an agent to build something in the open project
// folder and takes files to add to it. At home the latest run's status is in a
// line over it. On an application's page the bar names the application, the
// prompt is sent about it, and the run is shown on the page.

import { shownRun } from "../state/agent";
import type { App } from "../state/apps";
import { waitFor } from "../state/upload";
import type { Prompt } from "../views/usePrompt";
import { LatestRun } from "./LatestRun";
import { PromptBar } from "./PromptBar";

export function AgentPanel({
  prompt,
  folder,
  about,
}: {
  prompt: Prompt;
  // The id of the open folder, or null with none open.
  folder: string | null;
  // The application whose page the bar is on, or null at home.
  about: App | null;
}) {
  const { agent, uploads, uploadBlocked } = prompt;
  const run = about ? null : shownRun(agent.runs);

  return (
    <PromptBar
      about={about}
      subject={about && folder ? `${folder}/${about.file}` : null}
      pick={agent.pick}
      blocked={waitFor(agent.blocked, uploads.busy)}
      hushed={agent.hushed}
      busy={agent.busy}
      onSend={(text) => agent.prompt(text, about?.file)}
      uploads={uploads}
      uploadBlocked={uploadBlocked}
    >
      {agent.failed && <p className="strip is-failed">{agent.failed}</p>}
      {run && <LatestRun prompt={prompt} run={run} />}
    </PromptBar>
  );
}
