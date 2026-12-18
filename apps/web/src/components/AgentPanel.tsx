// The prompt: a bar pinned to the foot of the page that asks an agent to build
// something in a project folder and takes files to add to it, with the latest
// run's status in a line over it.

import { useState } from "react";
import { previewBlocked, worthShowing } from "../state/agent";
import { waitFor } from "../state/upload";
import { useFeed } from "../state/context";
import { useAgent } from "../views/useAgent";
import { useUpload } from "../views/useUpload";
import { PromptBar } from "./PromptBar";
import { RunStatus } from "./RunStatus";

export function AgentPanel() {
  const { state, server } = useFeed();
  const folders = state.projects ?? (server ? [server.folder] : []);
  const [chosen, setChosen] = useState<string | null>(null);
  const folder = chosen && folders.includes(chosen) ? chosen : (server?.folder ?? folders[0] ?? null);
  const agent = useAgent(folder);
  const uploadBlocked = agent.running
    ? "Files can be added once the prompt ends"
    : folder
      ? null
      : "No project folder is open";
  const uploads = useUpload(folder, uploadBlocked);
  // The run whose line the user closed; a newer run shows again.
  const [dismissed, setDismissed] = useState<string | null>(null);
  const latest = agent.runs[0];
  const shown = latest && latest.id !== dismissed && worthShowing(latest) ? latest : null;

  return (
    <div className="dock">
      <PromptBar
        folders={folders}
        folder={folder}
        onFolder={setChosen}
        pick={agent.pick}
        blocked={waitFor(agent.blocked, uploads.busy)}
        busy={agent.busy}
        onSend={agent.prompt}
        uploads={uploads}
        uploadBlocked={uploadBlocked}
      >
        {agent.failed && <p className="strip is-failed">{agent.failed}</p>}
        {shown && (
          <RunStatus
            run={shown}
            busy={agent.busy}
            undoBlocked={waitFor(null, uploads.busy)}
            previews={{
              open: (task) => void agent.preview(shown, task),
              blocked: agent.previewing ? "Opening the preview" : previewBlocked(state.session),
            }}
            onAnswer={(asker, answer) => void agent.answer(shown, asker, answer)}
            onStop={() => void agent.stop(shown)}
            onUndo={() => void agent.undo(shown)}
            onDismiss={() => setDismissed(shown.id)}
          />
        )}
      </PromptBar>
    </div>
  );
}
