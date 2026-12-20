// The prompt: a bar that asks an agent to build something in a project folder
// and takes files to add to it, with the latest run's status in a line over it.

import { previewBlocked, worthShowing } from "../state/agent";
import { waitFor } from "../state/upload";
import { useFeed } from "../state/context";
import { useAgent } from "../views/useAgent";
import { useUpload } from "../views/useUpload";
import { PromptBar } from "./PromptBar";
import { RunStatus } from "./RunStatus";

export function AgentPanel({
  folders,
  folder,
  onFolder,
  onUploaded,
}: {
  // The project folders, and the one the prompt is for.
  folders: string[];
  folder: string | null;
  onFolder: (folder: string) => void;
  // Called once a file was sent to the project.
  onUploaded: () => void;
}) {
  const { state } = useFeed();
  const agent = useAgent(folder);
  const uploadBlocked = agent.running
    ? "Files can be added once the prompt ends"
    : folder
      ? null
      : "No project folder is open";
  const uploads = useUpload(folder, uploadBlocked, onUploaded);
  const latest = agent.runs[0];
  const shown = latest && worthShowing(latest) ? latest : null;

  return (
    <PromptBar
      folders={folders}
      folder={folder}
      onFolder={onFolder}
      pick={agent.pick}
      blocked={waitFor(agent.blocked, uploads.busy)}
      hushed={agent.hushed}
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
          onDismiss={() => void agent.dismiss(shown)}
        />
      )}
    </PromptBar>
  );
}
