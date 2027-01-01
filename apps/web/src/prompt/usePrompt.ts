// The open folder's prompt, for whichever page shows its bar: the agent that
// runs it and the files on their way into the folder. Held above the pages,
// so going from one to another loses neither.

import { useFeed } from "../state/context";
import { exportWait } from "../state/export";
import type { AgentRead } from "./useAgentStatus";
import { useAgent, type Agent } from "./useAgent";
import { useUpload, type Uploads } from "./useUpload";

export interface Prompt {
  agent: Agent;
  uploads: Uploads;
  // Why no file can be added now, or null.
  uploadBlocked: string | null;
  // Why the project waits for an export of an app in it, or null.
  exporting: string | null;
}

// `folder` is the path of the open project folder. `onUploaded` is told of
// each file sent to it.
export function usePrompt(folder: string | null, read: AgentRead, onUploaded: () => void): Prompt {
  const { state } = useFeed();
  const agent = useAgent(folder, read);
  const uploadBlocked = agent.running
    ? "Files can be added once the prompt ends"
    : state.export?.state === "running"
      ? "Files can be added once the export ends"
      : folder
        ? null
        : "No project folder is open";
  const uploads = useUpload(folder, uploadBlocked, onUploaded);
  return { agent, uploads, uploadBlocked, exporting: exportWait(state.export, folder) };
}
