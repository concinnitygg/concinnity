// A question asked on the page for a new application, and its answer, over the
// prompt that takes the next: what the person said on the right, and the reply
// under it. Those before it are folded in one line.

import { EarlierRuns } from "../run/EarlierRuns";
import { Reply } from "../run/Reply";
import { CloseButton } from "../shared/CloseButton";
import type { RunView } from "../state/agent";

export function Chat({
  run,
  reply,
  earlier,
  failed,
  onDismiss,
}: {
  run: RunView;
  reply: string;
  earlier: RunView[];
  // Why what was last asked of it failed, or null.
  failed: string | null;
  onDismiss: () => void;
}) {
  return (
    <section className="chat" aria-label="Conversation">
      <EarlierRuns runs={earlier} />
      <p className="chat-asked">{run.prompt}</p>
      <div className="chat-reply" role="status">
        <Reply text={reply} />
        <CloseButton className="strip-close" small onClick={onDismiss} />
      </div>
      {failed && <p className="strip is-failed">{failed}</p>}
    </section>
  );
}
