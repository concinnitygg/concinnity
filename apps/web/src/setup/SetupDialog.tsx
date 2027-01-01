// The first-run setup, over the page: two short steps, one at a time, both
// about the person's own machine and none about a project. Each
// can be skipped, and the dialog's own button leaves the setup with what is
// left undone. Nothing else closes it: not Escape, and not a click outside.
// It opens by itself while a step is still to do, and when asked for, from
// the settings or from the card that says a step is still to do. One that
// opened by itself has a box under its buttons that, ticked, keeps it from
// opening by itself or being said unfinished ever again.
// A step's heading takes the focus as the step comes, as the button pressed
// goes with the step it was on.

import { useEffect, useRef, useState } from "react";
import type { AgentRead } from "../prompt/useAgentStatus";
import { Modal } from "../shared/Modal";
import { STEPS, type Step } from "../state/setup";
import { SetupAgent } from "./SetupAgent";
import { SetupTools } from "./SetupTools";

export function SetupDialog({
  agents,
  from,
  first,
  onClose,
}: {
  agents: AgentRead;
  // The step it opens on.
  from: Step;
  // Whether it opened by itself, which leaving it then skips.
  first: boolean;
  // Told when it is left or finished, and whether never to show it unasked
  // again.
  onClose: (hide: boolean) => void;
}) {
  const [at, setAt] = useState(STEPS.indexOf(from));
  const [hide, setHide] = useState(false);
  const steps = useRef<HTMLDivElement>(null);
  // Each step's heading takes the focus as it comes, the first too, so no
  // button is pressed by a key meant for something else.
  useEffect(() => {
    steps.current?.querySelector("h2")?.focus();
  }, [at]);
  const step = STEPS[at];
  const back = at > 0 ? () => setAt(at - 1) : null;
  const close = () => onClose(first && hide);
  const next = () => (at + 1 < STEPS.length ? setAt(at + 1) : close());
  return (
    <Modal title="Setup" className="is-setup" sticky onClose={close}>
      <div className="setup" ref={steps}>
        {step === "agent" && <SetupAgent agents={agents} onNext={next} />}
        {step === "tools" && <SetupTools onBack={back} onDone={close} />}
        {first && (
          <label className="setup-hide">
            <input type="checkbox" checked={hide} onChange={(e) => setHide(e.target.checked)} />
            Don&apos;t show this again
          </label>
        )}
      </div>
    </Modal>
  );
}
