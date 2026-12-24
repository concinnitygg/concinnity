// The first-run setup, over the page: two short steps, one at a time, both
// about the person's own machine and none about a project. Each
// can be skipped, and one button in its head leaves the setup with what is
// left undone. Nothing else closes it: not Escape, and not a click outside.
// It opens by itself while a step is still to do, and when asked for, from
// the settings or from the card that says a step is still to do. One that
// opened by itself has a box beside its Skip that, ticked, keeps it from
// opening by itself or being said unfinished ever again.
// A step's heading takes the focus as the step comes, as the button pressed
// goes with the step it was on.

import logo from "../../../../assets/logo-small.svg";
import { useEffect, useRef, useState } from "react";
import { STEPS, type Step } from "../state/setup";
import type { AgentRead } from "../views/useAgentStatus";
import { Modal } from "./Modal";
import { SetupAgent } from "./SetupAgent";
import { SetupTools } from "./SetupTools";

export function SetupDialog({
  agents,
  from,
  first,
  onLeave,
  onClose,
}: {
  agents: AgentRead;
  // The step it opens on.
  from: Step;
  // Whether it opened by itself, which leaving it then skips.
  first: boolean;
  // Told when the person leaves it with steps undone, and whether never to
  // show it unasked again; and when it is finished.
  onLeave: (hide: boolean) => void;
  onClose: () => void;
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
  const next = () => (at + 1 < STEPS.length ? setAt(at + 1) : onClose());
  return (
    <Modal title="Set up Concinnity" className="is-setup" bare sticky onClose={() => onLeave(false)}>
      <div className="setup" ref={steps}>
        <header className="setup-head">
          <img src={logo} alt="" width={20} height={20} />
          <h1>Welcome to Concinnity</h1>
          {first && (
            <label className="setup-hide">
              <input type="checkbox" checked={hide} onChange={(e) => setHide(e.target.checked)} />
              Don&apos;t show this again
            </label>
          )}
          <button type="button" className="setup-quiet setup-leave" onClick={() => onLeave(first && hide)}>
            {first ? "Skip setup" : "Close"}
          </button>
        </header>
        {step === "agent" && <SetupAgent agents={agents} onNext={next} />}
        {step === "tools" && <SetupTools onBack={back} onDone={onClose} />}
      </div>
    </Modal>
  );
}
