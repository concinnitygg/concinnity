// The machine at the right of the header: a button with the link to its server
// and its GPU's name, which opens the rest of what is known of it over the page.
// Only the button closes it again.

import { useState } from "react";
import type { HostRead } from "../host/useHost";
import { TabIcon } from "../shared/TabIcon";
import { useFeed } from "../state/context";
import { HostPanel } from "./HostPanel";

export function HostMenu({ machine }: { machine: HostRead }) {
  const { link } = useFeed();
  const [shown, setShown] = useState(false);
  return (
    <div className="host-menu">
      <button
        type="button"
        className="host-button tinted-glass"
        aria-label="This computer"
        aria-expanded={shown}
        onClick={() => setShown(!shown)}
      >
        <span className={`dot dot-${link}`} aria-hidden="true" />
        <span className="host-button-name">{machine.host?.gpu?.name || "This computer"}</span>
        <TabIcon tab="computer" />
      </button>
      {shown && (
        <div className="host-menu-panel tinted-glass" role="group" aria-label="This computer">
          <HostPanel machine={machine} />
        </div>
      )}
    </div>
  );
}
