// The buttons under a step of the setup: Back where there is a step before,
// then what the step offers, the one that goes on last.

import type { ReactNode } from "react";

export function SetupFoot({ onBack, children }: { onBack?: (() => void) | null; children: ReactNode }) {
  return (
    <footer className="setup-foot">
      {onBack && (
        <button type="button" className="setup-quiet" onClick={onBack}>
          Back
        </button>
      )}
      <span className="setup-foot-space" />
      {children}
    </footer>
  );
}
