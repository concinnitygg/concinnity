// The button that starts the project and, while it runs, stops it.

import type { Phase } from "../views/play";

const LABEL: Record<Phase, string> = {
  waiting: "Play",
  ready: "Play",
  starting: "Starting",
  running: "Stop",
  stopping: "Stopping",
};

export function PlayButton({
  phase,
  disabled,
  onPress,
}: {
  phase: Phase;
  disabled: boolean;
  onPress: () => void;
}) {
  const stops = phase === "running" || phase === "stopping";
  const busy = phase === "starting" || phase === "stopping";
  return (
    <button
      type="button"
      className={`play is-${phase}`}
      aria-label={LABEL[phase]}
      aria-busy={busy}
      disabled={disabled || busy || phase === "waiting"}
      onClick={onPress}
    >
      <span className="play-ring" aria-hidden="true" />
      <svg viewBox="0 0 48 48" aria-hidden="true">
        {stops ? (
          <rect x="14" y="14" width="20" height="20" rx="3.5" />
        ) : (
          <path d="M18.5 12.2a2 2 0 0 1 3.03-1.71l17.6 11.8a2 2 0 0 1 0 3.42l-17.6 11.8a2 2 0 0 1-3.03-1.71z" />
        )}
      </svg>
    </button>
  );
}
