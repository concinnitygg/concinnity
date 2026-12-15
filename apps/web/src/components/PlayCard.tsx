// One card on the home page: an image of what it plays, how that is going, and
// the buttons that play it, benchmark it, restart it and stop it, or download a
// tool it lacks.

import { actionOf, type Card, type Mode, type Phase } from "../views/play";

// What the benchmark button says when pointed at.
const BENCH_HINT = "Runs the benchmark. The frame report prints where cn runs.";

export function PlayCard({
  card,
  image,
  phase,
  running,
  caption,
  disabled,
  onStart,
  onStop,
  onRestart,
  download,
}: {
  card: Card;
  // The image of what it plays, or null for plain art.
  image: string | null;
  phase: Phase;
  // How the card's session runs, or last ran.
  running: Mode;
  caption: string;
  // Whether the card can't act now: a call is in flight, or another session
  // holds the machine.
  disabled: boolean;
  onStart: (mode: Mode) => void;
  onStop: () => void;
  // Restarts its session, when it offers to.
  onRestart?: () => void;
  // The download that stands in for its buttons while a tool it needs is
  // missing.
  download?: { busy: boolean; onClick: () => void };
}) {
  const button = (mode: Mode) => {
    const action = actionOf(mode, phase, running);
    return (
      <button
        type="button"
        className={`playcard-action is-${mode}`}
        title={mode === "bench" ? BENCH_HINT : undefined}
        aria-busy={action.busy}
        disabled={disabled || !action.enabled}
        onClick={() => (action.stops ? onStop() : onStart(mode))}
      >
        {action.label}
      </button>
    );
  };
  return (
    <article className={`playcard is-${phase}`} aria-label={card.title}>
      <div className="playcard-art" aria-hidden="true">
        {image && <img className="playcard-image" src={image} alt="" />}
        <span className="playcard-ring" />
      </div>
      <div className="playcard-text">
        <h2>{card.title}</h2>
        <p className="playcard-caption" role="status">{caption}</p>
      </div>
      <div className="playcard-actions">
        {download ? (
          <button
            type="button"
            className="playcard-action is-play"
            aria-busy={download.busy}
            disabled={disabled || download.busy}
            onClick={download.onClick}
          >
            {download.busy ? "Downloading" : "Download"}
          </button>
        ) : (
          <>
            {button("play")}
            {button("bench")}
            {onRestart && (
              <button type="button" className="playcard-action" onClick={onRestart}>
                Restart
              </button>
            )}
          </>
        )}
      </div>
    </article>
  );
}
