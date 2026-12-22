// A small card on the home page while the setup's first step, the only one
// that has to be done, is still to do: what is left, a button that opens the
// setup on it, and one that puts the card away for good, as the setup's own
// box does.

export function FinishSetup({
  onFinish,
  onHide,
}: {
  onFinish: () => void;
  // Never say the setup is unfinished, or open it unasked, again.
  onHide: () => void;
}) {
  return (
    <section className="card finish-setup" aria-label="Finish setup">
      <div className="finish-setup-text">
        <strong>Finish setup</strong>
        <span className="muted">Still to do: choose your AI helper.</span>
      </div>
      <button type="button" className="setup-quiet" onClick={onHide}>
        Don&apos;t show again
      </button>
      <button type="button" className="button-accent" onClick={onFinish}>
        Continue
      </button>
    </section>
  );
}
