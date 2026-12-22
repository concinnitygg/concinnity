// A card for each application in the project: its picture, its name, how its
// session goes, the buttons that play and benchmark it, or download a tool it
// lacks, and a menu of what else can be done to it. What runs is stopped beside
// the system panel.

import { AppMenu } from "./AppMenu";
import { appOf, caption, missingNote, phaseOf, startBlocked, type App, type Mode, type Phase } from "../state/apps";
import { pictureKey, useCaptures, type Captures } from "../views/useCaptures";
import type { SessionControl } from "../views/useSession";

// What the benchmark button says when pointed at.
const BENCH_HINT = "Runs the benchmark. The frame report prints where cn runs.";

// Why an application whose card is in `phase` cannot be changed now, or null
// when it can.
function changeBlocked(phase: Phase): string | null {
  return phase === "ready" || phase === "waiting" || phase === "crashed" ? null : "Stop it first";
}

export function AppCards({
  folder,
  apps,
  pictures,
  onCaptured,
  only,
  control,
  onChanged,
}: {
  folder: string;
  apps: App[];
  // The picture of each that has one, as `pictureKey` spells them.
  pictures: Captures;
  // Takes a picture the page took of one as it played.
  onCaptured: (key: string, png: string) => void;
  // The file of the one application to show a card for, or null for all.
  only: string | null;
  control: SessionControl;
  onChanged: () => void;
}) {
  const { session, busy, starting, missing, downloading } = control;
  const on = starting ? (starting.folder === folder ? starting.file : null) : appOf(session, folder, apps);
  const playing = apps.find((app) => app.file === on) ?? null;
  useCaptures(folder, playing, phaseOf(session, busy), session, onCaptured);
  if (apps.length === 0) return null;
  const blocked = downloading ? "A tool is installing" : startBlocked(session, busy);

  return (
    <section className="appcards" aria-label="Applications">
      {apps.map((app) => {
        if (only !== null && app.file !== only) return null;
        const mine = app.file === on;
        const phase = mine ? phaseOf(session, busy) : "ready";
        const lacks = missing?.folder === folder && missing.file === app.file ? missing.component : null;
        const says = lacks ? missingNote(lacks, downloading) : mine ? caption(phase, session) : null;
        const button = (mode: Mode, label: string, hint?: string) => (
          <button
            type="button"
            className={`appcard-action is-${mode}`}
            title={blocked ?? hint}
            disabled={blocked !== null}
            onClick={() => void control.start(folder, app, apps, mode)}
          >
            {label}
          </button>
        );
        return (
          <article key={app.file} className={`appcard is-${phase}`} aria-label={app.name}>
            <div className="appcard-art" aria-hidden="true">
              <Picture shot={pictures[pictureKey(folder, app.file)]} />
            </div>
            <AppMenu folder={folder} app={app} blocked={changeBlocked(phase)} onChanged={onChanged} />
            <div className="appcard-text">
              <h2 title={app.name}>{app.name}</h2>
              <p className="appcard-caption" role="status" title={app.file}>
                {says ?? app.file}
              </p>
            </div>
            <div className="appcard-actions">
              {lacks ? (
                <button
                  type="button"
                  className="appcard-action is-play"
                  aria-busy={downloading}
                  disabled={blocked !== null}
                  onClick={() => void control.download()}
                >
                  {downloading ? "Downloading" : "Download"}
                </button>
              ) : (
                <>
                  {button("play", "Play")}
                  {button("bench", "Bench", BENCH_HINT)}
                </>
              )}
            </div>
          </article>
        );
      })}
    </section>
  );
}

// The card's picture. Without one, the card keeps plain art.
function Picture({ shot }: { shot: string | undefined }) {
  return shot ? <img src={`data:image/png;base64,${shot}`} alt="" /> : null;
}
