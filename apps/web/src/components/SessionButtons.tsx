// The buttons that drive an application's session, on its card and on its
// page: Play, or Download for a tool its last start lacked, Restart and Stop.

import { phaseOf, type App } from "../state/apps";
import type { AppState, SessionControl } from "../views/useSession";

export function StartButton({
  control,
  folder,
  app,
  apps,
  state,
}: {
  control: SessionControl;
  // The path of the application's project folder, and the applications in it.
  folder: string;
  app: App;
  apps: App[];
  state: AppState;
}) {
  if (state.lacks) {
    return (
      <button
        type="button"
        className="session-start"
        aria-busy={control.downloading}
        disabled={state.blocked !== null}
        onClick={() => void control.download()}
      >
        {control.downloading ? "Downloading" : "Download"}
      </button>
    );
  }
  return (
    <button
      type="button"
      className="session-start"
      title={state.blocked ?? undefined}
      disabled={state.blocked !== null}
      onClick={() => void control.start(folder, app, apps, "play")}
    >
      Play
    </button>
  );
}

// Stops the open session and starts it again as it was.
export function RestartButton({ control }: { control: SessionControl }) {
  const running = phaseOf(control.session, control.busy) === "running";
  return (
    <button type="button" className="session-restart" disabled={!running} onClick={() => void control.restart()}>
      Restart
    </button>
  );
}

// Stops the open session.
export function StopButton({ control }: { control: SessionControl }) {
  return (
    <button
      type="button"
      className="session-stop"
      disabled={control.busy !== null || control.session?.state === "stopping"}
      onClick={() => void control.stop()}
    >
      Stop
    </button>
  );
}
