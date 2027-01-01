// The setup's last step, which is optional: the shader compiler, with its
// terms and a button that downloads it. Leaving it for later is fine, as the
// server downloads it when an app first needs it unless the settings say not
// to.

import { useEffect, useRef, useState } from "react";
import { useVendor } from "../settings/useVendor";
import { actionOf } from "../settings/vendor";
import { useFeed } from "../state/context";
import { SHADER_TOOL } from "../state/setup";
import { SetupFoot } from "./SetupFoot";

export function SetupTools({ onBack, onDone }: { onBack: (() => void) | null; onDone: () => void }) {
  const { state } = useFeed();
  const { components, failed, busy, download } = useVendor();
  const [accepted, setAccepted] = useState(false);
  const tool = components?.find((component) => component.name === SHADER_TOOL) ?? null;
  // Nothing to download once it is installed, or on a machine with no release
  // of it.
  const action = tool && actionOf(tool);
  const installed = tool?.installed.state === "installed";
  // Until the list answers, no button stands where Download may come.
  const reading = components === null && !failed;
  // Done takes the focus the download's button had, which goes with it.
  const done = useRef<HTMLButtonElement>(null);
  const downloaded = useRef(false);
  useEffect(() => {
    if (installed && downloaded.current) done.current?.focus();
  }, [installed]);

  return (
    <>
      <div className="setup-body">
        <h2 tabIndex={-1}>
          Get ready to share apps <span className="chip">Optional</span>
        </h2>
        <p className="muted">
          To export an app so other people can run it, Concinnity needs Microsoft's shader compiler, dxc. It is a
          free download.
        </p>
        {tool && (
          <div className="setup-tool">
            <div className="vendor-terms">
              {tool.licenses.map((license) => (
                <a key={license.url} href={license.url} target="_blank" rel="noreferrer">
                  {license.name}
                </a>
              ))}
            </div>
            {action && tool.accept && (
              <label className="vendor-accept">
                <input type="checkbox" checked={accepted} onChange={(e) => setAccepted(e.target.checked)} />I accept
                these terms
              </label>
            )}
            {installed && <span className="vendor-installed">Installed</span>}
          </div>
        )}
        {failed && <p className="notice notice-error">{failed}</p>}
        {!installed && (
          <p className="muted setup-note">
            {state.settings?.install_tools === false
              ? "You can skip this and get it later in Settings, under Tools."
              : "You can skip this. It downloads by itself the first time an app needs it."}
          </p>
        )}
      </div>
      <SetupFoot onBack={onBack}>
        {reading || (tool && action) ? (
          <>
            <button type="button" className="setup-quiet" onClick={onDone}>
              Skip
            </button>
            <button
              type="button"
              className="button-accent"
              aria-busy={busy !== null}
              disabled={!tool || busy !== null || (tool.accept && !accepted)}
              onClick={() => {
                downloaded.current = true;
                if (tool) void download(tool);
              }}
            >
              {busy ? "Downloading..." : (action ?? "Download")}
            </button>
          </>
        ) : (
          <button type="button" className="button-accent" ref={done} onClick={onDone}>
            Done
          </button>
        )}
      </SetupFoot>
    </>
  );
}
