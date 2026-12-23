// Exports an application: says what it will make and where, follows the export
// as it runs, and shows the folder it made or why it made none. It can be
// closed while the export goes on, and shows it again when opened again.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import { missingNote, type App } from "../state/apps";
import { useFeed } from "../state/context";
import {
  exportBlocked,
  exportLine,
  exportOf,
  showLabel,
  targetName,
  type ExportOptions,
  type ExportView,
} from "../state/export";
import { progressWidth } from "../state/status";
import { why } from "../utils";
import { useAction } from "../views/useAction";
import { install } from "../views/vendor";
import { Modal } from "./Modal";
import { ProgressBar } from "./ProgressBar";

export function ExportDialog({ folder, app, onClose }: { folder: string; app: App; onClose: () => void }) {
  const { state, know } = useFeed();
  const [options, setOptions] = useState<ExportOptions | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  // The tool the last start lacked, or null.
  const [missing, setMissing] = useState<string | null>(null);
  const [busy, act] = useAction<"start" | "download" | "cancel" | "reveal">(setFailed);
  const view = exportOf(state.export, folder, app.file);
  const over = view !== null && view.state !== "running";

  useEffect(() => {
    let current = true;
    rpc<ExportOptions>("export/options", { folder, file: app.file }).then(
      (read) => current && setOptions(read),
      (e: unknown) => current && setFailed(why(e)),
    );
    return () => {
      current = false;
    };
  }, [folder, app.file]);

  const start = () =>
    act("start", () =>
      know(async () => {
        const reply = await rpc<ExportView | { missing: string }>("export/start", { folder, file: app.file });
        const lacks = "missing" in reply ? reply.missing : null;
        setMissing(lacks);
        return "missing" in reply ? {} : { export: reply };
      }),
    );
  const download = async () => {
    if (missing && (await act("download", () => install(missing)))) await start();
  };
  const cancel = () => act("cancel", () => rpc("export/cancel"));
  const reveal = () => act("reveal", () => rpc("export/reveal"));
  // An export that is over has been seen once its dialog closes.
  const close = () => {
    if (over) void rpc("export/dismiss").catch(() => {});
    onClose();
  };

  return (
    <Modal title={`Export ${app.name}`} className="is-confirm" onClose={close}>
      <div className="confirm">
        <h2>{view?.state === "done" ? `${app.name} is exported` : `Export ${app.name}`}</h2>
        {!view && (
          <>
            {options && (
              <>
                <dl className="export-options">
                  <dt>Target</dt>
                  <dd>{targetName(options.target)}</dd>
                </dl>
                <p>
                  It gets a new folder in <code>{options.folder}</code>.
                </p>
              </>
            )}
          </>
        )}
        {view?.state === "running" && <Progress view={view} />}
        {view?.state === "done" && (
          <p>
            It is in <code>{view.path}</code>.
          </p>
        )}
        {view?.state === "failed" && (
          <>
            <p>It was not exported. Your earlier exports are as they were.</p>
            <pre className="export-error notice notice-error">{view.error}</pre>
          </>
        )}
        {missing && !view?.path && <p className="notice">{missingNote(missing, busy === "download")}</p>}
        {failed && <p className="notice notice-error">{failed}</p>}
        <div className="confirm-actions">
          {view?.state === "running" ? (
            <button type="button" disabled={busy !== null} onClick={() => void cancel()}>
              Cancel export
            </button>
          ) : (
            <button type="button" onClick={close}>
              {over ? "Close" : "Cancel"}
            </button>
          )}
          {view?.state === "done" && (
            <button type="button" className="button-accent" disabled={busy !== null} onClick={() => void reveal()}>
              {showLabel(options?.target)}
            </button>
          )}
          {view?.state !== "running" && view?.state !== "done" && (
            <StartButton
              label={missing ? "Download" : over ? "Try again" : "Export"}
              blocked={exportBlocked(state.export, state.runs, folder)}
              busy={busy !== null}
              onClick={() => void (missing ? download() : start())}
            />
          )}
        </div>
      </div>
    </Modal>
  );
}

// Starts the export, or says why it cannot start now.
function StartButton({
  label,
  blocked,
  busy,
  onClick,
}: {
  label: string;
  blocked: string | null;
  busy: boolean;
  onClick: () => void;
}) {
  return (
    <>
      {blocked && <span className="export-blocked">{blocked}</span>}
      <button
        type="button"
        className="button-accent"
        aria-busy={busy}
        disabled={busy || blocked !== null}
        onClick={onClick}
      >
        {label}
      </button>
    </>
  );
}

// What the export is doing, and how far along that is.
function Progress({ view }: { view: ExportView }) {
  const { state } = useFeed();
  const line = exportLine(view, state.statuses);
  return (
    <>
      <p role="status">{line?.line ?? "Starting"}</p>
      <ProgressBar width={line && progressWidth(line)} className="export-progress" />
      <p>You can close this. The export goes on.</p>
    </>
  );
}
