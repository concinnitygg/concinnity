// The menu on an application's card and on its page, of what else can be done
// with the application: change it with a prompt, where the page offers that
// here, export it, measure its performance, archive it, out of the way until it is
// restored, or move its file to the trash, which a dialog asks about first.

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { rpc } from "../api/client";
import { changeBlocked, type App, type Phase } from "../state/apps";
import { useFeed } from "../state/context";
import { exportWait } from "../state/export";
import { placeMenu, why, type MenuPlace } from "../utils";
import { useAction } from "../views/useAction";
import { ExportDialog } from "./ExportDialog";
import { Modal } from "./Modal";

// The menu's width, set on it here so it is placed before it is drawn.
const WIDTH = 200;

// What measuring says when pointed at.
const MEASURE_HINT = "Runs its benchmark. The frame report prints where cn runs.";

// `phase` says where the application's session is, which decides whether it
// can be changed now. `startBlocked` says why it cannot start, or is null when
// it can, and `onMeasure` starts its benchmark. `onPrompt`, where given, opens
// the prompt that changes it. `onChanged` is told once the
// application has been archived or trashed.
export function AppMenu({
  folder,
  app,
  phase,
  startBlocked,
  onPrompt,
  onMeasure,
  onChanged,
}: {
  folder: string;
  app: App;
  phase: Phase;
  startBlocked: string | null;
  onPrompt?: () => void;
  onMeasure: () => void;
  onChanged: () => void;
}) {
  const { state } = useFeed();
  const blocked = changeBlocked(phase) ?? exportWait(state.export, folder);
  const [at, setAt] = useState<MenuPlace | null>(null);
  const [asking, setAsking] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const button = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const open = at !== null;

  // A click outside, Escape, a scroll or a resize closes the menu.
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => {
      const target = e.target as Node;
      if (!button.current?.contains(target) && !menu.current?.contains(target)) setAt(null);
    };
    const escape = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setAt(null);
      button.current?.focus();
    };
    const close = () => setAt(null);
    document.addEventListener("pointerdown", away);
    document.addEventListener("keydown", escape);
    window.addEventListener("resize", close);
    window.addEventListener("scroll", close, true);
    return () => {
      document.removeEventListener("pointerdown", away);
      document.removeEventListener("keydown", escape);
      window.removeEventListener("resize", close);
      window.removeEventListener("scroll", close, true);
    };
  }, [open]);

  // The first item takes the focus as the menu opens, so the keyboard can use
  // it, or the menu itself when no item can be used now.
  useEffect(() => {
    if (open) (menu.current?.querySelector<HTMLButtonElement>("button:not(:disabled)") ?? menu.current)?.focus();
  }, [open]);

  const archive = async () => {
    setAt(null);
    setFailed(null);
    try {
      await rpc("apps/archive", { folder, file: app.file });
      onChanged();
    } catch (e) {
      setFailed(why(e));
    }
  };

  const toggle = () => {
    const box = button.current?.getBoundingClientRect();
    setAt(!open && box ? placeMenu(box, WIDTH, window.innerWidth, window.innerHeight) : null);
  };

  return (
    <>
      <button
        ref={button}
        type="button"
        className={`appcard-more${open ? " is-open" : ""}`}
        aria-label={`More for ${app.name}`}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={toggle}
      >
        <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
          <circle cx="3" cy="8" r="1.5" fill="currentColor" />
          <circle cx="8" cy="8" r="1.5" fill="currentColor" />
          <circle cx="13" cy="8" r="1.5" fill="currentColor" />
        </svg>
      </button>
      {at &&
        createPortal(
          <div
            ref={menu}
            className="card-menu"
            role="menu"
            tabIndex={-1}
            aria-label={app.name}
            style={{ left: at.left, width: WIDTH, ...at.side }}
          >
            {onPrompt && (
              <button
                type="button"
                role="menuitem"
                className="card-menu-item"
                onClick={() => {
                  setAt(null);
                  onPrompt();
                }}
              >
                Change...
              </button>
            )}
            <button
              type="button"
              role="menuitem"
              className="card-menu-item"
              onClick={() => {
                setAt(null);
                setExporting(true);
              }}
            >
              Export
            </button>
            <button
              type="button"
              role="menuitem"
              className="card-menu-item"
              title={startBlocked ?? MEASURE_HINT}
              disabled={startBlocked !== null}
              onClick={() => {
                setAt(null);
                button.current?.focus();
                onMeasure();
              }}
            >
              Measure performance
            </button>
            <button
              type="button"
              role="menuitem"
              className="card-menu-item"
              title={blocked ?? "Hides it until you restore it from Archived"}
              disabled={blocked !== null}
              onClick={() => void archive()}
            >
              Archive
            </button>
            <button
              type="button"
              role="menuitem"
              className="card-menu-item is-danger"
              title={blocked ?? undefined}
              disabled={blocked !== null}
              onClick={() => {
                setAt(null);
                setAsking(true);
              }}
            >
              Move to Trash
            </button>
          </div>,
          document.body,
        )}
      {failed && (
        <p className="appcard-failed notice notice-error" role="alert">
          {failed}
        </p>
      )}
      {exporting && <ExportDialog folder={folder} app={app} onClose={() => setExporting(false)} />}
      {asking && (
        <TrashDialog
          folder={folder}
          app={app}
          archived={false}
          onClose={() => setAsking(false)}
          onTrashed={() => {
            setAsking(false);
            onChanged();
          }}
        />
      )}
    </>
  );
}

// Asks before the file of the application, in the project or, when
// `archived`, in its archive, goes to the trash, and says why it did not.
export function TrashDialog({
  folder,
  app,
  archived,
  onClose,
  onTrashed,
}: {
  folder: string;
  app: { name: string; file: string };
  archived: boolean;
  onClose: () => void;
  onTrashed: () => void;
}) {
  const [failed, setFailed] = useState<string | null>(null);
  const [busy, act] = useAction<"trash">(setFailed);
  const trash = async () => {
    if (await act("trash", () => rpc("apps/delete", { folder, file: app.file, archived }))) onTrashed();
  };

  return (
    <Modal title={`Move ${app.name} to the Trash`} className="is-confirm" onClose={onClose}>
      <div className="confirm">
        <h2>Move {app.name} to the Trash?</h2>
        <p>
          {archived ? "Its archived file" : "Its file"}, <code>{app.file}</code>, goes to the Trash, where you can
          restore it. Anything it uses that other apps may share, such as its areas and art, stays in the project.
        </p>
        {failed && <p className="notice notice-error">{failed}</p>}
        <div className="confirm-actions">
          <button type="button" onClick={onClose}>
            Cancel
          </button>
          <button
            type="button"
            className="is-danger"
            aria-busy={busy !== null}
            disabled={busy !== null}
            onClick={() => void trash()}
          >
            {busy ? "Moving" : "Move to Trash"}
          </button>
        </div>
      </div>
    </Modal>
  );
}
