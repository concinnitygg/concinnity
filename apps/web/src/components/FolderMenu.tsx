// The header's folder switcher: the open folder's name, opening a menu of every
// folder with its parent folder beside it, a way to add one through the system's
// folder dialog, and a way to the Folders settings.

import { useEffect, useRef, useState } from "react";
import { useRouter } from "../router";
import { useFolders } from "../state/folderContext";
import type { Folder } from "../state/folders";
import { useAddFolder } from "../views/useAddFolder";
import { PathBox } from "./PathBox";

export const MANAGE_FOLDERS = "/settings/folders";

export function FolderMenu() {
  const { folders, open, choose } = useFolders();
  const { navigate } = useRouter();
  const [shown, setShown] = useState(false);
  const adding = useAddFolder(() => setShown(false));
  const box = useRef<HTMLDivElement>(null);

  // A click outside or Escape closes it, unless the folder picker is open, so
  // why a folder was refused shows here once it closes.
  useEffect(() => {
    if (!shown || adding.busy) return;
    const away = (e: PointerEvent) => {
      if (!box.current?.contains(e.target as Node)) setShown(false);
    };
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") setShown(false);
    };
    document.addEventListener("pointerdown", away);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", away);
      document.removeEventListener("keydown", escape);
    };
  }, [shown, adding.busy]);

  const toggle = () => {
    if (shown) adding.stop();
    setShown(!shown);
  };
  const pickFolder = (folder: Folder) => {
    choose(folder.id);
    setShown(false);
  };

  return (
    <div className="folder-menu" ref={box}>
      <button
        type="button"
        className={`folder-menu-button${shown ? " is-open" : ""}`}
        aria-haspopup="menu"
        aria-expanded={shown}
        title={open?.path}
        onClick={toggle}
      >
        <FolderIcon />
        <span className="folder-menu-name">{open?.name ?? "No folder"}</span>
        <Caret />
      </button>
      {shown && (
        <div className="folder-menu-list" role="menu" aria-label="Folders">
          {folders.map((folder) => {
            const on = folder.id === open?.id;
            return (
              <button
                key={folder.id}
                type="button"
                role="menuitemradio"
                aria-checked={on}
                className={`folder-menu-item${on ? " is-open" : ""}`}
                title={folder.path}
                onClick={() => pickFolder(folder)}
              >
                <span className="folder-menu-check" aria-hidden="true">
                  {on ? "\u2713" : ""}
                </span>
                <span className="folder-menu-text">
                  <span className="folder-menu-row">
                    {folder.name || folder.path}
                    {folder.started && <span className="folder-tag">Started here</span>}
                  </span>
                  {folder.parent && <span className="folder-menu-parent">{folder.parent}</span>}
                </span>
              </button>
            );
          })}
          <div className="folder-menu-sep" role="separator" />
          <button
            type="button"
            role="menuitem"
            className="folder-menu-item folder-menu-action"
            disabled={adding.busy}
            onClick={adding.start}
          >
            <span className="folder-menu-check" aria-hidden="true" />
            {adding.busy && adding.typing === null ? "Waiting for the folder picker..." : "Add folder..."}
          </button>
          {adding.refused && (
            <p className="folder-menu-refused" role="alert">
              {adding.refused}
            </p>
          )}
          <PathBox adding={adding} />
          <button
            type="button"
            role="menuitem"
            className="folder-menu-item folder-menu-action"
            onClick={() => {
              setShown(false);
              navigate(MANAGE_FOLDERS);
            }}
          >
            <span className="folder-menu-check" aria-hidden="true" />
            Manage folders...
          </button>
        </div>
      )}
    </div>
  );
}

export function FolderIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
      <path
        d="M2 4.5V12a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1V6a1 1 0 0 0-1-1H8L6.5 3.5H3a1 1 0 0 0-1 1z"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.3"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function Caret() {
  return (
    <svg className="folder-menu-caret" viewBox="0 0 10 6" width="9" height="6" aria-hidden="true">
      <path d="M1 1l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
    </svg>
  );
}
