// The Folders tab of the settings: every folder with its path and how many
// games it holds, a way to add one through the system's folder dialog, and a
// way to take one off the list, which deletes nothing in it.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import { useFeed } from "../state/context";
import { useFolders } from "../state/folderContext";
import type { Folder } from "../state/folders";
import type { App } from "../state/apps";
import { useAddFolder } from "../views/useAddFolder";
import { why } from "../utils";
import { PathBox } from "./PathBox";

export function FoldersTab() {
  const { folders, remove } = useFolders();
  const adding = useAddFolder();
  const games = useGameCounts(folders);
  // The folder whose removal waits to be confirmed.
  const [asking, setAsking] = useState<string | null>(null);
  const [failed, setFailed] = useState<string | null>(null);

  const take = async (folder: Folder) => {
    setFailed(null);
    try {
      await remove(folder);
      setAsking(null);
    } catch (e) {
      setFailed(why(e));
    }
  };

  return (
    <div className="folders">
      <div className="folders-head">
        <p className="muted">The folders your games are kept in.</p>
        <button type="button" className="button-accent" disabled={adding.busy} onClick={adding.start}>
          {adding.busy && adding.typing === null ? "Waiting for the folder picker..." : "Add folder"}
        </button>
      </div>
      {adding.refused && (
        <p className="notice notice-error" role="alert">
          {adding.refused}
        </p>
      )}
      <PathBox adding={adding} />
      {failed && <p className="notice notice-error">{failed}</p>}
      <ul className="card folders-list">
        {folders.map((folder) => (
          <li key={folder.id} className="folders-row">
            <div className="folders-text">
              <span className="folders-name">
                {folder.name || folder.path}
                {folder.started && <span className="folder-tag">Started here</span>}
              </span>
              <code className="folders-path" title={folder.path}>
                {folder.path}
              </code>
            </div>
            <span className="folders-games">{gamesLabel(games[folder.id])}</span>
            {asking === folder.id ? (
              <div className="folders-confirm">
                <span>Take it off the list? Nothing in it is deleted.</span>
                <button type="button" onClick={() => void take(folder)}>
                  Remove
                </button>
                <button type="button" onClick={() => setAsking(null)}>
                  Keep
                </button>
              </div>
            ) : (
              <button
                type="button"
                disabled={!folder.removable}
                title={
                  folder.started
                    ? "cn started in this folder, so it stays on the list"
                    : folder.removable
                      ? "Takes the folder off this list. Nothing in it is deleted."
                      : "A connected tool is using this folder, so it stays on the list"
                }
                onClick={() => setAsking(folder.id)}
              >
                Remove
              </button>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

function gamesLabel(count: number | undefined): string {
  if (count === undefined) return "";
  return count === 1 ? "1 game" : `${count} games`;
}

// How many games each folder holds, by id, read again as the list changes.
function useGameCounts(folders: Folder[]): Record<string, number> {
  const { link } = useFeed();
  const [counts, setCounts] = useState<Record<string, number>>({});
  const key = folders.map((folder) => folder.id).join(" ");
  useEffect(() => {
    if (link !== "live") return;
    let current = true;
    for (const folder of folders) {
      rpc<App[]>("apps/list", { folder: folder.path }).then(
        (apps) => current && setCounts((kept) => ({ ...kept, [folder.id]: apps.length })),
        () => {},
      );
    }
    return () => {
      current = false;
    };
    // The list is read again when its folders change, not each render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, link]);
  return counts;
}
