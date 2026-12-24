// Asks before an application goes to the trash: its file alone, or with the
// files agents made for it, which the dialog counts first.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import { deletableLine, deletableNotes, type Blocked, type Deletable } from "../state/deletable";
import { why } from "../utils";
import { useAction } from "../views/useAction";
import { Modal } from "./Modal";

// The application is in the project or, when `archived`, in its archive.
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
  const [found, setFound] = useState<Deletable | Blocked | null>(null);
  const [wanted, setWanted] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const [busy, act] = useAction<"trash">(setFailed);

  useEffect(() => {
    let current = true;
    rpc<Deletable | Blocked>("apps/deletable", { folder, file: app.file, archived }).then(
      (read) => current && setFound(read),
      (e: unknown) => current && setFound({ blocked: why(e) }),
    );
    return () => {
      current = false;
    };
  }, [folder, app.file, archived]);

  // What goes with it, once that is known and something does.
  const going = found && found.blocked === null && found.files > 0 ? found : null;
  const together = wanted ? going : null;

  const trash = async () => {
    let changed: Deletable | undefined;
    const done = await act("trash", async () => {
      const seen = together ? { seen: together.seen } : {};
      const reply = await rpc<{ changed?: Deletable }>("apps/delete", { folder, file: app.file, archived, ...seen });
      changed = reply.changed;
    });
    if (changed) {
      setFound(changed);
      setFailed("The files changed since they were counted, so nothing was moved. Check the new count and try again.");
    } else if (done) {
      onTrashed();
    }
  };

  return (
    <Modal title={`Move ${app.name} to the Trash`} className="is-confirm" onClose={onClose}>
      <div className="confirm">
        <h2>Move {app.name} to the Trash?</h2>
        {together ? (
          <p>The app and the files counted below go to the Trash together, in one folder.</p>
        ) : (
          <p>
            Only its {archived ? "archived file" : "file"}, <code>{app.file}</code>, goes to the Trash. Its assets stay
            in the project, so you can use them again.
          </p>
        )}
        <label className={`trash-assets${going ? "" : " is-off"}`}>
          <input
            type="checkbox"
            checked={together !== null}
            disabled={!going || busy !== null}
            onChange={(e) => setWanted(e.target.checked)}
          />
          <span>
            Also delete its assets
            <span className="trash-line">{deletableLine(found)}</span>
          </span>
        </label>
        {together && (
          <div className="trash-files">
            <ul>
              {together.folders.map(({ folder, files }) => (
                <li key={folder}>
                  <code>{folder}</code>
                  <span>{files}</span>
                </li>
              ))}
            </ul>
            {deletableNotes(together).map((note) => (
              <p key={note}>{note}</p>
            ))}
          </div>
        )}
        {failed && (
          <p className="notice notice-error" role="alert">
            {failed}
          </p>
        )}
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
