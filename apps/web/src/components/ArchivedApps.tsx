// The applications archived out of the project, folded under its cards: each
// can be restored to where it was, or its file moved to the trash.

import { useState } from "react";
import { rpc } from "../api/client";
import type { ArchivedApp } from "../state/apps";
import { why } from "../utils";
import { TrashDialog } from "./TrashDialog";

export function ArchivedApps({
  folder,
  archived,
  onChanged,
}: {
  folder: string;
  archived: ArchivedApp[];
  onChanged: () => void;
}) {
  const [failed, setFailed] = useState<string | null>(null);
  const [restoring, setRestoring] = useState<string | null>(null);
  const [trashing, setTrashing] = useState<ArchivedApp | null>(null);
  if (archived.length === 0) return null;

  const restore = async (app: ArchivedApp) => {
    setFailed(null);
    setRestoring(app.file);
    try {
      await rpc("apps/restore", { folder, file: app.file });
      onChanged();
    } catch (e) {
      setFailed(why(e));
    } finally {
      setRestoring(null);
    }
  };

  return (
    <details className="archived">
      <summary>Archived ({archived.length})</summary>
      {failed && <p className="notice notice-error">{failed}</p>}
      <ul>
        {archived.map((app) => (
          <li key={app.file}>
            <span className="archived-name" title={app.name}>
              {app.name}
            </span>
            <span className="archived-file" title={app.file}>
              {app.file}
            </span>
            <button
              type="button"
              aria-busy={restoring === app.file}
              disabled={restoring !== null}
              onClick={() => void restore(app)}
            >
              {restoring === app.file ? "Restoring" : "Restore"}
            </button>
            <button
              type="button"
              className="is-danger"
              aria-label={`Move ${app.name} to the Trash`}
              disabled={restoring !== null}
              onClick={() => setTrashing(app)}
            >
              Move to Trash
            </button>
          </li>
        ))}
      </ul>
      {trashing && (
        <TrashDialog
          folder={folder}
          app={trashing}
          archived
          onClose={() => setTrashing(null)}
          onTrashed={() => {
            setTrashing(null);
            onChanged();
          }}
        />
      )}
    </details>
  );
}
