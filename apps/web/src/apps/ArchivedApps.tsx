// The applications archived out of the project, folded under its cards: each
// can be restored to where it was, or its file moved to the trash.

import { useState } from "react";
import { rpc } from "../api/client";
import { useAction } from "../shared/useAction";
import type { ArchivedApp } from "../state/apps";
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
  // The file of the one being restored, or null.
  const [restoring, act] = useAction<string>(setFailed);
  const [trashing, setTrashing] = useState<ArchivedApp | null>(null);
  if (archived.length === 0) return null;

  const restore = (app: ArchivedApp) =>
    act(app.file, async () => {
      await rpc("apps/restore", { folder, file: app.file });
      onChanged();
    });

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
