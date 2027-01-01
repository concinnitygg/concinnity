// One project in the settings' Storage tab: what is kept for it, a row for each
// part with a button to clear it.

import { useEffect, useRef, useState } from "react";
import {
  clearKey,
  clearLabel,
  clearNote,
  goesWhole,
  keptIn,
  projectKey,
  projectName,
  stateNote,
  undoLine,
  wholeOf,
  type Clear,
  type ProjectUse,
} from "../state/storage";
import { fmtBytes } from "../utils";
import type { Storage } from "./useStorage";

export function StorageProject({ project, folder, storage }: { project: ProjectUse; folder: string; storage: Storage }) {
  const { outputs, kept } = project;
  const refused = storage.refused?.project === projectKey(project) ? storage.refused.why : null;
  const known = project.state !== "unknown";
  return (
    <div className="field storage-project">
      <div className="storage-head">
        <div className="field-text">
          <div className="field-label">
            {projectName(project)}
            {stateNote(project) && <span className="chip chip-off">{stateNote(project)}</span>}
          </div>
          {project.folder && <div className="muted storage-path">{project.folder}</div>}
          {!known && <div className="muted storage-path">{keptIn(project, folder)}</div>}
        </div>
        <span className="storage-size">{fmtBytes(project.bytes)}</span>
      </div>
      {refused && (
        <p className="notice notice-error" role="alert">
          {refused}
        </p>
      )}
      {goesWhole(project) ? (
        <Row label="Everything kept for it" bytes={project.bytes} clear={wholeOf(project)} project={project} storage={storage} />
      ) : (
        <>
          {outputs && project.build > 0 && (
            <Row label="Build cache" bytes={project.build} clear={known ? { what: "build", outputs } : null} project={project} storage={storage} />
          )}
          {outputs &&
            project.saves.map(({ app, bytes }) => (
              <Row
                key={app}
                label={`Saves of ${app}`}
                bytes={bytes}
                clear={known ? { what: "saves", outputs, app } : null}
                project={project}
                storage={storage}
              />
            ))}
          {kept && (
            <Row
              label="Undo history"
              note={undoLine(project)}
              bytes={project.undo}
              clear={known && project.undoable > 0 ? { what: "undo", kept } : null}
              project={project}
              storage={storage}
            />
          )}
        </>
      )}
    </div>
  );
}

// One part of what a project keeps. Its button asks first, in the row.
function Row({
  label,
  note,
  bytes,
  clear,
  project,
  storage,
}: {
  label: string;
  note?: string;
  bytes: number;
  // Null when there is nothing of it to clear.
  clear: Clear | null;
  project: ProjectUse;
  storage: Storage;
}) {
  const [asking, setAsking] = useState(false);
  const busy = clear !== null && storage.busy === clearKey(clear);
  const idle = storage.busy === null;
  // The keyboard goes to the question as it opens, and back to the button
  // that asked once that is there to take it.
  const cancel = useRef<HTMLButtonElement>(null);
  const opener = useRef<HTMLButtonElement>(null);
  const back = useRef(false);
  useEffect(() => {
    if (asking) cancel.current?.focus();
  }, [asking]);
  useEffect(() => {
    if (asking || !idle || !back.current) return;
    back.current = false;
    opener.current?.focus();
  }, [asking, idle]);
  return (
    <div className="storage-row">
      <div className="storage-what">
        <span>
          {label}
          {note && <span className="muted"> · {note}</span>}
        </span>
        <span className="storage-size">{fmtBytes(bytes)}</span>
        {/* Keeps the sizes in one column. */}
        {(!clear || asking) && <span className="storage-no-button" aria-hidden="true" />}
        {clear && !asking && (
          <button ref={opener} type="button" aria-busy={busy} disabled={storage.busy !== null} onClick={() => setAsking(true)}>
            {clearLabel(clear)}
          </button>
        )}
      </div>
      {clear && asking && (
        <div className="storage-ask" role="group" aria-label={label}>
          <p>{clearNote(clear, project)}</p>
          <button
            ref={cancel}
            type="button"
            onClick={() => {
              back.current = true;
              setAsking(false);
            }}
          >
            Cancel
          </button>
          <button
            type="button"
            className="is-danger"
            onClick={() => {
              back.current = true;
              setAsking(false);
              void storage.clear(clear, projectKey(project));
            }}
          >
            {clearLabel(clear)}
          </button>
        </div>
      )}
    </div>
  );
}
