// The settings' Storage tab: how much of the disk Concinnity uses and for
// what, then each project with what is kept for it and a button to clear each
// part. The settings that govern it sit between. A button asks before it
// clears.

import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  clearKey,
  clearLabel,
  clearNote,
  diskLine,
  goesWhole,
  keptIn,
  partsOf,
  projectKey,
  projectName,
  share,
  stateNote,
  undoLine,
  wholeOf,
  type Clear,
  type Part,
  type ProjectUse,
  type Usage,
} from "../state/storage";
import { fmtBytes } from "../utils";
import { useStorage, type Storage } from "../views/useStorage";

export function StorageSection({ children }: { children: ReactNode }) {
  const storage = useStorage();
  const { usage, failed, refused, ended } = storage;
  // When a clear takes away the row the keyboard was in, it goes to the
  // heading over the rows, not back to the top of the page.
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    if (ended > 0 && (!document.activeElement || document.activeElement === document.body)) heading.current?.focus();
  }, [ended]);
  // A refusal whose row is gone is still said.
  const orphan = refused && !usage?.projects.some((project) => projectKey(project) === refused.project);
  return (
    <>
      <section className="card form storage" aria-labelledby="storage-heading">
        <h3 id="storage-heading" className="form-heading">
          On this computer
        </h3>
        {failed && (
          <p className="notice notice-error" role="alert">
            {failed}
          </p>
        )}
        {usage ? <Bars usage={usage} /> : !failed && <p className="muted field">Measuring...</p>}
      </section>
      <section className="card form">{children}</section>
      {usage && (usage.projects.length > 0 || orphan) && (
        <section className="card form storage" aria-labelledby="storage-projects">
          <h3 id="storage-projects" className="form-heading" tabIndex={-1} ref={heading}>
            Projects
          </h3>
          {orphan && (
            <p className="notice notice-error" role="alert">
              {refused.why}
            </p>
          )}
          {usage.projects.map((project) => (
            <Project key={projectKey(project)} project={project} folder={usage.folder} storage={storage} />
          ))}
        </section>
      )}
    </>
  );
}

// The disk, with Concinnity's share of it, and that share by kind.
function Bars({ usage }: { usage: Usage }) {
  const parts = partsOf(usage);
  const { disk } = usage;
  const others = disk ? Math.max(0, disk.total - disk.free - usage.bytes) : 0;
  return (
    <div className="storage-bars">
      <p className="storage-line">{diskLine(usage)}</p>
      {disk && (
        <div
          className="storage-bar"
          role="img"
          aria-label={`${fmtBytes(disk.total - disk.free)} of ${fmtBytes(disk.total)} used`}
        >
          <span className="storage-part is-ours" style={{ width: `${share(usage.bytes, disk.total)}%` }} title={`Concinnity: ${fmtBytes(usage.bytes)}`} />
          <span className="storage-part is-others" style={{ width: `${share(others, disk.total)}%` }} title={`Everything else: ${fmtBytes(others)}`} />
        </div>
      )}
      {disk && (
        <ul className="storage-legend">
          <Key className="is-ours" label="Concinnity" bytes={usage.bytes} />
          <Key className="is-others" label="Everything else" bytes={others} />
          <Key className="is-free" label="Free" bytes={disk.free} />
        </ul>
      )}
      <p className="storage-line">
        What Concinnity keeps, in <code>{usage.folder}</code>
      </p>
      <div className="storage-bar" role="img" aria-label="What Concinnity keeps, by kind">
        {parts.map((part) => (
          <span
            key={part.id}
            className={`storage-part is-${part.id}`}
            style={{ width: `${share(part.bytes, usage.bytes)}%` }}
            title={`${part.label}: ${fmtBytes(part.bytes)}`}
          />
        ))}
      </div>
      <ul className="storage-legend">
        {parts.map((part: Part) => (
          <Key key={part.id} className={`is-${part.id}`} label={part.label} bytes={part.bytes} />
        ))}
      </ul>
      {usage.versions.length > 0 && (
        <p className="muted storage-versions">
          Installed versions:{" "}
          {usage.versions.map(({ name, bytes, running }) => `${name}${running ? " (running)" : ""}, ${fmtBytes(bytes)}`).join("; ")}
          . An update removes the ones no longer used.
        </p>
      )}
    </div>
  );
}

function Key({ className, label, bytes }: { className: string; label: string; bytes: number }) {
  return (
    <li>
      <span className={`storage-swatch ${className}`} aria-hidden="true" />
      {label}
      <span className="muted">{fmtBytes(bytes)}</span>
    </li>
  );
}

function Project({ project, folder, storage }: { project: ProjectUse; folder: string; storage: Storage }) {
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
