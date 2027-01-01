// The settings' Storage tab: how much of the disk Concinnity uses and for
// what, then each project with what is kept for it and a button to clear each
// part. The settings that govern it sit between. A button asks before it
// clears.

import { useEffect, useRef, type ReactNode } from "react";
import { projectKey } from "../state/storage";
import { StorageBars } from "./StorageBars";
import { StorageProject } from "./StorageProject";
import { useStorage } from "./useStorage";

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
        {usage ? <StorageBars usage={usage} /> : !failed && <p className="muted field">Measuring...</p>}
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
            <StorageProject key={projectKey(project)} project={project} folder={usage.folder} storage={storage} />
          ))}
        </section>
      )}
    </>
  );
}
