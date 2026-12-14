// The pinned third-party components this machine can install, each with its
// pinned release, what of it is installed, its terms, and a button that
// downloads it. The settings that govern them sit at the top.

import { useEffect, useState, type ReactNode } from "react";
import { callTool } from "../api/client";
import { why } from "../utils";
import { actionOf, fetchedNote, installedText, type Component } from "../views/vendor";

export function VendorSection({ children }: { children: ReactNode }) {
  const [components, setComponents] = useState<Component[] | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  // What the last install has to add, such as when an SDK applies.
  const [note, setNote] = useState<{ text: string; error: boolean } | null>(null);
  // The component downloading now.
  const [busy, setBusy] = useState<string | null>(null);
  // Bumped to list the components again.
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    let current = true;
    callTool("vendor-list").then(
      (reply) => {
        if (!current) return;
        if (reply.ok) setComponents(reply.components as Component[]);
        else setFailed(reply.error ?? "The components could not be listed");
      },
      (e: unknown) => current && setFailed(why(e)),
    );
    return () => {
      current = false;
    };
  }, [revision]);

  const download = async (component: Component) => {
    setBusy(component.name);
    setFailed(null);
    setNote(null);
    try {
      const reply = await callTool("vendor-fetch", {
        name: component.name,
        ...(component.accept ? { accept: true } : {}),
      });
      if (reply.ok) setNote(fetchedNote(component.name, reply));
      else setFailed(reply.error ?? `${component.name} did not install`);
    } catch (e) {
      setFailed(why(e));
    } finally {
      setBusy(null);
      setRevision((n) => n + 1);
    }
  };

  return (
    <section className="card form vendor" aria-labelledby="vendor-heading">
      <h2 id="vendor-heading" className="vendor-heading">
        Third-party tools
      </h2>
      {children}
      {failed && <p className="notice notice-error">{failed}</p>}
      {note && <p className={note.error ? "notice notice-error" : "notice"}>{note.text}</p>}
      {components === null && !failed && <p className="muted field">Reading the components...</p>}
      {components?.map((component) => (
        <VendorRow
          key={component.name}
          component={component}
          busy={busy === component.name}
          disabled={busy !== null}
          onDownload={() => void download(component)}
        />
      ))}
    </section>
  );
}

function VendorRow({
  component,
  busy,
  disabled,
  onDownload,
}: {
  component: Component;
  busy: boolean;
  disabled: boolean;
  onDownload: () => void;
}) {
  const [accepted, setAccepted] = useState(false);
  const action = actionOf(component);
  return (
    <div className="field vendor-row">
      <div className="field-text">
        <div className="field-label">
          {component.name} <span className="muted">{component.release}</span>
        </div>
        <div className="muted">{component.summary}</div>
        <div className="vendor-terms">
          {component.licenses.map((license) => (
            <a key={license.url} href={license.url} target="_blank" rel="noreferrer">
              {license.name}
            </a>
          ))}
        </div>
        {action && component.accept && (
          <label className="vendor-accept">
            <input type="checkbox" checked={accepted} onChange={(e) => setAccepted(e.target.checked)} />
            I accept these terms
          </label>
        )}
      </div>
      <div className="vendor-action">
        <span className={action ? "muted" : "vendor-installed"}>{installedText(component)}</span>
        {action && (
          <button
            type="button"
            aria-busy={busy}
            disabled={disabled || (component.accept && !accepted)}
            onClick={onDownload}
          >
            {busy ? (component.installed.state === "unstaged" ? "Staging" : "Downloading") : action}
          </button>
        )}
      </div>
    </div>
  );
}
