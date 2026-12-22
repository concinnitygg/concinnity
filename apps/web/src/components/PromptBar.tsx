// The prompt bar: what to ask the agent, the agent program and model it runs,
// why nothing can be sent when that is so, and the files to add to the open
// project, picked or dropped onto it, with lines over it for the files on
// their way and whatever else its page puts there. It names what it is about:
// the application it changes, or a new one and the starter picked for it.
// Its text is kept by whoever shows it. Where it is opened on request it can
// be closed again. Two glints run apart along its border once when the page
// first loads.

import { useEffect, useRef, useState, type DragEvent, type ReactNode } from "react";
import type { App } from "../state/apps";
import { accept, tally } from "../state/upload";
import type { Pick } from "../views/useAgent";
import type { Uploads } from "../views/useUpload";
import { AgentPicker } from "./AgentPicker";

// Whether the bar has shone since the page loaded, so it shines once only.
let shone = false;

const PROMPT_ID = "prompt";

// The glint that ends last, after which the shine is taken away.
const LAST_GLINT = "glint-right";

export function PromptBar({
  about,
  starter,
  text,
  onText,
  pick,
  blocked,
  hushed,
  busy,
  onSend,
  uploads,
  uploadBlocked,
  onClose,
  eager = false,
  cue,
  children,
}: {
  // The application the prompt changes, or null for a new one.
  about: App | null;
  // The label of the starter picked for a new one, or null.
  starter: string | null;
  // What is typed in it.
  text: string;
  onText: (text: string) => void;
  // What the prompt runs.
  pick: Pick;
  // Why nothing can be sent now, or null.
  blocked: string | null;
  // Whether to show the usual hint in place of `blocked`, which is too new to say.
  hushed: boolean;
  // Whether a call is in flight.
  busy: boolean;
  // Send the prompt; true when it went.
  onSend: (text: string) => Promise<boolean>;
  uploads: Uploads;
  // Why no file can be added now, or null.
  uploadBlocked: string | null;
  // Close it, where it can be closed by itself.
  onClose?: () => void;
  // Whether it takes the cursor as it opens, and again each time `cue`
  // changes, as something put text in it.
  eager?: boolean;
  cue?: number;
  // The lines shown over the bar.
  children?: ReactNode;
}) {
  const [dragging, setDragging] = useState(false);
  const [shine, setShine] = useState(() => !shone);
  const picker = useRef<HTMLInputElement>(null);
  const box = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    shone = true;
  }, []);
  // The cursor goes after the text it opens with, and after what a pick put
  // there.
  useEffect(() => {
    const field = box.current;
    if (!eager || !field) return;
    field.focus();
    field.setSelectionRange(field.value.length, field.value.length);
  }, [eager, cue]);

  const reason = hushed ? null : blocked;
  const canSend = !busy && blocked === null && text.trim() !== "";
  const canUpload = uploadBlocked === null && !uploads.busy;

  const send = async () => {
    if (!canSend) return;
    await onSend(text.trim());
  };

  const take = (files: FileList | null) => {
    if (files && files.length > 0 && canUpload) void uploads.add(Array.from(files));
  };

  const drop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    take(e.dataTransfer.files);
  };

  const classes = ["promptbar", dragging && "is-dragging"].filter(Boolean).join(" ");
  return (
    <div className="promptbar-wrap">
      {children}
      {uploads.items.length > 0 && <UploadList uploads={uploads} />}
      <div
        className={classes}
        onDragOver={(e) => {
          if (!canUpload || !e.dataTransfer.types.includes("Files")) return;
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={drop}
      >
        {shine && (
          <span
            className="promptbar-glint"
            aria-hidden="true"
            onAnimationEnd={(e) => e.animationName === LAST_GLINT && setShine(false)}
          >
            <span className="glint-left" />
            <span className="glint-right" />
          </span>
        )}
        <div className="promptbar-head">
          <label className="promptbar-about" htmlFor={PROMPT_ID} title={about?.name}>
            {about ? (
              <>
                Change <strong>{about.name}</strong>
              </>
            ) : (
              <>
                <strong>New app</strong>
                {starter && `: ${starter}`}
              </>
            )}
          </label>
          {onClose && (
            <button type="button" className="strip-close" aria-label="Close" onClick={onClose}>
              &times;
            </button>
          )}
        </div>
        <textarea
          ref={box}
          id={PROMPT_ID}
          placeholder={about ? "Describe what to change" : "Describe what to make"}
          rows={1}
          value={text}
          onChange={(e) => onText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              void send();
            }
          }}
        />
        <div className="promptbar-row">
          <button
            type="button"
            className="icon-button"
            aria-label="Add files to the project"
            title={uploadBlocked ?? "Add files to the project, as cn add does"}
            disabled={!canUpload}
            onClick={() => picker.current?.click()}
          >
            <PaperclipIcon />
          </button>
          <input
            ref={picker}
            type="file"
            multiple
            hidden
            accept={accept(uploads.extensions)}
            onChange={(e) => {
              take(e.target.files);
              e.target.value = "";
            }}
          />
          <AgentPicker pick={pick} />
          <span className={`promptbar-reason${reason || dragging ? "" : " is-hint"}`} role="status">
            {reason ?? (dragging ? "Drop to add the files to the project" : "Enter sends, Shift+Enter starts a line")}
          </span>
          <button
            type="button"
            className={`send-button${busy ? " is-busy" : ""}`}
            aria-label="Send"
            aria-busy={busy}
            disabled={!canSend}
            onClick={() => void send()}
          >
            {busy ? <span className="send-spinner" /> : <ArrowIcon />}
          </button>
        </div>
      </div>
    </div>
  );
}

// The files on their way into the project, a line each under a line that
// tallies them; one skipped file is said in the tally alone.
function UploadList({ uploads }: { uploads: Uploads }) {
  const [only] = uploads.items;
  const listed = !(uploads.items.length === 1 && only.state === "skipped");
  return (
    <div className="strip strip-list" role="status">
      <div className="strip-row">
        <span className="strip-text">{uploads.busy ? "Adding files..." : tally(uploads.items)}</span>
        {!uploads.busy && (
          <button type="button" className="strip-close" aria-label="Dismiss" onClick={uploads.clear}>
            &times;
          </button>
        )}
      </div>
      {listed && (
        <ul>
          {uploads.items.map((item) => (
            <li key={item.name} className={`upload is-${item.state}`}>
              <code>{item.name}</code>
              <span className="upload-lines">
                {item.state === "waiting" || item.state === "sending" ? "Adding..." : item.lines.join("; ")}
              </span>
              {(item.state === "clash" || item.state === "held") && (
                <button
                  type="button"
                  className="strip-button"
                  disabled={!uploads.resendable}
                  onClick={() => void uploads.resend(item.name)}
                >
                  {item.state === "clash" ? "Replace" : "Send again"}
                </button>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function ArrowIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
      <path
        d="M8 13V3M3.5 7.5 8 3l4.5 4.5"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function PaperclipIcon() {
  return (
    <svg width="17" height="17" viewBox="0 0 16 16" aria-hidden="true">
      <path
        d="M13.5 7.6 8.2 12.9a3.3 3.3 0 0 1-4.7-4.7l5.6-5.6a2.2 2.2 0 0 1 3.1 3.1l-5.5 5.5a1.1 1.1 0 0 1-1.6-1.6l5-5"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
