// The prompt bar: what to ask the agent, the agent program and model it runs,
// why nothing can be sent when that is so, and the files to add to the open
// project, picked or dropped onto it, with lines over it for the files on
// their way and whatever else its page puts there. It names what it is about:
// the application it changes, or a new one and the kind picked for it, unless
// its page says that for it, and then its lines are under it. Its text is kept
// by whoever shows it. As it is sent, its words set off for the head of their
// run. Two glints run apart along its border the first time one is shown.

import { useEffect, useRef, useState, type DragEvent, type ReactNode } from "react";
import type { App } from "../state/apps";
import { WAIT_FOR_RUN } from "../state/agent";
import { WAIT_FOR_EXPORT } from "../state/export";
import { launch } from "../state/flight";
import { accept, tally } from "../state/upload";
import type { Pick } from "../views/useAgent";
import type { Uploads } from "../views/useUpload";
import { AgentPicker } from "./AgentPicker";
import { CloseButton } from "./CloseButton";

// Whether a bar has shone since the page loaded, so it shines once only.
let shone = false;

const PROMPT_ID = "prompt";

// How long after Send and Stop change places neither takes a press, which may
// have been meant for the other.
const SWAP_MS = 600;

// The glint that ends last, after which the shine is taken away.
const LAST_GLINT = "glint-right";

export function PromptBar({
  about,
  starter,
  bare,
  text,
  onText,
  pick,
  blocked,
  hushed,
  busy,
  onSend,
  onStop,
  uploads,
  uploadBlocked,
  cue,
  children,
}: {
  // The application the prompt changes, or null for a new one.
  about: App | null;
  // The label of the kind picked for a new one, or null.
  starter: string | null;
  // Whether its page says what it is about, so it has no words of its own
  // for that, nor for how to send, and its lines are under it.
  bare?: boolean;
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
  // Stop the prompt going on about the application, with a button in the place of
  // Send, or null when none is.
  onStop: ((byKeyboard: boolean) => void) | null;
  uploads: Uploads;
  // Why no file can be added now, or null.
  uploadBlocked: string | null;
  // It takes the cursor each time this changes to more than 0.
  cue: number;
  // The lines shown over the bar, or under it when it is `bare`.
  children?: ReactNode;
}) {
  const [dragging, setDragging] = useState(false);
  const [shine, setShine] = useState(() => !shone);
  const picker = useRef<HTMLInputElement>(null);
  const box = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    shone = true;
  }, []);
  // The cursor goes after the text it has.
  useEffect(() => {
    const field = box.current;
    if (!field || cue === 0) return;
    field.focus();
    field.setSelectionRange(field.value.length, field.value.length);
  }, [cue]);

  // Whether a while has gone by since Send and Stop changed places, or a call
  // began or ended.
  const stopping = onStop !== null;
  const [button, setButton] = useState({ stopping, busy, settled: true });
  if (button.stopping !== stopping || button.busy !== busy) setButton({ stopping, busy, settled: false });
  useEffect(() => {
    if (button.settled) return;
    const timer = window.setTimeout(() => setButton({ ...button, settled: true }), SWAP_MS);
    return () => window.clearTimeout(timer);
  }, [button]);

  const reason = hushed ? null : blocked;
  const waits = reason === WAIT_FOR_RUN || reason === WAIT_FOR_EXPORT;
  const canSend = !busy && button.settled && blocked === null && text.trim() !== "";
  const canUpload = uploadBlocked === null && !uploads.busy;

  const send = async () => {
    const from = box.current?.getBoundingClientRect();
    if (!canSend || !from) return;
    // Its run may show before the server's answer is read.
    launch({ text: text.trim(), left: from.left, top: from.top });
    if (!(await onSend(text.trim()))) launch(null);
  };

  const take = (files: FileList | null) => {
    if (files && files.length > 0 && canUpload) void uploads.add(Array.from(files));
  };

  const drop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    take(e.dataTransfer.files);
  };

  const placeholder = about ? "Ask something, or describe a change" : "Describe what to make";
  const lines = (
    <>
      {children}
      {uploads.items.length > 0 && <UploadList uploads={uploads} />}
    </>
  );
  const classes = ["promptbar", dragging && "is-dragging"].filter(Boolean).join(" ");
  return (
    <div className="promptbar-wrap">
      {!bare && lines}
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
        {!bare && (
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
        )}
        <textarea
          ref={box}
          id={PROMPT_ID}
          aria-label={bare ? placeholder : undefined}
          placeholder={placeholder}
          rows={1}
          value={text}
          onChange={(e) => onText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              // A key held since Stop was pressed sends nothing.
              if (!e.repeat) void send();
            }
          }}
        />
        <div className="promptbar-row">
          <button
            type="button"
            className="icon-button"
            aria-label="Add files to the project"
            title={uploadBlocked ?? "Add files to the project"}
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
          <span className={`promptbar-reason${waits ? " is-wait" : reason || dragging ? "" : " is-hint"}`} role="status">
            {reason ??
              (dragging ? "Drop to add the files to the project" : !bare && "Enter sends, Shift+Enter starts a line")}
          </span>
          {onStop ? (
            <button
              key="stop"
              type="button"
              className="send-button is-stop"
              aria-label="Stop the agents"
              title="Stop the agents"
              disabled={busy || !button.settled}
              onClick={(e) => onStop(e.detail === 0)}
            >
              <StopIcon />
            </button>
          ) : (
            <button
              key="send"
              type="button"
              className={`send-button${busy ? " is-busy" : ""}`}
              aria-label="Send"
              aria-busy={busy}
              disabled={!canSend}
              onClick={() => void send()}
            >
              {busy ? <span className="send-spinner" /> : <ArrowIcon />}
            </button>
          )}
        </div>
      </div>
      {bare && (Boolean(children) || uploads.items.length > 0) && <div className="promptbar-lines">{lines}</div>}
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
          <CloseButton className="strip-close" small onClick={uploads.clear} />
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

function StopIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
      <rect x="3.5" y="3.5" width="9" height="9" rx="1.8" fill="currentColor" />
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
