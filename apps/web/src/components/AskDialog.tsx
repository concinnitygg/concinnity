// What the person asked to do with a prompt, over the page, which is dimmed
// behind it: for a new application, the prompt bar with what it can start
// from under that, in one dialog; for an application they asked to change, the
// prompt bar alone. With no folder open it asks for one first. It closes when
// asked and once the prompt is sent, as the page shows the run. What is typed
// in its bar, and what is picked over it, are kept by whoever shows it.

import { useState } from "react";
import type { App } from "../state/apps";
import type { Draft } from "../state/drafts";
import type { Folder } from "../state/folders";
import { retold, starterOf, type Picked, type Told } from "../state/starters";
import { useAddFolder } from "../views/useAddFolder";
import type { Prompt } from "../views/usePrompt";
import { AgentPanel } from "./AgentPanel";
import { CreateCard } from "./CreateCard";
import { Modal } from "./Modal";
import { PathBox } from "./PathBox";

// What is asked: to make a new application, or to change one.
export type Ask = "new" | { app: App };

export function AskDialog({
  folder,
  prompt,
  ask,
  draft,
  onDraft,
  onClose,
}: {
  // The open folder, or null with none.
  folder: Folder | null;
  prompt: Prompt;
  ask: Ask;
  // What was typed about this and not sent, when anything was.
  draft: Draft | undefined;
  // Keep what is typed, or drop it with null once it is sent.
  onDraft: (draft: Draft | null) => void;
  onClose: () => void;
}) {
  if (!folder) return <NeedFolder onClose={onClose} />;
  const text = draft?.text ?? "";
  const sent = () => {
    onDraft(null);
    onClose();
  };
  if (ask === "new") {
    return (
      <Modal title="New app" className="is-ask" onClose={onClose}>
        <NewApp prompt={prompt} draft={draft} onDraft={onDraft} onSent={sent} />
      </Modal>
    );
  }
  return (
    <Modal title={`Change ${ask.app.name}`} className="is-ask is-bare" bare onClose={onClose}>
      <AgentPanel
        prompt={prompt}
        asking={ask}
        text={text}
        onText={(text) => onDraft({ text })}
        onSent={sent}
        onClose={onClose}
      />
    </Modal>
  );
}

// The prompt bar for a new application, over what it can start from, so the
// bar stays where it is and in view as picks write in it: what the dialog
// for a new one holds, and what the home page of a folder with no
// application has on the page itself in place of its cards.
export function NewApp({
  prompt,
  draft,
  onDraft,
  onSent,
}: {
  prompt: Prompt;
  draft: Draft | undefined;
  onDraft: (draft: Draft | null) => void;
  onSent: () => void;
}) {
  // Raised by a pick made with the mouse, after which the bar takes the
  // cursor. One made with the keyboard or by touch leaves it on what was
  // pressed, so the row can be gone along, a screen reader says what changed,
  // and no keyboard comes up over the choices.
  const [cue, setCue] = useState(0);
  const text = draft?.text ?? "";
  const starter = starterOf(draft?.starter);
  const picked: Picked = { starter, extras: draft?.extras ?? [] };
  const told: Told = { text, added: draft?.added ?? [] };
  const kept = ({ text, added }: Told, { starter, extras }: Picked) =>
    onDraft({
      text,
      starter: starter?.label,
      extras: extras.length > 0 ? extras : undefined,
      added: added.length > 0 ? added : undefined,
    });
  return (
    <div className="ask-new">
      <header className="ask-new-head">
        <h2>What do you want to make?</h2>
        <p className="muted">Say it in your own words, or pick a place to start.</p>
      </header>
      <AgentPanel
        prompt={prompt}
        asking={{ starter }}
        text={text}
        onText={(text) => kept({ ...told, text }, picked)}
        onSent={onSent}
        cue={cue}
      />
      <CreateCard
        picked={picked}
        onPick={(to, byMouse) => {
          kept(retold(told, picked, to), to);
          if (byMouse) setCue(cue + 1);
        }}
      />
    </div>
  );
}

// An application is made in a folder, so with none open the person is asked
// for one. The folder they add opens, and its page has New.
function NeedFolder({ onClose }: { onClose: () => void }) {
  const adding = useAddFolder(onClose);
  return (
    <Modal title="New app" className="is-ask" onClose={onClose}>
      <section className="createcard" aria-labelledby="needfolder-title">
        <h2 id="needfolder-title">Pick a folder first</h2>
        <p className="muted">An app is kept in a folder on this computer. Add the folder to make yours in.</p>
        <div className="createcard-tiles">
          <button type="button" className="createcard-tile" disabled={adding.busy} onClick={adding.start}>
            {adding.busy && adding.typing === null ? "Waiting for the folder picker..." : "Add folder..."}
          </button>
        </div>
        {adding.refused && (
          <p className="folder-menu-refused" role="alert">
            {adding.refused}
          </p>
        )}
        <PathBox adding={adding} />
      </section>
    </Modal>
  );
}
