// What a new application can start from, over the prompt for it: a tile for each
// kind, and once one is picked, the modifiers it can be made with, a row for
// each group. Each pick writes in the prompt, and none has to be made. Asking
// for another kind shows the kinds again and changes nothing until one is
// picked.

import { useEffect, useRef, useState, type MouseEvent } from "react";
import type { Draft } from "../state/drafts";
import {
  GROUPS,
  STARTERS,
  offered,
  retold,
  starterOf,
  toggled,
  withStarter,
  type Picked,
  type Starter,
} from "../state/starters";
import { useMoves } from "../views/useMoves";

export function Wizard({
  draft,
  onDraft,
  onCue,
}: {
  draft: Draft | undefined;
  onDraft: (draft: Draft) => void;
  // Put the cursor in the prompt, after a pick made with the mouse. One made
  // with the keyboard or by touch leaves it on the choices, so they can be gone
  // along, a screen reader says what changed, and no keyboard comes up over
  // them.
  onCue: () => void;
}) {
  const starter = starterOf(draft?.starter);
  const [choosing, setChoosing] = useState(false);
  const chosen = choosing ? null : starter;
  const picked: Picked = { starter, modifiers: draft?.modifiers ?? [] };
  // Whether the press that a click ends was a mouse's: a touch or a key is not.
  const mouse = useRef(false);
  const box = useRef<HTMLDivElement>(null);
  // How many times the keyboard or a touch went from the kinds to the
  // modifiers or back, which takes what was pressed away.
  const [turned, setTurned] = useState(0);
  useMoves(box, chosen?.id ?? "");
  useEffect(() => {
    if (turned === 0) return;
    const kind = box.current?.querySelector<HTMLElement>(".wizard-kind[aria-pressed=true]");
    (kind ?? box.current?.querySelector("button"))?.focus();
  }, [turned]);

  // Where the focus goes after a press that did, or did not, take what was
  // pressed away.
  const pressed = (e: MouseEvent, gone: boolean) => {
    if (mouse.current && e.detail > 0) onCue();
    else if (gone) setTurned(turned + 1);
    mouse.current = false;
  };

  const pick = (e: MouseEvent, to: Picked) => {
    const { text, added } = retold({ text: draft?.text ?? "", added: draft?.added ?? [] }, picked, to);
    onDraft({
      text,
      starter: to.starter?.label,
      modifiers: to.modifiers.length > 0 ? to.modifiers : undefined,
      added: added.length > 0 ? added : undefined,
    });
    setChoosing(false);
    pressed(e, chosen === null);
  };
  return (
    <div
      ref={box}
      className="wizard"
      onPointerDown={(e) => {
        mouse.current = e.pointerType === "mouse";
      }}
    >
      {chosen ? (
        <>
          <header className="wizard-chosen">
            <button
              type="button"
              className="wizard-kind-picked"
              data-k={chosen.id}
              onClick={(e) => {
                setChoosing(true);
                pressed(e, true);
              }}
            >
              <KindIcon starter={chosen} />
              {chosen.label}
              <small>Change</small>
            </button>
            <h2>Make it yours</h2>
          </header>
          <p className="muted">Everything here is optional. Your picks write the prompt below, and you can edit it.</p>
          <Groups starter={chosen} picked={picked} onPick={pick} />
        </>
      ) : (
        <>
          <header>
            <h2>What do you want to make?</h2>
            <p className="muted">Pick a kind to shape it step by step, or just describe it below.</p>
          </header>
          <div className="wizard-kinds">
            {STARTERS.map((one) => (
              <button
                key={one.id}
                type="button"
                className="wizard-kind"
                data-k={one.id}
                aria-pressed={one === starter}
                onClick={(e) => pick(e, withStarter(picked, one))}
              >
                <KindIcon starter={one} />
                {one.label}
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  );
}

// The modifiers `starter` offers, by group.
function Groups({
  starter,
  picked,
  onPick,
}: {
  starter: Starter;
  picked: Picked;
  onPick: (e: MouseEvent, to: Picked) => void;
}) {
  return GROUPS.map((group) => {
    const modifiers = offered(starter, group);
    if (modifiers.length === 0) return null;
    const id = `wizard-${group.id}`;
    return (
      <div key={group.id} className="wizard-group" role="group" aria-labelledby={id}>
        <h3 id={id}>
          {group.label} <small>{group.one ? "Pick one" : "Pick any"}</small>
        </h3>
        <div className="wizard-modifiers">
          {modifiers.map((one) => (
            <button
              key={one.label}
              type="button"
              className="wizard-modifier"
              aria-pressed={picked.modifiers.includes(one.label)}
              onClick={(e) => onPick(e, toggled(picked, one))}
            >
              {one.label}
            </button>
          ))}
        </div>
      </div>
    );
  });
}

function KindIcon({ starter }: { starter: Starter }) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path
        d={starter.icon}
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
