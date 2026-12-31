// What a new application can start from, under the prompt for it: a pill for
// each kind, and in their place once one is picked, the modifiers it can be made
// with, a row for each group. Each pick writes in the prompt, and none has to be
// made: one pressed again is let go, and its words with it. Letting the kind go
// lets its modifiers go too and shows the kinds again.

import { useEffect, useRef, useState, type CSSProperties, type MouseEvent } from "react";
import type { Draft } from "../state/drafts";
import {
  GROUPS,
  STARTERS,
  offered,
  pickedOf,
  repicked,
  toggled,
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
  const picked = pickedOf(draft);
  const { starter } = picked;
  // Whether the press that a click ends was a mouse's: a touch or a key is not.
  const mouse = useRef(false);
  const box = useRef<HTMLDivElement>(null);
  // The kind the keyboard or a touch last picked or let go. That draws its
  // button anew in another place, where the focus follows it.
  const [turned, setTurned] = useState<{ id: string } | null>(null);
  useMoves(box, starter?.id ?? "");
  useEffect(() => {
    if (turned) box.current?.querySelector<HTMLElement>(`[data-k="${turned.id}"]`)?.focus();
  }, [turned]);

  const pick = (e: MouseEvent, to: Picked) => {
    onDraft(repicked(draft, to));
    const kind = to.starter ?? starter;
    if (mouse.current && e.detail > 0) onCue();
    else if (kind && to.starter !== starter) setTurned({ id: kind.id });
    mouse.current = false;
  };
  return (
    <div
      ref={box}
      className="wizard"
      onPointerDown={(e) => {
        mouse.current = e.pointerType === "mouse";
      }}
    >
      {starter ? (
        <>
          <button
            type="button"
            className="wizard-kind-picked"
            data-k={starter.id}
            aria-pressed="true"
            onClick={(e) => pick(e, { starter: null, modifiers: [] })}
          >
            <KindIcon starter={starter} />
            {starter.label}
          </button>
          <Groups starter={starter} picked={picked} onPick={pick} />
        </>
      ) : (
        <div className="wizard-kinds" role="group" aria-label="Kinds to start from">
          {STARTERS.map((one) => (
            <button
              key={one.id}
              type="button"
              className="wizard-kind"
              data-k={one.id}
              aria-pressed="false"
              onClick={(e) => pick(e, { starter: one, modifiers: [] })}
            >
              <KindIcon starter={one} />
              {one.label}
            </button>
          ))}
        </div>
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
    <svg viewBox="0 0 24 24" aria-hidden="true" style={{ "--hue": starter.hue } as CSSProperties}>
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
