// What the prompt runs, picked by the prompt bar: one button that names the
// model and opens a menu of the agent programs, the picked one's models, and
// the options the picked model takes. The menu stays open while they are set.

import { useCallback, useEffect, useState, type KeyboardEvent } from "react";
import { createPortal } from "react-dom";
import { useMenu } from "../shared/useMenu";
import { nextStep, standing } from "../state/agent";
import { roundTo } from "../state/focus";
import { pickedLabel } from "../state/models";
import { placeMenu, type MenuPlace } from "../utils";
import { ModelList } from "./ModelList";
import { ModelOptions } from "./ModelOptions";
import type { Pick } from "./useAgent";

// The menu's width, set on it here so it is placed before it is drawn. A narrow
// page makes it narrower (`agent-picker.css`).
const WIDTH = 464;

// The tallest the menu gets, and the least room it leaves over or under it.
const ROOM = { tallest: 560, margin: 6 };

export function AgentPicker({ pick }: { pick: Pick }) {
  const { provider } = pick;
  // Where the menu opens: over or under the button, wherever there is more
  // room. The prompt bar clips what leaves it, so the menu is drawn outside
  // it, in the page.
  const [at, setAt] = useState<MenuPlace | null>(null);
  const open = at !== null;
  const close = useCallback(() => setAt(null), []);
  const { button, menu } = useMenu(open, close, { onLeave: true, onResize: true });
  const toggle = () => {
    const box = button.current?.getBoundingClientRect();
    const width = document.documentElement.clientWidth;
    setAt(!open && box ? placeMenu(box, WIDTH, width, window.innerHeight, ROOM) : null);
  };

  // It opens with the keyboard in it: at the search over a long list, else at
  // the picked model.
  useEffect(() => {
    if (!open) return;
    const [first] = menu.current?.querySelectorAll<HTMLElement>(
      '.agent-menu-search:has(+ .agent-menu-models), .agent-menu-models [aria-checked="true"]',
    ) ?? [];
    first?.focus({ preventScroll: true });
  }, [open, menu]);

  if (!provider) return null;
  const label = pickedLabel(provider, pick.choice);

  return (
    <>
      <button
        ref={button}
        type="button"
        className={`promptbar-picker agent-picker-button${open ? " is-open" : ""}`}
        aria-haspopup="dialog"
        aria-expanded={open}
        title={[provider.name, label.model, label.options].filter(Boolean).join(" \u00b7 ")}
        onClick={toggle}
      >
        <span className="agent-picker-label">{label.model}</span>
        {label.options && <span className="agent-picker-options">{label.options}</span>}
        <Caret />
      </button>
      {at &&
        createPortal(
          <div
            ref={menu}
            className="agent-menu"
            role="dialog"
            aria-label="Agent and model"
            onKeyDown={step}
            style={{ left: at.left, width: WIDTH, ...at.side }}
          >
            <div className="agent-menu-programs" role="radiogroup" aria-label="Agent">
              {pick.providers.map((p) => {
                const on = p.id === provider.id;
                const next = nextStep(p);
                return (
                  <button
                    key={p.id}
                    type="button"
                    role="radio"
                    aria-checked={on}
                    className={`agent-menu-program${on ? " is-picked" : ""}`}
                    title={next?.how}
                    onClick={() => pick.choose(p.id)}
                  >
                    {p.name}
                    {next && <span className="agent-menu-standing">{standing(p)}</span>}
                  </button>
                );
              })}
            </div>
            <ModelList
              key={provider.id}
              provider={provider}
              model={pick.choice.model}
              onPick={(model) => pick.set("model", model)}
            />
            <ModelOptions provider={provider} choice={pick.choice} onSet={pick.set} />
          </div>,
          document.body,
        )}
    </>
  );
}

// Move between the models and their search with the up and down arrows, and
// round the whole menu with Tab.
function step(e: KeyboardEvent<HTMLDivElement>) {
  if (e.key === "Tab") {
    const stops = [...e.currentTarget.querySelectorAll<HTMLElement>("button, input")];
    const to = roundTo(stops.indexOf(e.target as HTMLElement), stops.length, e.shiftKey);
    if (to === null) return;
    e.preventDefault();
    stops[to].focus();
    return;
  }
  if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
  const stops = [...e.currentTarget.querySelectorAll<HTMLElement>(".agent-menu-search, .agent-menu-item")];
  const at = stops.indexOf(e.target as HTMLElement);
  const to = stops[at + (e.key === "ArrowDown" ? 1 : -1)];
  if (at < 0 || !to) return;
  e.preventDefault();
  to.focus();
}

function Caret() {
  return (
    <svg className="agent-picker-caret" viewBox="0 0 10 6" width="9" height="6" aria-hidden="true">
      <path d="M1 5l4-4 4 4" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
    </svg>
  );
}
