// What the prompt runs, picked by the prompt bar: one button that names the
// model and opens a menu of the agent programs, the picked one's models, and
// the options the picked model takes. The menu stays open while they are set.

import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { createPortal } from "react-dom";
import { nextStep, standing } from "../state/agent";
import { roundTo } from "../state/focus";
import { pickedLabel } from "../state/models";
import type { Pick } from "../views/useAgent";
import { ModelList } from "./ModelList";
import { ModelOptions } from "./ModelOptions";

// The tallest the menu gets; past it, or the room there is, it scrolls.
const TALLEST = 560;

// The gap between the button, the menu and the page's edge.
const GAP = 6;

interface Place {
  right: number;
  side: { top?: number; bottom?: number; maxHeight: number };
}

function placeBy(button: DOMRect, width: number, height: number): Place {
  const over = button.top - 2 * GAP;
  const under = height - button.bottom - 2 * GAP;
  const side =
    over > under
      ? { bottom: height - button.top + GAP, maxHeight: Math.min(over, TALLEST) }
      : { top: button.bottom + GAP, maxHeight: Math.min(under, TALLEST) };
  return { right: width - button.right, side };
}

export function AgentPicker({ pick }: { pick: Pick }) {
  const { provider } = pick;
  // Where the menu opens: over or under the button, wherever there is more
  // room. The prompt bar clips what leaves it, so the menu is drawn outside
  // it, in the page.
  const [at, setAt] = useState<Place | null>(null);
  const open = at !== null;
  const button = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const setOpen = (on: boolean) => {
    const from = button.current;
    setAt(on && from ? placeBy(from.getBoundingClientRect(), document.documentElement.clientWidth, window.innerHeight) : null);
  };

  // It opens with the keyboard in it: at the search over a long list, else at
  // the picked model.
  useEffect(() => {
    if (!open) return;
    const [first] = menu.current?.querySelectorAll<HTMLElement>(
      '.agent-menu-search:has(+ .agent-menu-models), .agent-menu-models [aria-checked="true"]',
    ) ?? [];
    first?.focus({ preventScroll: true });
  }, [open]);

  // A click or the keyboard going outside, Escape, a resize or
  // the browser's Back or Forward closes the menu.
  useEffect(() => {
    if (!open) return;
    const away = (e: Event) => {
      const target = e.target as Node;
      if (!button.current?.contains(target) && !menu.current?.contains(target)) setAt(null);
    };
    const escape = (e: globalThis.KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setAt(null);
      button.current?.focus();
    };
    const close = () => setAt(null);
    document.addEventListener("pointerdown", away);
    document.addEventListener("focusin", away);
    document.addEventListener("keydown", escape);
    window.addEventListener("resize", close);
    window.addEventListener("popstate", close);
    return () => {
      document.removeEventListener("pointerdown", away);
      document.removeEventListener("focusin", away);
      document.removeEventListener("keydown", escape);
      window.removeEventListener("resize", close);
      window.removeEventListener("popstate", close);
    };
  }, [open]);

  if (!provider) return null;
  const label = pickedLabel(provider, pick.choice);

  return (
    <>
      <button
        ref={button}
        type="button"
        className={`promptbar-folder agent-picker-button${open ? " is-open" : ""}`}
        aria-haspopup="dialog"
        aria-expanded={open}
        title={[provider.name, label.model, label.options].filter(Boolean).join(" \u00b7 ")}
        onClick={() => setOpen(!open)}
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
            // Held 8px inside a narrow page; 472px is the menu's width and that gap.
            style={{ right: `max(8px, min(${at.right}px, 100vw - 472px))`, ...at.side }}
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
