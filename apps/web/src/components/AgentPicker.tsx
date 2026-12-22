// What the prompt runs, picked by the prompt bar: one button that names the
// agent program and opens a menu of the programs. The picked program's model
// and how hard it thinks are under Advanced there, closed until asked for: its
// own models beside its own default, or another that is named, and its
// efforts.

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { nextStep, standing, type Provider } from "../state/agent";
import type { Pick } from "../views/useAgent";

// The tallest the menu gets; past it, or the room there is, it scrolls.
const TALLEST = 520;

// The gap between the button, the menu and the page's edge.
const GAP = 6;

interface Place {
  left: number;
  side: { top?: number; bottom?: number; maxHeight: number };
}

function placeBy(button: DOMRect, height: number): Place {
  const over = button.top - 2 * GAP;
  const under = height - button.bottom - 2 * GAP;
  const side =
    over > under
      ? { bottom: height - button.top + GAP, maxHeight: Math.min(over, TALLEST) }
      : { top: button.bottom + GAP, maxHeight: Math.min(under, TALLEST) };
  return { left: button.left, side };
}

export function AgentPicker({ pick }: { pick: Pick }) {
  const { provider } = pick;
  // Where the menu opens: over or under the button, wherever there is more
  // room. The prompt bar clips what leaves it, so the menu is drawn outside
  // it: in the dialog the bar is in, which is over the rest of the page, or
  // else in the page.
  const [at, setAt] = useState<(Place & { into: Element }) | null>(null);
  const open = at !== null;
  const button = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const setOpen = (on: boolean) => {
    const from = button.current;
    setAt(
      on && from
        ? { ...placeBy(from.getBoundingClientRect(), window.innerHeight), into: from.closest("dialog") ?? document.body }
        : null,
    );
  };

  // A click outside, Escape or a resize closes the menu.
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => {
      const target = e.target as Node;
      if (!button.current?.contains(target) && !menu.current?.contains(target)) setAt(null);
    };
    const escape = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      // The menu alone closes, not a dialog it is in.
      e.preventDefault();
      setAt(null);
    };
    const resize = () => setAt(null);
    document.addEventListener("pointerdown", away);
    document.addEventListener("keydown", escape);
    window.addEventListener("resize", resize);
    return () => {
      document.removeEventListener("pointerdown", away);
      document.removeEventListener("keydown", escape);
      window.removeEventListener("resize", resize);
    };
  }, [open]);

  if (!provider) return null;
  const label = [provider.name, pick.model ?? "Default model", pick.effort && `${pick.effort} effort`]
    .filter(Boolean)
    .join(" \u00b7 ");
  const choose = (id: string, model: string | null) => {
    pick.choose(id, model);
    setOpen(false);
  };

  return (
    <>
      <button
        ref={button}
        type="button"
        className={`promptbar-folder agent-picker-button${open ? " is-open" : ""}`}
        aria-haspopup="dialog"
        aria-expanded={open}
        title={label}
        onClick={() => setOpen(!open)}
      >
        <span className="agent-picker-label">{provider.name}</span>
        <Caret />
      </button>
      {at &&
        createPortal(
          <div
            ref={menu}
            className="agent-menu"
            role="dialog"
            aria-label="Agent"
            // Held 8px inside a narrow page; 288px is the menu's width and that gap.
            style={{ left: `max(8px, min(${at.left}px, 100vw - 288px))`, ...at.side }}
          >
            <div className="agent-menu-group" role="radiogroup" aria-label="Agent">
              {pick.providers.map((p) => {
                const on = p.id === provider.id;
                const step = nextStep(p);
                return (
                  <button
                    key={p.id}
                    type="button"
                    role="radio"
                    aria-checked={on}
                    className={`agent-menu-item${on ? " is-picked" : ""}`}
                    onClick={() => choose(p.id, pick.modelOf(p.id))}
                  >
                    <Check on={on} />
                    {p.name}
                    {step && (
                      <span className="agent-menu-standing" title={step.how}>
                        {standing(p)}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
            <details className="agent-menu-group agent-menu-advanced">
              <summary>Advanced</summary>
              <Models provider={provider} model={pick.model} onChoose={(model) => pick.choose(provider.id, model)} />
              {provider.efforts.length > 0 && (
                <>
                  <div className="agent-menu-head">Effort</div>
                  <div className="agent-menu-efforts" role="radiogroup" aria-label="Effort">
                    {[null, ...provider.efforts].map((effort) => (
                      <button
                        key={effort ?? ""}
                        type="button"
                        role="radio"
                        aria-checked={pick.effort === effort}
                        className={`agent-menu-effort${pick.effort === effort ? " is-picked" : ""}`}
                        onClick={() => pick.setEffort(effort)}
                      >
                        {effort ?? "Default"}
                      </button>
                    ))}
                  </div>
                </>
              )}
            </details>
          </div>,
          at.into,
        )}
    </>
  );
}

// The picked program's models: its default, those it offers, the one kept if
// it offers it not, and a way to name another.
function Models({
  provider,
  model,
  onChoose,
}: {
  provider: Provider;
  model: string | null;
  onChoose: (model: string | null) => void;
}) {
  const [naming, setNaming] = useState(false);
  const [text, setText] = useState("");
  const offered = model && !provider.models.includes(model) ? [...provider.models, model] : provider.models;
  const item = (value: string | null, name: string) => {
    const on = model === value;
    return (
      <button
        key={value ?? ""}
        type="button"
        role="radio"
        aria-checked={on}
        className={`agent-menu-item${on ? " is-picked" : ""}`}
        onClick={() => onChoose(value)}
      >
        <Check on={on} />
        {name}
      </button>
    );
  };
  const commit = () => {
    setNaming(false);
    if (text.trim()) onChoose(text.trim());
  };
  return (
    <div role="radiogroup" aria-label={`${provider.name} model`}>
      <div className="agent-menu-head">Model</div>
      {item(null, "Default model")}
      {offered.map((m) => item(m, m))}
      {naming ? (
        <input
          className="agent-menu-name"
          aria-label={`A ${provider.name} model`}
          placeholder={`A ${provider.name} model`}
          autoFocus
          value={text}
          onChange={(e) => setText(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Enter") commit();
            if (e.key === "Escape") {
              e.stopPropagation();
              setNaming(false);
            }
          }}
        />
      ) : (
        <button
          type="button"
          className="agent-menu-item agent-menu-other"
          onClick={() => {
            setText("");
            setNaming(true);
          }}
        >
          <Check on={false} />
          Other model...
        </button>
      )}
    </div>
  );
}

function Check({ on }: { on: boolean }) {
  return (
    <span className="agent-menu-check" aria-hidden="true">
      {on ? "\u2713" : ""}
    </span>
  );
}

function Caret() {
  return (
    <svg className="agent-picker-caret" viewBox="0 0 10 6" width="9" height="6" aria-hidden="true">
      <path d="M1 5l4-4 4 4" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
    </svg>
  );
}
