// What a new application can start from, under the prompt for it, so what
// each pick writes there stays in view: a tile for each kind, and once one is
// picked, a row of the extras it can be made with. Pressing a tile or an
// extra picks it, and pressing one picked lets it go. None has to be: the
// prompt over them is there from the start.

import { useRef, type MouseEvent } from "react";
import { STARTERS, toggled, withStarter, type Picked } from "../state/starters";

export function CreateCard({
  picked,
  onPick,
}: {
  picked: Picked;
  // Told what is picked now, and whether a mouse picked it.
  onPick: (picked: Picked, byMouse: boolean) => void;
}) {
  const { starter, extras } = picked;
  // Whether the press that a click ends was a mouse's: a touch or a key is
  // not.
  const mouse = useRef(false);
  const pick = (e: MouseEvent, to: Picked) => {
    onPick(to, mouse.current && e.detail > 0);
    mouse.current = false;
  };
  return (
    <section
      className="createcard"
      aria-label="Places to start"
      onPointerDown={(e) => {
        mouse.current = e.pointerType === "mouse";
      }}
    >
      <div className="createcard-tiles">
        {STARTERS.map((one) => {
          const on = one === starter;
          return (
            <button
              key={one.label}
              type="button"
              className={`createcard-tile${on ? " is-picked" : ""}`}
              aria-pressed={on}
              onClick={(e) => pick(e, withStarter(picked, on ? null : one))}
            >
              {one.label}
            </button>
          );
        })}
      </div>
      {starter && (
        <div className="createcard-extras" role="group" aria-labelledby="createcard-with">
          <span id="createcard-with" className="createcard-with">
            With
          </span>
          {starter.extras.map((extra) => {
            const on = extras.includes(extra);
            return (
              <button
                key={extra}
                type="button"
                className={`createcard-extra${on ? " is-picked" : ""}`}
                aria-pressed={on}
                onClick={(e) => pick(e, toggled(picked, extra))}
              >
                {extra}
              </button>
            );
          })}
        </div>
      )}
    </section>
  );
}
