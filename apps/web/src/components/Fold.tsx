// A line that opens to a list under it.

import { useState, type ReactNode } from "react";
import { isKept, keep } from "../state/kept";
import { Caret } from "./Caret";

export function Fold({
  name,
  kept,
  label,
  children,
}: {
  // Its key among the things that move (`useMoves`).
  name: string;
  // Where it is kept that it is open, for one that stays so from one prompt to
  // the next.
  kept?: string;
  label: string;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(() => kept !== undefined && isKept(kept));
  const toggle = () => {
    setOpen(!open);
    if (kept !== undefined) keep(kept, !open);
  };
  return (
    <div className="fold" data-k={name}>
      <button type="button" className="fold-line" aria-expanded={open} onClick={toggle}>
        {label}
        <Caret />
      </button>
      {open && children}
    </div>
  );
}
