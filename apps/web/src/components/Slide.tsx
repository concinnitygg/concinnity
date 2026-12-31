// What slides open and closed under a button. Closed, it is out of the
// keyboard's reach from the start of the slide.

import type { ReactNode } from "react";

export function Slide({ id, open, children }: { id?: string; open: boolean; children: ReactNode }) {
  return (
    <div id={id} className={`slide${open ? " is-open" : ""}`} inert={!open}>
      <div className="slide-in">{children}</div>
    </div>
  );
}
