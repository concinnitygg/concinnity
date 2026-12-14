interface Toggle {
  getAttribute(name: "aria-expanded"): string | null;
  setAttribute(name: "aria-expanded", value: string): void;
  addEventListener(type: "click", listener: () => void): void;
}

interface Panel {
  classList: { toggle(token: string, force: boolean): unknown };
}

/** Makes `toggle` show and hide `panel`, marking it `is-open` while shown. */
export function initNavToggle(toggle: Toggle, panel: Panel): void {
  toggle.addEventListener("click", () => {
    const open = toggle.getAttribute("aria-expanded") !== "true";
    toggle.setAttribute("aria-expanded", String(open));
    panel.classList.toggle("is-open", open);
  });
}
