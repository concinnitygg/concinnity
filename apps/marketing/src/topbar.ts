interface Bar {
  classList: { toggle(token: string, force: boolean): unknown };
}

interface View {
  readonly scrollY: number;
  addEventListener(type: "scroll", listener: () => void, options: AddEventListenerOptions): void;
}

/** Marks the top bar `is-scrolled` whenever the page is scrolled away from the top. */
export function initTopbar(bar: Bar, view: View): void {
  const update = () => bar.classList.toggle("is-scrolled", view.scrollY > 0);
  update();
  view.addEventListener("scroll", update, { passive: true });
}
