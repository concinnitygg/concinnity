import { expect, test } from "vitest";

import { initTopbar } from "./topbar";

function fakes(scrollY: number) {
  const classes = new Set<string>();
  const bar = {
    classList: {
      toggle(token: string, force: boolean) {
        if (force) {
          classes.add(token);
        } else {
          classes.delete(token);
        }
      },
    },
  };
  const listeners: (() => void)[] = [];
  const view = {
    scrollY,
    addEventListener(_type: "scroll", listener: () => void) {
      listeners.push(listener);
    },
  };
  const scrollTo = (y: number) => {
    view.scrollY = y;
    listeners.forEach((listener) => listener());
  };
  return { bar, view, classes, scrollTo };
}

test("a page at the top leaves the bar clear", () => {
  const { bar, view, classes } = fakes(0);
  initTopbar(bar, view);
  expect(classes.has("is-scrolled")).toBe(false);
});

test("a page loaded part way down shows the bar at once", () => {
  const { bar, view, classes } = fakes(480);
  initTopbar(bar, view);
  expect(classes.has("is-scrolled")).toBe(true);
});

test("the bar follows scrolling down and back to the top", () => {
  const { bar, view, classes, scrollTo } = fakes(0);
  initTopbar(bar, view);
  scrollTo(12);
  expect(classes.has("is-scrolled")).toBe(true);
  scrollTo(0);
  expect(classes.has("is-scrolled")).toBe(false);
});
