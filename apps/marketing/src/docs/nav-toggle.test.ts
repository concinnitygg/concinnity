import { expect, test } from "vitest";

import { initNavToggle } from "./nav-toggle";

test("each click flips the panel open or shut", () => {
  let expanded = "false";
  let click = () => {};
  const toggle = {
    getAttribute: () => expanded,
    setAttribute: (_name: "aria-expanded", value: string) => {
      expanded = value;
    },
    addEventListener: (_type: "click", listener: () => void) => {
      click = listener;
    },
  };
  const classes = new Set<string>();
  const panel = {
    classList: {
      toggle: (token: string, force: boolean) => (force ? classes.add(token) : classes.delete(token)),
    },
  };
  initNavToggle(toggle, panel);

  click();
  expect(expanded).toBe("true");
  expect(classes.has("is-open")).toBe(true);

  click();
  expect(expanded).toBe("false");
  expect(classes.has("is-open")).toBe(false);
});
