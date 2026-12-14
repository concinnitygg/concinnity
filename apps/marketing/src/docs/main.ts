import { initTopbar } from "../topbar";
import { initCopyPage } from "./copy-page";
import { initNavToggle } from "./nav-toggle";

const topbar = document.querySelector(".topbar");
if (topbar) {
  initTopbar(topbar, window);
}
const toggle = document.querySelector<HTMLButtonElement>(".docs-nav-toggle");
const nav = document.getElementById(toggle?.getAttribute("aria-controls") ?? "");
if (toggle && nav) {
  initNavToggle(toggle, nav);
}
// Bring the page shown into view in a sidebar that scrolls.
const current = nav?.querySelector<HTMLElement>('[aria-current="page"]');
if (nav && current) {
  nav.scrollTop = current.offsetTop - nav.clientHeight / 2;
}
initCopyPage(document);
