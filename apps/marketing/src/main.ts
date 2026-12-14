import { initCopyButtons } from "./copy";
import { selectInstallOs } from "./install";
import { initTerminal } from "./terminal/player";
import { initTopbar } from "./topbar";

const topbar = document.querySelector(".topbar");
if (topbar) {
  initTopbar(topbar, window);
}
selectInstallOs(document, navigator.userAgent);
initCopyButtons(document);
for (const terminal of document.querySelectorAll<HTMLElement>("[data-terminal]")) {
  initTerminal(terminal);
}
