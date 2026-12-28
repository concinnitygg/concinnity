import { initCopyButtons } from "./copy";
import { selectInstallOs } from "./install";
import { initTopbar } from "./topbar";

const topbar = document.querySelector(".topbar");
if (topbar) {
  initTopbar(topbar, window);
}
selectInstallOs(document, navigator.userAgent);
initCopyButtons(document);
