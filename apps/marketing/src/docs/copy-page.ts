import { flashCopied } from "../copy";

/** A clipboard that takes text still being fetched. */
export interface PageClipboard {
  write(text: Promise<string>): Promise<void>;
}

/** Makes each `[data-copy-page]` button copy the markdown at the address it names. */
export function initCopyPage(root: Document): void {
  for (const button of root.querySelectorAll<HTMLButtonElement>("button[data-copy-page]")) {
    const url = button.dataset.copyPage ?? "";
    button.addEventListener("click", () => {
      void copyPage(url, loadText, browserClipboard).then((copied) => {
        if (copied) flashCopied(button);
      });
    });
  }
}

/** Copies the text at `url`, and whether it was copied. */
export async function copyPage(
  url: string,
  load: (url: string) => Promise<string>,
  clipboard: PageClipboard,
): Promise<boolean> {
  try {
    await clipboard.write(load(url));
    return true;
  } catch {
    return false;
  }
}

async function loadText(url: string): Promise<string> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`${url}: ${response.status}`);
  }
  return response.text();
}

// Hands the clipboard the pending text inside the click, which Safari needs to
// allow the write.
const browserClipboard: PageClipboard = {
  write: (text) =>
    navigator.clipboard.write([
      new ClipboardItem({ "text/plain": text.then((t) => new Blob([t], { type: "text/plain" })) }),
    ]),
};
