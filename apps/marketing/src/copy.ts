const COPIED_MS = 1600;

/** Makes each `[data-copy]` button copy the text of the element it names. */
export function initCopyButtons(root: Document): void {
  for (const button of root.querySelectorAll<HTMLButtonElement>("button[data-copy]")) {
    const source = root.getElementById(button.dataset.copy ?? "");
    if (source) {
      button.addEventListener("click", () => void copy(button, source));
    }
  }
}

async function copy(button: HTMLButtonElement, source: HTMLElement): Promise<void> {
  try {
    await navigator.clipboard.writeText(source.textContent.trim());
  } catch {
    // No clipboard access: leave the command selected to copy by hand.
    getSelection()?.selectAllChildren(source);
    return;
  }
  flashCopied(button);
}

/** Shows "Copied" on `button`'s `.copy-label` for a moment. */
export function flashCopied(button: HTMLButtonElement): void {
  const label = button.querySelector<HTMLElement>(".copy-label");
  if (!label || button.dataset.copied !== undefined) {
    return;
  }
  const idle = label.textContent;
  button.dataset.copied = "";
  label.textContent = "Copied";
  setTimeout(() => {
    delete button.dataset.copied;
    label.textContent = idle;
  }, COPIED_MS);
}
