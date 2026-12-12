// Copies the page's markdown to the clipboard.

import { useState } from "react";

type Status = "idle" | "copied" | "error";

export function CopyPageButton({ markdown }: { markdown: string }) {
  const [status, setStatus] = useState<Status>("idle");

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(markdown);
      setStatus("copied");
    } catch {
      setStatus("error");
    }
    window.setTimeout(() => setStatus("idle"), 2000);
  };

  const label = status === "copied" ? "Copied" : status === "error" ? "Failed" : "Copy";

  return (
    <button
      className={"doc-copy-btn" + (status !== "idle" ? ` is-${status}` : "")}
      onClick={copy}
      aria-label="Copy this page as Markdown"
    >
      {label}
    </button>
  );
}
