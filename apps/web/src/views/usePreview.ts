// The demo's preview image as `demo/preview` gives it, read once the server
// answers.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import { previewSrc, type PreviewReply } from "./play";

export function useDemoPreview(live: boolean): string | null {
  const [src, setSrc] = useState<string | null>(null);

  useEffect(() => {
    if (!live || src) return;
    let current = true;
    rpc<PreviewReply>("demo/preview").then(
      (reply) => {
        if (current) setSrc(previewSrc(reply));
      },
      // The card keeps its plain art; the next connection asks again.
      () => {},
    );
    return () => {
      current = false;
    };
  }, [live, src]);

  return src;
}
