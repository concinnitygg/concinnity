// The filter over the open application's assets in the sidebar.

import { useEffect, type RefObject } from "react";

export function AssetFilter({
  box,
  count,
  text,
  shown,
  onText,
  onTyping,
}: {
  box?: RefObject<HTMLInputElement | null>;
  count: number;
  text: string;
  shown: boolean;
  onText: (text: string) => void;
  // Told when the filter takes the cursor and when it loses it.
  onTyping: (typing: boolean) => void;
}) {
  // One put away with the cursor in it is told of no blur.
  useEffect(() => (shown ? () => onTyping(false) : undefined), [shown, onTyping]);

  return (
    <input
      ref={box}
      type="search"
      className="assets-search"
      aria-label="Filter assets"
      placeholder={`Filter ${count} ${count === 1 ? "asset" : "assets"}`}
      value={text}
      onChange={(e) => onText(e.target.value)}
      onFocus={() => onTyping(true)}
      onBlur={() => onTyping(false)}
    />
  );
}
