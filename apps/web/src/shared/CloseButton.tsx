// The button that closes a dialog or puts a notice away: an X, named for
// screen readers and in its tooltip.

import { CrossIcon } from "./icons";

export function CloseButton({
  label = "Close",
  className,
  small = false,
  onClick,
}: {
  label?: string;
  className: string;
  // A smaller X, for a line of text.
  small?: boolean;
  onClick: () => void;
}) {
  return (
    <button type="button" className={`close-button ${className}`} aria-label={label} title={label} onClick={onClick}>
      <CrossIcon size={small ? 10 : 14} />
    </button>
  );
}
