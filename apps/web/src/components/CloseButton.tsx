// The button that closes a dialog or puts a notice away: an X, named for
// screen readers and in its tooltip.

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
  const size = small ? 10 : 14;
  return (
    <button type="button" className={`close-button ${className}`} aria-label={label} title={label} onClick={onClick}>
      <svg width={size} height={size} viewBox="0 0 14 14" aria-hidden="true">
        <path d="M2 2l10 10M12 2L2 12" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
      </svg>
    </button>
  );
}
