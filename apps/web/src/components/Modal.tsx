// A dialog over the page, which shows dimmed behind it and takes no input until
// the dialog closes: by its button, Escape, or a click outside it. `className`
// sizes it for what it shows; without one it takes most of the page. A `bare`
// one has no button of its own, as what it shows closes it. A `sticky` one is
// closed by what it shows alone: Escape and a click outside do nothing, so it
// is not lost by accident.

import { useLayoutEffect, useRef, type ReactNode } from "react";

export function Modal({
  title,
  className,
  bare = false,
  sticky = false,
  onClose,
  children,
}: {
  title: string;
  className?: string;
  bare?: boolean;
  sticky?: boolean;
  onClose: () => void;
  children: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  // Whether the press a click ends began outside too, so dragging out of a
  // field to select its text closes nothing.
  const pressedOutside = useRef(false);
  // What in it last had the focus, which a sticky one shown again gives back.
  const focused = useRef<HTMLElement | null>(null);

  // Closed before it leaves the page, which hands focus back to what opened it.
  useLayoutEffect(() => {
    const shown = dialog.current;
    shown?.showModal();
    return () => shown?.close();
  }, []);

  return (
    <dialog
      ref={dialog}
      className={className ? `modal ${className}` : "modal"}
      aria-label={title}
      // Escape asks a sticky one for nothing. A browser may close a dialog on
      // a second Escape whatever its `cancel` says, so one closed that way is
      // shown again, with the focus where it was and not on its first button.
      onKeyDown={(e) => {
        if (sticky && e.key === "Escape") e.preventDefault();
      }}
      onFocus={(e) => {
        focused.current = e.target;
      }}
      onClose={(e) => {
        const shown = e.currentTarget;
        if (!sticky || !shown.isConnected || shown.open) return;
        // Showing it moves the focus, so what had it is read first.
        const had = focused.current;
        shown.showModal();
        if (had?.isConnected) had.focus();
      }}
      onCancel={(e) => {
        e.preventDefault();
        if (sticky) return;
        // A field keeps what was typed in it as it is left, so leave it first.
        if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
        onClose();
      }}
      // The content covers the dialog, so only its backdrop is the dialog itself.
      onPointerDown={(e) => {
        pressedOutside.current = e.target === e.currentTarget;
      }}
      onClick={(e) => {
        if (!sticky && pressedOutside.current && e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-content">
        {!bare && (
          <button type="button" className="modal-close" aria-label="Close" onClick={onClose}>
            <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
              <path d="M2 2l10 10M12 2L2 12" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
            </svg>
          </button>
        )}
        {children}
      </div>
    </dialog>
  );
}
