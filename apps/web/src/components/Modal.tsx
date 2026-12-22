// A dialog over the page, which shows dimmed behind it and takes no input until
// the dialog closes: by its button, Escape, or a click outside it. `className`
// sizes it for what it shows; without one it takes most of the page. A `bare`
// one has no button of its own, as what it shows closes it.

import { useLayoutEffect, useRef, type ReactNode } from "react";

export function Modal({
  title,
  className,
  bare = false,
  onClose,
  children,
}: {
  title: string;
  className?: string;
  bare?: boolean;
  onClose: () => void;
  children: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  // Whether the press a click ends began outside too, so dragging out of a
  // field to select its text closes nothing.
  const pressedOutside = useRef(false);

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
      onCancel={(e) => {
        e.preventDefault();
        // A field keeps what was typed in it as it is left, so leave it first.
        if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
        onClose();
      }}
      // The content covers the dialog, so only its backdrop is the dialog itself.
      onPointerDown={(e) => {
        pressedOutside.current = e.target === e.currentTarget;
      }}
      onClick={(e) => {
        if (pressedOutside.current && e.target === e.currentTarget) onClose();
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
