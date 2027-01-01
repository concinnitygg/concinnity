// How much of a task is done, as a bar `width` wide, or one that sweeps when it
// cannot say. `className` places it.

export function ProgressBar({ width, className }: { width: string | null; className: string }) {
  return (
    <div className={className} aria-hidden="true">
      <div className={width ? "progress-fill" : "progress-fill is-unknown"} style={width ? { width } : undefined} />
    </div>
  );
}
