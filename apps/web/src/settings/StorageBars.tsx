// The disk, with Concinnity's share of it, and that share by kind.

import { diskLine, partsOf, share, type Part, type Usage } from "../state/storage";
import { fmtBytes } from "../utils";

export function StorageBars({ usage }: { usage: Usage }) {
  const parts = partsOf(usage);
  const { disk } = usage;
  const others = disk ? Math.max(0, disk.total - disk.free - usage.bytes) : 0;
  return (
    <div className="storage-bars">
      <p className="storage-line">{diskLine(usage)}</p>
      {disk && (
        <div
          className="storage-bar"
          role="img"
          aria-label={`${fmtBytes(disk.total - disk.free)} of ${fmtBytes(disk.total)} used`}
        >
          <span className="storage-part is-ours" style={{ width: `${share(usage.bytes, disk.total)}%` }} title={`Concinnity: ${fmtBytes(usage.bytes)}`} />
          <span className="storage-part is-others" style={{ width: `${share(others, disk.total)}%` }} title={`Everything else: ${fmtBytes(others)}`} />
        </div>
      )}
      {disk && (
        <ul className="storage-legend">
          <Key className="is-ours" label="Concinnity" bytes={usage.bytes} />
          <Key className="is-others" label="Everything else" bytes={others} />
          <Key className="is-free" label="Free" bytes={disk.free} />
        </ul>
      )}
      <p className="storage-line">
        What Concinnity keeps, in <code>{usage.folder}</code>
      </p>
      <div className="storage-bar" role="img" aria-label="What Concinnity keeps, by kind">
        {parts.map((part) => (
          <span
            key={part.id}
            className={`storage-part is-${part.id}`}
            style={{ width: `${share(part.bytes, usage.bytes)}%` }}
            title={`${part.label}: ${fmtBytes(part.bytes)}`}
          />
        ))}
      </div>
      <ul className="storage-legend">
        {parts.map((part: Part) => (
          <Key key={part.id} className={`is-${part.id}`} label={part.label} bytes={part.bytes} />
        ))}
      </ul>
      {usage.versions.length > 0 && (
        <p className="muted storage-versions">
          Installed versions:{" "}
          {usage.versions.map(({ name, bytes, running }) => `${name}${running ? " (running)" : ""}, ${fmtBytes(bytes)}`).join("; ")}
          . An update removes the ones no longer used.
        </p>
      )}
    </div>
  );
}

function Key({ className, label, bytes }: { className: string; label: string; bytes: number }) {
  return (
    <li>
      <span className={`storage-swatch ${className}`} aria-hidden="true" />
      {label}
      <span className="muted">{fmtBytes(bytes)}</span>
    </li>
  );
}
