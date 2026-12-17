// One file sent to the server's `/upload`, which writes it into a project and
// adds it to the application. The browser streams the file as the body.

import { authorization } from "./client";

export interface Uploaded {
  ok: boolean;
  // What the add changed, a line each, or why it failed.
  lines: string[];
  // Whether a file of its name is already there.
  clash: boolean;
  // Whether the server was busy with another upload or a prompt, so the file
  // may be sent again later.
  busy: boolean;
}

export async function upload(folder: string, file: File, replace: boolean): Promise<Uploaded> {
  const response = await fetch("/upload", {
    method: "POST",
    headers: {
      ...authorization(),
      "Content-Type": "application/octet-stream",
      // Header values carry ASCII alone, so the names go percent-encoded.
      "Concinnity-Folder": encodeURIComponent(folder),
      "Concinnity-File": encodeURIComponent(file.name),
      ...(replace ? { "Concinnity-Replace": "1" } : {}),
    },
    body: file,
  });
  const answer = (await response.json().catch(() => ({}))) as {
    report?: string[];
    error?: string;
    clash?: boolean;
  };
  if (response.ok) return { ok: true, lines: answer.report ?? [], clash: false, busy: false };
  const clash = answer.clash === true;
  return {
    ok: false,
    lines: [answer.error ?? `the server answered ${response.status}`],
    clash,
    busy: response.status === 409 && !clash,
  };
}
