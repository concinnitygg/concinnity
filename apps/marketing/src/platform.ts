export type Os = "unix" | "windows";

/** The install command's platform for a browser's user agent. */
export function osFromUserAgent(userAgent: string): Os {
  return /\bwin/i.test(userAgent) ? "windows" : "unix";
}
