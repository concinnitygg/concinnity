// Reads the page makes itself of what the feed also reports, marked with the
// number of the last session, config or projects event before each.

import type { Patch } from "./feed";

// How many times a read is made again when such an event comes during it.
export const REREADS = 3;

// `read`'s patch and the number `seq` gave before it. A `rereadable` read
// changes nothing, so it is made again while such an event comes during it,
// since it may be newer than that event.
export async function readKnown(
  read: () => Promise<Patch>,
  seq: () => Promise<number>,
  rereadable: boolean,
): Promise<{ rev: number; patch: Patch }> {
  for (let reads = 1; ; reads++) {
    const rev = await seq();
    const patch = await read();
    const again = rereadable && reads <= REREADS && (await seq()) !== rev;
    if (!again) return { rev, patch };
  }
}
