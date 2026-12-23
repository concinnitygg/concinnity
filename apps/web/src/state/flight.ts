// A prompt on its way from the bar it was sent in to the head of its run,
// which takes it over as it is first drawn. One at a time, as one is sent at a
// time.

export interface Flight {
  text: string;
  // Where its words were in the window.
  left: number;
  top: number;
}

// How long a run may take to show before it no longer reads as the same move.
const LONGEST_MS = 10_000;

let going: { flight: Flight; at: number } | null = null;

// `flight` sets off, as its prompt is sent, or none does, as it was refused.
export function launch(flight: Flight | null, now = Date.now()) {
  going = flight && { flight, at: now };
}

// The flight of the prompt `text`, which ends with this, or null when it did
// not come from a bar just now.
export function land(text: string, now = Date.now()): Flight | null {
  if (!going || going.flight.text !== text) return null;
  const { flight, at } = going;
  going = null;
  return now - at <= LONGEST_MS ? flight : null;
}
