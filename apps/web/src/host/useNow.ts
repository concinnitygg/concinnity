// The time, in milliseconds since the epoch, told again every second.

import { useEffect, useState } from "react";

export function useNow(): number | null {
  const [now, setNow] = useState<number | null>(null);

  useEffect(() => {
    const tell = () => setNow(Date.now());
    const first = window.setTimeout(tell, 0);
    const timer = window.setInterval(tell, 1000);
    return () => {
      window.clearTimeout(first);
      window.clearInterval(timer);
    };
  }, []);

  return now;
}
