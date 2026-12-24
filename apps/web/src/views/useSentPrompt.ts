// A prompt sent for a new application leads to that one's page, once its run
// says which it is, if the person is still on the page it was sent from. It is
// judged once, as the runs are read again on each connection.

import { useEffect, useRef, useState } from "react";
import { useRouter } from "../router";
import { useFeed } from "../state/context";
import { appPath } from "../state/routes";

export interface SentPrompt {
  run: string;
  // The id of the folder it was sent in, and the page it was sent from.
  folder: string;
  from: string;
}

// `open` is the id of the open folder. While `covered`, as by the settings, the
// page waits. Returns what to call with each prompt sent.
export function useSentPrompt(open: string | null, covered: boolean): (sent: SentPrompt) => void {
  const { path, navigate } = useRouter();
  const { state } = useFeed();
  const [sent, setSent] = useState<SentPrompt | null>(null);
  const made = sent && state.runs[sent.run]?.app;
  const led = useRef<string | null>(null);
  useEffect(() => {
    if (!sent || !made || covered || led.current === sent.run) return;
    led.current = sent.run;
    if (path === sent.from && open === sent.folder) navigate(appPath(sent.folder, made));
  }, [sent, made, covered, path, open, navigate]);
  return setSent;
}
