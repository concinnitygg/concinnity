// A prompt sent for a new application leads to that one's page, once its plan
// names it, if the person is still on the page it was sent from. It is judged
// once, as the runs are read again on each connection, and kept in the tab until
// then, so a reload meanwhile leads there too.

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useRouter } from "../router";
import { isLive } from "../state/agent";
import { useFeed } from "../state/context";
import { appPath } from "../state/routes";
import { keepInTab, readTab } from "../state/tab";

const KEPT = "concinnity.sent";

export interface SentPrompt {
  run: string;
  // The id of the folder it was sent in, and the page it was sent from.
  folder: string;
  from: string;
}

// `open` is the id of the open folder, and `shown` that of the run going on for
// a new application that the page shows, or null: it leads on as one sent here
// does. While `covered`, as by the settings, the page waits. Returns what to
// call with each prompt sent.
export function useSentPrompt(
  open: string | null,
  shown: string | null,
  covered: boolean,
): (sent: SentPrompt) => void {
  const { path, navigate } = useRouter();
  const { state } = useFeed();
  const [sent, setSent] = useState(() => readTab(KEPT) as SentPrompt | null);
  if (open !== null && shown !== null && !covered && sent?.run !== shown) {
    setSent({ run: shown, folder: open, from: path });
  }
  const run = sent && state.runs[sent.run];
  const made = run?.app;
  // Nothing more comes of one that has led on, or that ended with no
  // application.
  const settled = made !== undefined || (run != null && !isLive(run.state));
  const led = useRef<string | null>(null);
  useEffect(() => keepInTab(KEPT, settled ? null : sent), [sent, settled]);
  // Before the page is drawn without the run it was showing.
  useLayoutEffect(() => {
    if (!sent || !made || covered || led.current === sent.run) return;
    led.current = sent.run;
    if (path === sent.from && open === sent.folder) navigate(appPath(sent.folder, made));
  }, [sent, made, covered, path, open, navigate]);
  return setSent;
}
