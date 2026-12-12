// Server-Sent Events framing: an event is its `data` lines, ended by a blank
// line. Comment lines (`:`) only keep the connection alive.

export class SseParser {
  private buffer = "";
  private data: string[] = [];

  // The events `chunk` completes, each its data.
  push(chunk: string): string[] {
    this.buffer += chunk;
    const events: string[] = [];
    let end = this.buffer.indexOf("\n");
    while (end !== -1) {
      const line = this.buffer.slice(0, end).replace(/\r$/, "");
      this.buffer = this.buffer.slice(end + 1);
      if (line === "") {
        if (this.data.length > 0) {
          events.push(this.data.join("\n"));
          this.data = [];
        }
      } else if (line.startsWith("data:")) {
        this.data.push(line.slice(5).replace(/^ /, ""));
      }
      end = this.buffer.indexOf("\n");
    }
    return events;
  }
}
