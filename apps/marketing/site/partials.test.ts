import { describe, expect, it } from "vitest";
import { includePartials } from "./partials.ts";

describe("includePartials", () => {
  it("replaces a marker with the partial it names", () => {
    const html = includePartials("<body>\n    <!--include:footer-->\n  </body>");
    expect(html).toMatch(/^<body>\n {4}<footer class="footer">[^]*<\/footer>\n {2}<\/body>$/);
  });

  it("refuses a partial that does not exist and a marker it cannot read", () => {
    expect(() => includePartials("<!--include:missing-->")).toThrow(/missing\.html/);
    expect(() => includePartials("<!-- include:Footer -->")).toThrow(/include:Footer/);
  });
});
