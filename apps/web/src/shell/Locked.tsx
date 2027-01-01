// A page without the server's token, or with one from an earlier start.

import logo from "../../../../assets/logo-small.svg";
import { codeRefused } from "../api/token";

export function Locked() {
  return (
    <div className="locked">
      <img src={logo} alt="" width={40} height={40} />
      <h1>Concinnity</h1>
      {codeRefused() && (
        <p>The link this page was opened with was already used or has expired.</p>
      )}
      <p>
        Concinnity has to open this page itself. Run <code>cn</code> in your project folder and it opens
        here, or open the address it prints.
      </p>
    </div>
  );
}
