import { osFromUserAgent } from "./platform";

/** Preselects the install command for the visitor's platform. */
export function selectInstallOs(root: ParentNode, userAgent: string): void {
  const os = osFromUserAgent(userAgent);
  const choice = root.querySelector<HTMLInputElement>(`input[name="os"][value="${os}"]`);
  if (choice) {
    choice.checked = true;
  }
}
