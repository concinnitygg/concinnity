// An application's picture, a PNG in base64. Without one, what holds it keeps
// its plain art.

export function Picture({ shot }: { shot: string | undefined }) {
  return shot ? <img src={`data:image/png;base64,${shot}`} alt="" /> : null;
}
