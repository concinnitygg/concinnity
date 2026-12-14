# concinnity.gg

The public site at <https://concinnity.gg>: the home page and a download page,
built as static files with Vite.

```sh
npm install
npm run dev
npm run check
npm run build
```

The build writes `dist/`, with `scripts/install.sh` and `scripts/install.ps1`
copied to its root so the install commands on the page resolve.

## Deployment

Cloudflare builds this folder from the repository and deploys it as the
Worker `wrangler.toml` names, serving `dist/` as static assets. The Worker's
build settings in the Cloudflare dashboard:

| Setting           | Value                                   |
| ----------------- | --------------------------------------- |
| Root directory    | `apps/marketing`                        |
| Build command     | `npm ci && npm run build`               |
| Deploy command    | `npx wrangler deploy`                   |
| Preview command   | `npx wrangler preview`                  |
| Build watch paths | `apps/marketing/*`, `scripts/install.*` |

The deploy command runs the `wrangler` pinned in `package.json`.

To preview a build as Cloudflare serves it, with the headers in
`public/_headers` applied:

```sh
npm run build
npx wrangler dev
```
