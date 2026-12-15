# concinnity.gg

The public site at <https://concinnity.gg>: the home page, a download page and
the docs, built as static files with Vite. From the repository root:

```sh
npm install
npm run dev -w apps/marketing
npm run check -w apps/marketing
npm run build -w apps/marketing
```

The build writes `dist/`, with `scripts/install.sh` and `scripts/install.ps1`
copied to its root so the install commands on the page resolve.

The docs under `/docs` are built from the repository's `docs/` folder: each
page as HTML in `docs-page.html`, beside its markdown at the same address with
`.md` added. `site/docs/pages.ts` names the files published. The dev server
renders them on request.

## Deployment

Cloudflare builds this site from the repository root and deploys it as the
Worker `wrangler.toml` names, serving `dist/` as static assets. The Worker's
build settings in the Cloudflare dashboard:

| Setting           | Value                                                                                  |
| ----------------- | -------------------------------------------------------------------------------------- |
| Root directory    | `/`                                                                                    |
| Build command     | `npm ci && npm run build -w apps/marketing`                                            |
| Deploy command    | `npx wrangler deploy -c apps/marketing/wrangler.toml`                                  |
| Preview command   | `npx wrangler preview -c apps/marketing/wrangler.toml`                                 |
| Build watch paths | `apps/marketing/*`, `package.json`, `package-lock.json`, `scripts/install.*`, `docs/*` |

The deploy command runs the `wrangler` pinned in `apps/marketing/package.json`.

To preview a build as Cloudflare serves it, with the headers in
`public/_headers` applied, from the repository root:

```sh
npm run build -w apps/marketing
npx wrangler dev -c apps/marketing/wrangler.toml
```
