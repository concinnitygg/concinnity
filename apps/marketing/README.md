# concinnity.gg

The public site at <https://concinnity.gg>: the home page, a download page and
the docs, built as static files with Vite. From the repository root:

```sh
pnpm install
pnpm --filter ./apps/marketing run dev
pnpm --filter ./apps/marketing run check
pnpm --filter ./apps/marketing run build
```

The build writes `dist/`. At its root go `scripts/install.sh` and
`scripts/install.ps1`, so the install commands on the page resolve, and
`assets/logo-small.svg` as `favicon.svg`.

The footer, top bar and icons the pages share are in `site/partials/`. A page
places one with `<!--include:name-->`, which the build replaces with the file's
markup.

The docs under `/docs` are built from the repository's `docs/user/` folder,
which `site/docs/pages.ts` names. Every markdown file in it is published: each
page as HTML in `docs-page.html`, beside its markdown at the same address with
`.md` added. The rest of `docs/` is never published. The dev server renders
the pages on request.

## Deployment

The Release workflow builds this site and deploys it to Cloudflare as the
Worker `wrangler.toml` names, serving `dist/` as static assets, once a stable
`v*` tag's crates are published. The site and its docs therefore match the
latest release rather than `main`. The deploy runs the `wrangler` pinned in
`apps/marketing/package.json` with the repository secrets
`CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`. The token is a custom
Cloudflare API token with only the Account permission Workers Scripts: Edit,
scoped to the one account.

To deploy by hand, from the repository root:

```sh
pnpm --filter ./apps/marketing run build
pnpm --dir apps/marketing exec wrangler deploy
```

To preview a build as Cloudflare serves it, with the headers in
`public/_headers` applied, from the repository root:

```sh
pnpm --filter ./apps/marketing run build
pnpm --dir apps/marketing exec wrangler dev
```
