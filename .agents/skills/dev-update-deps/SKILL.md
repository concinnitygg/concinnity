---
name: dev-update-deps
description: >
  Update the Concinnity workspace's crate dependencies: take the compatible
  updates in Cargo.lock without adding a second copy of any crate, hold back
  releases too new to trust, recheck the ignored advisories, and list the
  breaking upgrades left over. Use when asked to update, upgrade or bump crate
  dependencies. Not for a tool `cn vendor` downloads (see dev-vendor-dep).
---

# Update crate dependencies

`cargo update` alone is not the job. It takes every newest release, and it
will add second copies of crates the tree already has. Nothing in CI stops
that: `deny.toml` only warns about duplicate versions.

Two rules decide which version of each crate to take:

- **One copy.** An update must not add a version of a crate beside one the
  tree already uses. Take the newest version that shares the existing copy.
- **A week old.** Skip a release published less than seven days ago, to the
  hour, unless it fixes an advisory. A hijacked release is usually caught and
  yanked within days.

## 1. Record the starting point

```sh
cargo deny check bans 2>&1 | grep 'duplicate entries' | sort > "${TMPDIR:-/tmp}/before.txt"
cp Cargo.lock "${TMPDIR:-/tmp}/Cargo.lock.before"
```

Any directory outside the repository will do.

## 2. Take the compatible updates

```sh
cargo update --verbose
```

The output names what moved and every crate it added. A line that ends in
`(available: <version>)`, whether it starts with `Unchanged` or `Updating`,
is a direct dependency with a breaking upgrade. Keep those lines for step 6.

## 3. Remove the new duplicates

Run the `cargo deny` line from step 1 again and compare. Every crate in the
`Adding` lines of step 2 is a suspect too. For each new copy, find who asks
for it and who keeps the old one:

```sh
cargo tree -i <crate>@<new version> --workspace --target all --depth 1
cargo tree -i <crate>@<old version> --workspace --target all --depth 1
```

`--target all` matters: many duplicates exist only on Windows or Linux. Then
it is one of two cases:

- **An updated crate now requires the new copy.** Even a patch release can
  raise its own dependencies. Put that crate back, on the newest version that
  still uses the shared copy, which may be the version it started on:
  `cargo update <crate> --precise <version>`.
- **A crate accepts a range**, such as `>=0.59, <0.102`, and Cargo resolved
  it to the newest. Once nothing requires the new copy, move the range back
  onto the shared one:
  `cargo update <crate>@<new version> --precise <shared version>`.

Fix the first case before the second. Stop when the list matches `before.txt`.
A duplicate that was already there is not this change's to fix, but drop one
when an update makes that possible.

If a root manifest entry explains its version in a comment, the comment is a
hold someone already found. Keep it unless its reason is gone.

## 4. Hold back the releases under a week old

List what changed against `Cargo.lock.before`, and look up when each new
version was published. Compare the whole timestamp with the time now, not
the date:

```sh
curl -s https://crates.io/api/v1/crates/<crate>/<version> | jq -r .version.created_at
```

Put each one that is too new back with `--precise`, on the newest version
that is old enough. Two things get in the way:

- A hold fails when another updated crate requires the version being
  removed. Hold that crate first, then retry.
- Some crates pin each other with `=` (the wasm-bindgen family does). They
  move or stay as a group: name the one the others pin first, with its
  version, and the rest after it in the same command, as in
  `cargo update <crate> --precise <version> <crate> <crate>`.

A crate that is new to the tree gets a closer look whatever its age: who
publishes it, what its build script does, and whether the crate that pulled
it in needs it. Prefer holding the update that brought it.

## 5. Recheck the exceptions

For each advisory in the `ignore` list of `deny.toml`, remove the entry and
run `cargo deny check advisories`. If it passes, the entry stays out. If the
advisory still fires, restore the entry and check that its comment is still
true. Do the same for a license `exceptions` entry whose crate has left the
tree. Then run the whole of `cargo deny check`.

## 6. Split the work

- The compatible updates are one PR. It normally changes `Cargo.lock` alone;
  raise a version in the root `Cargo.toml` only when the code needs the newer
  release.
- Each breaking upgrade that needs code changes is its own PR. Do not start
  one unasked: list it, with what it would take and whether it adds or removes
  a duplicate.

A hold lives only in `Cargo.lock`, so the next `cargo update` undoes it. Do
not pin it in a manifest with `=`; a published crate would pass that pin on to
everyone who depends on it.

## 7. Report and ship

Ship with dev-ship. In the PR body, after the summary, list what was held back
and why, one line each: the crate, the version it stays on, and the duplicate
or the publish date that holds it. The next update starts from that list.

## Never

Add an advisory to `ignore`, or a license to `allow`, to get an update
through without saying so in the PR. Take a release that is days old because
it is the newest.
