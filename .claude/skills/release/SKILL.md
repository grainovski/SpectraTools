---
name: release
description: Freeze, tag, build, install, publish and clean a SpectraTools release, and refresh the Google Drive migration payload, through scripts/release.py. Use when the user says "freeze", "издай X.Y.Z", "release", "commit, push, publish and install", "make clean", "refresh the G Drive payload" or "make sure the project can continue on another computer or account".
---

# SpectraTools release

The whole ritual is `scripts/release.py`. Every stage prints a few summary
lines and keeps its full output in `%TEMP%\spectratools-release\<version>\`.
**Do not re-derive the procedure:** do not read
`project_versioning_and_releases.md` in full, do not read build logs unless
a stage failed, and then read only the tail of the log the failure names.

Run every stage as
`.venv/Scripts/python.exe scripts/release.py <stage> X.Y.Z` from the repo
root, on any computer (the assistant memory's folder follows from the
repository path).

Push, tag, publish and Drive changes only happen because the user asked for
a release in this conversation (standing rule: no GitHub or Drive without an
explicit ask).

## 1. Freeze (the only part that needs judgement)

1. `release.py bump X.Y.Z`: sets `installer.iss` and the Windows
   INSTALL.md examples.
2. `release.py count`: gives the number of tests collected.
3. Edit by hand, briefly:
   - `CHANGELOG.md`: `## [X.Y.Z] - YYYY-MM-DD`, a short summary paragraph
     ending `Tests: N (was M).`, then the Added/Changed/Fixed items.
   - `SETUP.md`: the tag range line (`v1.0.0` … `vX.Y.Z`, tag count + 1) and
     the "as of X.Y.Z" test counts.
4. `release.py test` only if code changed since the last full run (about 12
   min): run it in the background and wait for the notification; do not poll.
5. `release.py check X.Y.Z` must say OK.
6. Commit on the dev branch: `chore: freeze vX.Y.Z` plus the
   Co-Authored-By line.

## 2. Ship (mechanical: one command)

```
.venv/Scripts/python.exe scripts/release.py ship X.Y.Z --branch <dev-branch>
```

Run it in the background (it takes about 15–25 min) and wait for the
notification. It runs tag → build → install → stage → publish → prune →
clean → payload and stops at the first failure. The Windows install raises
a UAC prompt: tell the user once, before starting, that they need to
approve it.

If a stage fails, fix the cause and run **that stage and the ones after it**
one by one. Each stage can be re-run safely.

If the user asked only for part of the ritual, run only those stages:
- "make clean" → `clean`
- "refresh the Drive payload" or "continue on another computer or account"
  → `payload` (try `payload X.Y.Z --dry-run` first if unsure)

## 3. After

- `payload` lists older START-HERE prose that still names the previous
  commit. Leave it: the generated state block at the top overrides it.
  Fix it only if the user asks.
- `remember-notes.tar.gz` is never rebuilt automatically, because it merges
  several machines. If `payload` reports newer `.remember` files, mention it
  in one line.
- Record the release in memory in **two lines**: the version, the commit,
  "published, installed, payload refreshed". Do not add the narrative
  again.
- Report back to the user with the release URL, the test count and the
  three installs. Nothing else is needed.
