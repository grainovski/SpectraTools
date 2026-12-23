"""SpectraTools release ritual as one script.

Every stage writes its full output to a log file and prints only a short
summary, so the assistant (or you) reads a few lines instead of thousands.

Stages, in the order a release runs them:

  check   VERSION             preflight: versions, CHANGELOG, git, gh, WSL
  bump    VERSION             set installer.iss AppVersion and the Windows INSTALL.md examples
  test                        full pytest run (about 12 min); prints passed/failed counts
  count                       pytest --collect-only; prints the number of tests
  tag     VERSION [--branch B] commit must already be done; ff-merge B into master, annotated tag
  build   VERSION             Windows installer + RPM (AlmaLinux-8) in parallel, then DEB (Ubuntu-24.04)
  install VERSION             Windows (all users, UAC prompt), AlmaLinux-10 (rpm), Ubuntu-24.04 (deb)
  stage   VERSION             releases/vX.Y.Z with the 6 assets + SHA256SUMS.txt
  publish VERSION             push master + tag, gh release create --latest, download back and verify
  prune   [--keep 2]          old releases/ folders to the Recycle Bin, merged *-dev branches deleted
  clean   VERSION             build/, dist/, outputs, caches, build_info.py, WSL build dirs
  payload VERSION             refresh the Google Drive migration payload (memory archive, manifest, sums)
  ship    VERSION [--branch B] tag build install stage publish prune clean payload, stopping at the first failure

Exit code 0 = stage OK, 1 = stage failed (the summary says where to look).
Run from anywhere:  .venv/Scripts/python.exe scripts/release.py <stage> ...
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PAYLOAD = Path(os.environ.get("SPECTRATOOLS_PAYLOAD", r"G:\My Drive\spectratools-move"))


def memory_dir(repo: Path, home: Path) -> Path:
    """Where Claude Code keeps this checkout's memory: a folder named after
    the repository path, every character but letters and digits as '-'."""
    return home / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(repo)) / "memory"


MEMORY = memory_dir(REPO, Path.home())
LOGROOT = Path(tempfile.gettempdir()) / "spectratools-release"
WIN_OUT = REPO / "packaging" / "windows" / "output"
LIN_OUT = REPO / "packaging" / "linux" / "output"
RPM_BUILD_DISTRO, DEB_DISTRO, RPM_INSTALL_DISTRO = "AlmaLinux-8", "Ubuntu-24.04", "AlmaLinux-10"
GH_REPO = "grainovski/SpectraTools"
VENV_PY = REPO / ".venv" / "Scripts" / "python.exe"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------- helpers
class Fail(Exception):
    pass


def say(msg: str) -> None:
    print(msg, flush=True)


def logdir(version: str | None) -> Path:
    d = LOGROOT / (version or "misc")
    d.mkdir(parents=True, exist_ok=True)
    return d


def run(cmd, log: Path | None = None, cwd: Path = REPO, check: bool = True, env=None, timeout=None) -> str:
    """Run a command; full output to `log` (appended), return it as text."""
    e = dict(os.environ, MSYS_NO_PATHCONV="1", **(env or {}))
    p = subprocess.run(cmd, cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       timeout=timeout, shell=isinstance(cmd, str))
    out = p.stdout.decode("utf-8", "replace").replace("\x00", "")
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n$ {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}\n{out}\n[exit {p.returncode}]\n")
    if check and p.returncode != 0:
        tail = "\n".join(out.strip().splitlines()[-8:])
        raise Fail(f"command failed (exit {p.returncode}): {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}\n{tail}"
                   + (f"\nfull log: {log}" if log else ""))
    return out


def git(*args, log=None, check=True) -> str:
    return run(["git", *args], log=log, check=check).strip()


def wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return "/mnt/" + s[0].lower() + s[2:]


def wsl(distro: str, script: str, log: Path, check=True, timeout=None) -> str:
    return run(["wsl.exe", "-d", distro, "-u", "root", "--", "bash", "-lc", script], log=log, check=check, timeout=timeout)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assets(v: str) -> dict[str, Path]:
    """release asset name -> build output it comes from"""
    return {
        f"SpectraTools-v{v}-Setup.exe": WIN_OUT / "SpectraToolsSetup.exe",
        f"spectratools-{v}-1.x86_64.rpm": LIN_OUT / f"spectratools-{v}-1.x86_64.rpm",
        f"spectratools_{v}_amd64.deb": LIN_OUT / f"spectratools_{v}_amd64.deb",
        "CHANGELOG.md": REPO / "CHANGELOG.md",
        "INSTALL-Linux.md": REPO / "packaging" / "linux" / "INSTALL.md",
        "INSTALL-Windows.md": REPO / "packaging" / "windows" / "INSTALL.md",
    }


def rd(p: Path) -> str:
    """Read text keeping the file's own line endings (CRLF stays CRLF on write-back)."""
    with open(p, encoding="utf-8", newline="") as f:
        return f.read()


def changelog_section(v: str) -> str:
    text = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(rf"^## \[{re.escape(v)}\][^\n]*\n(.*?)(?=^## \[|\Z)", text, re.S | re.M)
    if not m:
        raise Fail(f"CHANGELOG.md has no '## [{v}]' section")
    return m.group(1).strip()


def app_version() -> str:
    m = re.search(r'^#define\s+AppVersion\s+"([^"]+)"', (REPO / "packaging/windows/installer.iss").read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else ""


def previous_tag(v: str) -> str:
    tags = git("tag", "--list", "v*", "--sort=-v:refname").splitlines()
    for t in tags:
        if t != f"v{v}":
            return t
    return ""


# ---------------------------------------------------------------- stages
def st_check(a) -> None:
    v, problems, notes = a.version, [], []
    if app_version() != v:
        problems.append(f"installer.iss AppVersion is {app_version()!r}, not {v!r} (run: bump {v})")
    try:
        sec = changelog_section(v)
        head = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
        dm = re.search(rf"^## \[{re.escape(v)}\] - (\d{{4}}-\d\d-\d\d)", head, re.M)
        if not dm:
            problems.append(f"CHANGELOG [{v}] has no ' - YYYY-MM-DD' date")
        tm = re.search(r"Tests: (\d+)", sec)
        notes.append(f"CHANGELOG [{v}] dated {dm.group(1) if dm else '?'}, Tests: {tm.group(1) if tm else 'MISSING'}")
        if not tm:
            problems.append(f"CHANGELOG [{v}] has no 'Tests: N' line")
    except Fail as e:
        problems.append(str(e))
    win_install = (REPO / "packaging/windows/INSTALL.md").read_text(encoding="utf-8")
    if f"v{v}-Setup.exe" not in win_install:
        problems.append(f"packaging/windows/INSTALL.md examples do not name v{v} (run: bump {v})")
    setup = (REPO / "SETUP.md").read_text(encoding="utf-8")
    if f"v{v}" not in setup:
        problems.append(f"SETUP.md does not mention v{v} (tag range line, test counts 'as of {v}')")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    dirty = [l for l in git("status", "--porcelain", "--untracked-files=no").splitlines() if l.strip()]
    notes.append(f"branch {branch}, {len(dirty)} uncommitted tracked change(s)")
    if git("tag", "--list", f"v{v}"):
        notes.append(f"tag v{v} already exists")
    for tool, cmd in (("gh auth", ["gh", "auth", "status"]),):
        if subprocess.run(cmd, capture_output=True).returncode != 0:
            problems.append(f"{tool} failed")
    distros = run(["wsl.exe", "-l", "-q"], check=False).split()
    for d in (RPM_BUILD_DISTRO, DEB_DISTRO, RPM_INSTALL_DISTRO):
        if d not in distros:
            problems.append(f"WSL distro {d} missing")
    for n in notes:
        say("  " + n)
    if problems:
        raise Fail("preflight problems:\n  - " + "\n  - ".join(problems))
    say(f"check {v}: OK")


def st_bump(a) -> None:
    v = a.version
    iss = REPO / "packaging/windows/installer.iss"
    s = rd(iss)
    old = app_version()
    s = re.sub(r'^(#define\s+AppVersion\s+)"[^"]+"', rf'\g<1>"{v}"', s, count=1, flags=re.M)
    iss.write_text(s, encoding="utf-8", newline="")
    w = REPO / "packaging/windows/INSTALL.md"
    t = rd(w)
    n = len(re.findall(r"SpectraTools-v\d+\.\d+\.\d+-Setup\.exe", t))
    t = re.sub(r"SpectraTools-v\d+\.\d+\.\d+-Setup\.exe", f"SpectraTools-v{v}-Setup.exe", t)
    w.write_text(t, encoding="utf-8", newline="")
    say(f"bump: installer.iss {old} -> {v}; Windows INSTALL.md {n} example(s) -> v{v}. "
        f"Still by hand: CHANGELOG [{v}] (date, Tests: N), SETUP.md counts.")


def st_count(a) -> None:
    out = run([str(VENV_PY), "-m", "pytest", "--collect-only", "-q"], log=logdir(None) / "count.log", check=False)
    m = re.search(r"(\d+) tests? collected", out)
    if not m:
        raise Fail(f"could not read the collected count; see {logdir(None) / 'count.log'}")
    say(f"count: {m.group(1)} tests collected")


def st_test(a) -> None:
    log = logdir(None) / "pytest.log"
    log.write_text("", encoding="utf-8")
    out = run([str(VENV_PY), "-m", "pytest", "-q", "-p", "no:cacheprovider"], log=log, check=False)
    last = [l for l in out.strip().splitlines() if re.search(r"passed|failed|error", l)]
    summary = last[-1] if last else "(no summary line)"
    failed = [l for l in out.splitlines() if l.startswith("FAILED") or l.startswith("ERROR")]
    say(f"test: {summary}")
    for l in failed[:15]:
        say("  " + l)
    if failed or "failed" in summary or "error" in summary:
        raise Fail(f"tests failed; full log: {log}")


def st_tag(a) -> None:
    v, log = a.version, logdir(a.version) / "tag.log"
    dirty = [l for l in git("status", "--porcelain", "--untracked-files=no").splitlines() if l.strip()]
    if dirty:
        raise Fail("uncommitted tracked changes; commit the freeze first:\n  " + "\n  ".join(dirty[:10]))
    if app_version() != v:
        raise Fail(f"installer.iss says {app_version()}, not {v}")
    changelog_section(v)
    if git("tag", "--list", f"v{v}"):
        say(f"tag: v{v} already exists at {git('rev-parse', '--short', f'v{v}^{{}}')}, nothing to do")
        return
    if a.branch:
        git("switch", "-q", "master", log=log)
        git("merge", "-q", "--ff-only", a.branch, log=log)
    elif git("rev-parse", "--abbrev-ref", "HEAD") != "master":
        raise Fail("not on master; pass --branch <dev branch> to fast-forward master to it")
    first_para = changelog_section(v).split("\n\n")[0].replace("\n", " ")
    git("tag", "-a", f"v{v}", "-m", f"SpectraTools {v}\n\n{first_para}", log=log)
    say(f"tag: master at {git('rev-parse', '--short', 'HEAD')}, tag v{v} created (not pushed yet)")


def st_build(a) -> None:
    v, d = a.version, logdir(a.version)
    if app_version() != v:
        raise Fail(f"installer.iss says {app_version()}, not {v}")
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    with open(d / "build-windows.log", "w", encoding="utf-8") as wl, open(d / "build-rpm.log", "w", encoding="utf-8") as rl:
        pw = subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                               str(REPO / "packaging/windows/build.ps1")], cwd=REPO, stdout=wl, stderr=subprocess.STDOUT, env=env)
        pr = subprocess.Popen(["wsl.exe", "-d", RPM_BUILD_DISTRO, "-u", "root", "--", "bash",
                               wsl_path(REPO / "packaging/linux/build.sh")], cwd=REPO, stdout=rl, stderr=subprocess.STDOUT, env=env)
        rc_r = pr.wait()
        if rc_r != 0:
            pw.wait()
            raise Fail(f"RPM build failed (exit {rc_r}); log: {d / 'build-rpm.log'}")
        say("  rpm built; building deb")
        run(["wsl.exe", "-d", DEB_DISTRO, "-u", "root", "--", "bash", wsl_path(REPO / "packaging/linux/build_deb.sh")],
            log=d / "build-deb.log")
        rc_w = pw.wait()
        if rc_w != 0:
            raise Fail(f"Windows build failed (exit {rc_w}); log: {d / 'build-windows.log'}")
    missing = [str(p) for n, p in assets(v).items() if n.endswith((".exe", ".rpm", ".deb")) and not p.exists()]
    if missing:
        raise Fail("build outputs missing: " + ", ".join(missing))
    sizes = ", ".join(f"{p.name} {p.stat().st_size / 1e6:.0f} MB" for n, p in assets(v).items() if n.endswith((".exe", ".rpm", ".deb")))
    say(f"build {v}: OK ({sizes}); logs in {d}")


def st_install(a) -> None:
    v, d = a.version, logdir(a.version)
    rpm = wsl_path(LIN_OUT / f"spectratools-{v}-1.x86_64.rpm")
    deb = wsl_path(LIN_OUT / f"spectratools_{v}_amd64.deb")
    out = wsl(RPM_INSTALL_DISTRO, f"dnf install -y '{rpm}' >/root/st_install.log 2>&1; echo dnf=$?; rpm -q spectratools; "
                                  f"rpm -V spectratools && echo VERIFY_CLEAN", d / "install-alma.log", check=False)
    ok_r = f"spectratools-{v}-1" in out and "VERIFY_CLEAN" in out
    out = wsl(DEB_DISTRO, f"apt-get install -y --allow-downgrades '{deb}' >/root/st_install.log 2>&1; echo apt=$?; "
                          f"dpkg-query -W spectratools; dpkg -V spectratools && echo VERIFY_CLEAN", d / "install-ubuntu.log", check=False)
    ok_d = re.search(rf"spectratools\s+{re.escape(v)}", out) is not None and "VERIFY_CLEAN" in out
    say(f"  {RPM_INSTALL_DISTRO}: {'OK' if ok_r else 'FAILED'}; {DEB_DISTRO}: {'OK' if ok_d else 'FAILED'}")
    ps = (f"$p = Start-Process -FilePath '{WIN_OUT / 'SpectraToolsSetup.exe'}' "
          "-ArgumentList '/VERYSILENT','/ALLUSERS','/SUPPRESSMSGBOXES','/NORESTART' -Verb RunAs -Wait -PassThru; "
          "\"exit=$($p.ExitCode)\"; "
          "Get-ItemProperty 'HKLM:\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\*',"
          "'HKLM:\\SOFTWARE\\WOW6432Node\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\*' -ErrorAction SilentlyContinue | "
          "Where-Object DisplayName -like 'SpectraTools*' | ForEach-Object { \"installed=$($_.DisplayVersion)\" }; "
          "$i = 'C:\\Program Files\\SpectraTools\\SpectraTools.exe'; $q = Start-Process $i -PassThru; Start-Sleep 15; "
          "$q.Refresh(); \"alive=$(-not $q.HasExited)\"; if (-not $q.HasExited) { Stop-Process -Id $q.Id -Confirm:$false }")
    say("  Windows: a UAC prompt for the installer may appear -- approve it")
    out = run(["powershell.exe", "-NoProfile", "-Command", ps], log=d / "install-windows.log", check=False)
    ok_w = "exit=0" in out and f"installed={v}" in out and "alive=True" in out
    inst, built = Path(r"C:\Program Files\SpectraTools\SpectraTools.exe"), REPO / "dist" / "SpectraTools" / "SpectraTools.exe"
    same = inst.exists() and built.exists() and md5(inst) == md5(built)
    say(f"  Windows: {'OK' if ok_w else 'FAILED'} (installed exe {'==' if same else '!='} dist build; started and ran 15 s)")
    if not (ok_r and ok_d and ok_w):
        raise Fail(f"install failed somewhere; logs: {d}")
    say(f"install {v}: OK on Windows, {DEB_DISTRO}, {RPM_INSTALL_DISTRO}")


def st_stage(a) -> None:
    v = a.version
    dest = REPO / "releases" / f"v{v}"
    dest.mkdir(parents=True, exist_ok=True)
    for name, src in assets(v).items():
        if not src.exists():
            raise Fail(f"missing {src} (build first)")
        shutil.copyfile(src, dest / name)
    if git("tag", "--list", f"v{v}"):
        tagged = run(["git", "show", f"v{v}:CHANGELOG.md"]).replace("\r\n", "\n")
        if tagged != (dest / "CHANGELOG.md").read_text(encoding="utf-8").replace("\r\n", "\n"):
            raise Fail("CHANGELOG.md in the working tree differs from the one in the tag")
    names = sorted(assets(v))
    (dest / "SHA256SUMS.txt").write_text("".join(f"{sha256(dest / n)} *{n}\n" for n in names), encoding="utf-8", newline="\n")
    say(f"stage {v}: {dest} holds {len(names)} assets + SHA256SUMS.txt")


def st_publish(a) -> None:
    v, d = a.version, logdir(a.version)
    dest = REPO / "releases" / f"v{v}"
    if not (dest / "SHA256SUMS.txt").exists():
        raise Fail("stage first")
    git("push", "origin", "master", f"v{v}", log=d / "publish.log")
    exists = subprocess.run(["gh", "release", "view", f"v{v}", "-R", GH_REPO], capture_output=True).returncode == 0
    if not exists:
        notes = d / "notes.md"
        notes.write_text(changelog_section(v) + "\n", encoding="utf-8")
        files = [str(dest / n) for n in sorted(assets(v))] + [str(dest / "SHA256SUMS.txt")]
        run(["gh", "release", "create", f"v{v}", "-R", GH_REPO, "--verify-tag", "--latest",
             "--title", f"SpectraTools {v}", "--notes-file", str(notes), *files], log=d / "publish.log")
    dl = d / "download-back"
    shutil.rmtree(dl, ignore_errors=True)
    dl.mkdir()
    run(["gh", "release", "download", f"v{v}", "-R", GH_REPO, "-D", str(dl)], log=d / "publish.log")
    bad = [f.name for f in dl.iterdir() if not (dest / f.name).exists() or sha256(f) != sha256(dest / f.name)]
    n = len(list(dl.iterdir()))
    if bad or n != len(assets(v)) + 1:
        raise Fail(f"download-back mismatch: {bad or 'asset count ' + str(n)}")
    latest = run(["gh", "release", "view", "-R", GH_REPO, "--json", "tagName", "-q", ".tagName"]).strip()
    shutil.rmtree(dl, ignore_errors=True)
    say(f"publish {v}: pushed; https://github.com/{GH_REPO}/releases/tag/v{v} ; {n} files verified by download-back; Latest = {latest}")


def st_prune(a) -> None:
    rel = REPO / "releases"
    def key(p):
        return tuple(int(x) for x in p.name[1:].split("."))
    dirs = sorted((p for p in rel.glob("v*.*.*") if p.is_dir() and re.fullmatch(r"v\d+\.\d+\.\d+", p.name)), key=key)
    old = dirs[:-a.keep] if len(dirs) > a.keep else []
    for p in old:
        run(["powershell.exe", "-NoProfile", "-Command",
             "Add-Type -AssemblyName Microsoft.VisualBasic; [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory("
             f"'{p}', 'OnlyErrorDialogs', 'SendToRecycleBin')"])
    gone = []
    for b in git("branch", "--merged", "master", "--format=%(refname:short)").splitlines():
        if b.endswith("-dev"):
            git("branch", "-d", b)
            gone.append(b)
    say(f"prune: to Recycle Bin {[p.name for p in old] or 'nothing'}; kept {[p.name for p in dirs[-a.keep:]]}; "
        f"deleted merged branches {gone or 'none'}")


def st_clean(a) -> None:
    v, d = a.version, logdir(a.version)
    dest = REPO / "releases" / f"v{v}"
    for name, src in assets(v).items():
        if src.exists() and name.endswith((".exe", ".rpm", ".deb")):
            if not (dest / name).exists() or sha256(src) != sha256(dest / name):
                raise Fail(f"{src.name} differs from releases/v{v}/{name}; stage first, refusing to delete")
    for rel in ("build", "dist", "packaging/windows/output", "packaging/linux/output", ".pytest_cache", "build_info.py"):
        p = REPO / rel
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    n = 0
    for p in REPO.rglob("__pycache__"):
        if ".venv" not in p.parts:
            shutil.rmtree(p, ignore_errors=True)
            n += 1
    wsl(RPM_BUILD_DISTRO, "rm -rf -- /root/.spectratools-build", d / "clean.log", check=False)
    wsl(DEB_DISTRO, "rm -rf -- /root/.spectratools-deb-build", d / "clean.log", check=False)
    say(f"clean: build/, dist/, both outputs, caches, build_info.py, {n} __pycache__, WSL build dirs removed")


BEGIN, END = "<!-- release-state:begin (written by scripts/release.py payload) -->", "<!-- release-state:end -->"


def _tar(src_parent: Path, member: str, out: Path, exclude=()) -> None:
    def filt(ti):
        ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
        return None if any(f"/{x}" in "/" + ti.name for x in exclude) else ti
    with tarfile.open(out, "w:gz") as t:
        t.add(src_parent / member, arcname=member, filter=filt)


def _same_tar_contents(a: Path, b: Path) -> bool:
    def digest(p):
        h = hashlib.sha256()
        with tarfile.open(p) as t:
            for m in sorted(t.getmembers(), key=lambda m: m.name):
                h.update(m.name.encode())
                if m.isfile():
                    h.update(t.extractfile(m).read())
        return h.hexdigest()
    return a.exists() and b.exists() and digest(a) == digest(b)


def head_state(v: str, commit: str, tagged: str, after: int) -> str:
    """What master is, for the payload's texts."""
    if after == 0:
        return f"`master` == `origin/master` == tag **`v{v}`** (`{commit}`), Latest on GitHub"
    return (f"`master` == `origin/master` == **`{commit}`** = tag **`v{v}`** (`{tagged}`, Latest on GitHub) "
            f"plus {after} later commit{'s' if after > 1 else ''} that {'are' if after > 1 else 'is'} not a release")


def st_payload(a) -> None:
    global PAYLOAD
    v = a.version
    if a.dry_run:
        real, PAYLOAD = PAYLOAD, Path(tempfile.mkdtemp(prefix="payload-dry-"))
        for f in real.iterdir():
            if f.is_file():
                shutil.copy2(f, PAYLOAD / f.name)
        shutil.copytree(real / "skills", PAYLOAD / "skills")
        say(f"  dry run: working on a copy in {PAYLOAD}; the real payload is not touched")
    if not PAYLOAD.exists():
        raise Fail(f"payload folder {PAYLOAD} not found (set SPECTRATOOLS_PAYLOAD)")
    commit = git("rev-parse", "--short", "HEAD")
    if not git("tag", "--list", f"v{v}"):
        raise Fail(f"there is no tag v{v}")
    tagged = git("rev-parse", "--short", f"v{v}^{{}}")
    newest = git("describe", "--tags", "--abbrev=0")
    if newest != f"v{v}":
        raise Fail(f"the newest tag on this branch is {newest}, not v{v}")
    after = int(git("rev-list", "--count", f"v{v}..HEAD"))
    if git("rev-parse", "--abbrev-ref", "HEAD") != "master":
        raise Fail("not on master")
    if git("rev-list", "--count", "origin/master..master") != "0":
        raise Fail("master has unpushed commits")
    if not (MEMORY / "MEMORY.md").exists():
        raise Fail(f"no assistant memory at {MEMORY}; restore it from the payload first")
    now = dt.datetime.now().strftime("%Y-%m-%dT%H:%M")
    m = json.loads((PAYLOAD / "MIGRATION-MANIFEST.json").read_text(encoding="utf-8"))
    changed = []
    tmp = Path(tempfile.mkdtemp())
    for fname, parent, member, excl in (("agent-memory.tar.gz", MEMORY.parent, "memory", ()),):
        new = tmp / fname
        _tar(parent, member, new, excl)
        if (PAYLOAD / fname).exists():
            with tarfile.open(PAYLOAD / fname) as t_old, tarfile.open(new) as t_new:
                lost = {x.name for x in t_old.getmembers()} - {x.name for x in t_new.getmembers()}
            if lost:
                raise Fail(f"{fname}: the rebuilt archive would drop {len(lost)} file(s) the payload has, e.g. "
                           f"{sorted(lost)[:3]}; merge them into {parent / member} first")
        if not _same_tar_contents(new, PAYLOAD / fname):
            shutil.copyfile(new, PAYLOAD / fname)
            changed.append(fname)
            for arc in m["archives"]:
                if arc["file"] == fname:
                    arc["sha256"], arc["bytes"] = sha256(PAYLOAD / fname), (PAYLOAD / fname).stat().st_size
    shutil.rmtree(tmp, ignore_errors=True)
    rn = PAYLOAD / "remember-notes.tar.gz"
    newer = [p for p in (REPO / ".remember").rglob("*") if p.is_file() and "tmp" not in p.relative_to(REPO).parts
             and rn.exists() and p.stat().st_mtime > rn.stat().st_mtime]
    prev_commit = m["git"].get("commit")
    prev_tag = m["git"].get("newest_tag")
    if after:       # the CHANGELOG counts the release, not what came after it
        out = run([str(VENV_PY), "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
                  log=logdir(v) / "payload-count.log", check=False)
        tests = re.search(r"(\d+) tests? collected", out)
        if not tests:
            raise Fail(f"could not read the collected count; see {logdir(v) / 'payload-count.log'}")
    else:
        tests = re.search(r"Tests: (\d+)", changelog_section(v))
    state = head_state(v, commit, tagged, after)
    m["created"], m["source_machine"], m["source_path"] = now, platform.node(), str(REPO)
    same_release = prev_tag == f"v{v}" and prev_commit == commit
    m["git"].update(commit=commit, newest_tag=f"v{v}", branch="master", all_pushed=True)
    if not same_release:
        m["git"]["note"] = (f"{state.replace('`', '').replace('**', '')}. "
                            f"See CHANGELOG.md [{v}] for what changed. Previous payload: {prev_tag} ({prev_commit}).")
    if tests and not same_release:
        earlier = m["baseline"].get("result", "") if prev_tag == f"v{v}" else ""
        m["baseline"]["result"] = (f"master {commit} (v{v}{f' + {after}' if after else ''}): {tests.group(1)} tests collected."
                                   + (f" At {prev_commit}: {earlier}" if earlier else ""))
    if prev_tag and prev_tag != f"v{v}":
        m["previous_payload"] = f"{now[:10]} before: {prev_tag} ({prev_commit}). " + m.get("previous_payload", "")
    (PAYLOAD / "MIGRATION-MANIFEST.json").write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    changed.append("MIGRATION-MANIFEST.json")

    acc = PAYLOAD / "CLAUDE-ACCOUNT-SETUP.md"
    s = rd(acc)
    s2 = re.sub(r"v\d+\.\d+\.\d+ is Latest", f"v{v} is Latest", s)
    if s2 != s:
        acc.write_text(s2, encoding="utf-8", newline="")
        changed.append(acc.name)

    sh = PAYLOAD / "START-HERE.md"
    s = rd(sh)
    block = (f"{BEGIN}\n**Current state (updated {now.replace('T', ' ')} by `scripts/release.py payload`):** "
             f"{state} "
             f"(https://github.com/{GH_REPO}/releases/tag/v{v}). "
             f"Expect **{tests.group(1) if tests else '?'}** tests collected. What changed: `CHANGELOG.md` [{v}]. "
             f"Where this block and older prose below disagree, this block is right.\n{END}")
    if BEGIN in s:
        s = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda _: block, s, flags=re.S)
    else:
        s = s.replace("\n\n", "\n\n" + block + "\n\n", 1)
    s = re.sub(r"(GitHub Releases, )v\d+\.\d+\.\d+( is Latest)", rf"\g<1>v{v}\g<2>", s)
    sh.write_text(s, encoding="utf-8", newline="")
    changed.append(sh.name)

    sums = PAYLOAD / "SHA256SUMS.txt"
    names = [l.split("*", 1)[1].strip() for l in sums.read_text(encoding="utf-8").splitlines() if "*" in l]
    sums.write_text("".join(f"{sha256(PAYLOAD / n)} *{n}\n" for n in names), encoding="utf-8", newline="\n")
    bad = [n for n in names if not (PAYLOAD / n).exists()]
    if bad:
        raise Fail(f"SHA256SUMS lists missing files: {bad}")
    stale = [f"START-HERE.md:{i}: {l.strip()[:110]}" for i, l in enumerate(sh.read_text(encoding='utf-8').splitlines(), 1)
             if prev_commit and prev_commit != commit and f"`{prev_commit}`" in l and "Earlier refreshes" not in l
             and "release-state" not in l][:12]
    say(f"payload {v}: changed {changed}; SHA256SUMS {len(names)}/{len(names)} rewritten")
    if newer:
        say(f"  remember-notes.tar.gz NOT rebuilt (it merges several machines): {len(newer)} .remember file(s) are newer, "
            f"e.g. {newer[0].relative_to(REPO)}; rebuild it by hand if they matter")
    if stale:
        say(f"  older prose still names {prev_commit} as current (optional to fix; the state block overrides it):")
        for l in stale:
            say("   " + l)


def st_ship(a) -> None:
    for stage in ("tag", "build", "install", "stage", "publish", "prune", "clean", "payload"):
        say(f"--- {stage}")
        STAGES[stage](a)


STAGES = dict(check=st_check, bump=st_bump, count=st_count, test=st_test, tag=st_tag, build=st_build, install=st_install,
              stage=st_stage, publish=st_publish, prune=st_prune, clean=st_clean, payload=st_payload, ship=st_ship)
NEEDS_VERSION = {"check", "bump", "tag", "build", "install", "stage", "publish", "clean", "payload", "ship"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("version", nargs="?")
    ap.add_argument("--branch", help="dev branch to fast-forward master to (tag, ship)")
    ap.add_argument("--keep", type=int, default=2, help="release folders to keep (prune, ship)")
    ap.add_argument("--dry-run", action="store_true", help="payload: work on a temporary copy")
    a = ap.parse_args(argv)
    if a.stage in NEEDS_VERSION and not (a.version and re.fullmatch(r"\d+\.\d+\.\d+", a.version)):
        ap.error(f"{a.stage} needs VERSION as X.Y.Z")
    try:
        STAGES[a.stage](a)
        return 0
    except Fail as e:
        say(f"{a.stage} FAILED: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
