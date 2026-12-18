# -*- coding: utf-8 -*-
"""github_release_push.py — debate-arena-v1 的 REST 发布脚本。

沙箱 git push 走代理隧道 CONNECT 502，改用 api.github.com REST：
取远端 main head -> 对比本地 git 已跟踪文件 -> blob -> tree -> commit -> PATCH ref
-> 建 Release -> uploads.github.com 上传打包产物。

用法：
    python github_release_push.py <tag> <msg_file> [asset_path]
"""
from __future__ import annotations

import base64
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OWNER = "whmyb6"
REPO = "debate-arena-v1"
API = f"https://api.github.com/repos/{OWNER}/{REPO}"
UPLOAD = f"https://uploads.github.com/repos/{OWNER}/{REPO}"
BRANCH = "main"
UA = "debate-arena-v1-release"

#: 额外纳入发布的文件（不在 git 跟踪里的发布脚本/说明）
EXTRA = ["github_release_push.py", "MSG_v141.txt", "MSG_v142.txt", "MSG_v150.txt", "MSG_v151.txt"]


def _token() -> str:
    git = r"C:/Program Files/Git/cmd/git.exe"
    if not os.path.exists(git):
        git = "git"
    p = subprocess.run(
        [git, "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n",
        capture_output=True, text=True, timeout=20,
    )
    for line in (p.stdout or "").splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError(f"无法获取 GitHub 凭据: {p.stderr}"[:300])


def _j(url: str, token: str, method: str = "GET", data=None, retries: int = 4) -> dict:
    req = urllib.request.Request(
        url, method=method,
        data=(json.dumps(data).encode("utf-8") if data is not None else None),
        headers={"Authorization": f"token {token}", "User-Agent": UA,
                 "Accept": "application/vnd.github+json"},
    )
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read()
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            if e.code >= 500 and attempt < retries - 1:
                last = RuntimeError(f"{method} {url} 失败 {e.code}: {body}")
                time.sleep(2 * (attempt + 1))
                continue
            raise RuntimeError(f"{method} {url} 失败 {e.code}: {body}")
        except Exception as e:
            last = e
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            raise
    raise last or RuntimeError("REST failed")


def _blob_sha(raw: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def _local_files() -> dict[str, bytes]:
    """本地 HEAD 里已跟踪文件（取 committed 内容，避开 CRLF 干扰）+ 额外文件。"""
    out: dict[str, bytes] = {}
    listed = subprocess.run(
        ["git", "ls-files"], cwd=str(ROOT), capture_output=True, text=True, timeout=30
    ).stdout.splitlines()
    for rel in listed:
        rel = rel.strip().strip('"')
        if not rel:
            continue
        p = subprocess.run(
            ["git", "show", f"HEAD:{rel}"], cwd=str(ROOT), capture_output=True, timeout=30
        )
        if p.returncode == 0:
            out[rel] = p.stdout
    for rel in EXTRA:
        p = ROOT / rel
        if p.exists():
            out[rel] = p.read_bytes()
    return out


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    msg_file = sys.argv[2] if len(sys.argv) > 2 else ""
    asset = sys.argv[3] if len(sys.argv) > 3 else ""
    if not tag:
        print("用法: python github_release_push.py <tag> <msg_file> [asset_path]")
        sys.exit(1)
    message = (Path(msg_file).read_text(encoding="utf-8").strip()
               if msg_file and Path(msg_file).exists() else f"release: {tag}")
    token = _token()

    head = _j(f"{API}/git/ref/heads/{BRANCH}", token)
    parent_sha = head["object"]["sha"]
    tr0 = _j(f"{API}/git/trees/{parent_sha}?recursive=1", token)
    remote = {t["path"].strip('"'): t["sha"] for t in tr0.get("tree", [])
              if t.get("type") == "blob"}
    print(f"[{tag}] 远端 {BRANCH} head={parent_sha[:12]}, 远端文件 {len(remote)}")

    local = _local_files()
    changed = {k: v for k, v in local.items()
               if remote.get(k) != _blob_sha(v)}
    print(f"[{tag}] 本地文件 {len(local)}, 需上传 {len(changed)}: "
          f"{', '.join(sorted(changed))}")

    blobs: dict[str, str] = {}
    for rel, raw in changed.items():
        b = _j(f"{API}/git/blobs", token, method="POST",
               data={"content": base64.b64encode(raw).decode("ascii"),
                     "encoding": "base64"})
        blobs[rel] = b["sha"]
        print(f"  blob {rel} -> {b['sha'][:12]} ({len(raw)}B)")

    if blobs:
        items = [{"path": rel, "mode": "100644", "type": "blob", "sha": sha}
                 for rel, sha in blobs.items()]
        tr = _j(f"{API}/git/trees", token, method="POST",
                data={"base_tree": parent_sha, "tree": items})
        tree_sha = tr["sha"]
        now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
        date = now.strftime("%Y-%m-%dT%H:%M:%S") + "+08:00"
        author = {"name": "whmyb6", "email": "whmyb6@users.noreply.github.com",
                  "date": date}
        cm = _j(f"{API}/git/commits", token, method="POST",
                data={"message": f"{tag}: {message.splitlines()[0]}",
                      "tree": tree_sha, "parents": [parent_sha],
                      "author": author, "committer": author})
        commit_sha = cm["sha"]
        _j(f"{API}/git/refs/heads/{BRANCH}", token, method="PATCH",
           data={"sha": commit_sha, "force": False})
        print(f"  commit {commit_sha}, {BRANCH} 已更新")
    else:
        commit_sha = parent_sha
        print("  无代码差异，复用远端 head")

    try:
        rel = _j(f"{API}/releases", token, method="POST",
                 data={"tag_name": tag, "target_commitish": commit_sha,
                       "name": tag, "body": message})
        rel_id = rel["id"]
        print(f"  Release {tag} id={rel_id}")
    except Exception as e:
        if "already_exists" in str(e) or "422" in str(e):
            rel_id = _j(f"{API}/releases/tags/{tag}", token)["id"]
            print(f"  Release {tag} 已存在，复用 id={rel_id}")
        else:
            raise

    if asset and Path(asset).exists():
        name = Path(asset).name
        raw = Path(asset).read_bytes()
        url = f"{UPLOAD}/releases/{rel_id}/assets?name={urllib.parse.quote(name)}"
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url, method="POST", data=raw,
                    headers={"Authorization": f"token {token}", "User-Agent": UA,
                             "Content-Type": "application/octet-stream"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    d = json.loads(r.read())
                print(f"  上传 {name} ({len(raw)/1024**2:.1f} MB) -> "
                      f"{d.get('browser_download_url','?')}")
                break
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:300]
                if "already_exists" in body:
                    print(f"  [skip] {name} 已存在")
                    break
                print(f"  [FAIL] {e.code} {body}")
                break
            except Exception as e:
                print(f"  [retry {attempt+1}/4] {e}")
                time.sleep(3 * (attempt + 1))
    print(f"\n完成: tag={tag} commit={commit_sha[:12]} release_id={rel_id}")


if __name__ == "__main__":
    import urllib.parse  # noqa: E402
    main()
