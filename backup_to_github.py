#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
备份 ~/autodl-tmp/slh/grpo 下的所有 .py 到 GitHub（SSH 优先，自动处理远程已存在的提交）。
- 多次运行只提交变更
- 远程不存在：可加 --create-if-missing（优先 gh，其次 GITHUB_TOKEN）
- 远程已存在且 push 被拒：自动 fetch → pull --rebase；失败则用 -s ours 合并（保留本地内容）→ 再推
"""

import argparse, os, shutil, subprocess, sys, time
from pathlib import Path
import json, urllib.request, urllib.error

def sh(cmd, cwd=None, check=True, capture=False):
    return subprocess.run(
        cmd, cwd=cwd, check=check,
        stdout=(subprocess.PIPE if capture else None),
        stderr=(subprocess.STDOUT if capture else None),
        text=True
    )

def which(p):
    from shutil import which as _w; return _w(p) is not None

def http_json(method, url, token=None, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url=url, method=method, data=data)
    req.add_header("Accept", "application/vnd.github+json")
    if payload is not None: req.add_header("Content-Type", "application/json")
    if token: req.add_header("Authorization", f"token {token}")
    try:
        with urllib.request.urlopen(req) as r:
            body = r.read().decode()
            try: return r.getcode(), (json.loads(body) if body else {})
            except: return r.getcode(), body
    except urllib.error.HTTPError as e:
        b = e.read().decode()
        try: return e.code, json.loads(b)
        except: return e.code, b

def copy_filtered(src: Path, dst: Path, exts=(".py",)):
    n = 0
    for root, _, files in os.walk(src):
        rp = Path(root)
        for f in files:
            if not f.endswith(exts): continue
            s = rp / f; rel = s.relative_to(src); d = dst / rel
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d); n += 1
    return n

def ensure_local_repo(repo_dir: Path, branch: str, user: str):
    if not (repo_dir / ".git").exists():
        sh(["git", "init", "-b", branch], cwd=repo_dir)
        sh(["git", "config", "user.name", user], cwd=repo_dir)
        sh(["git", "config", "user.email", f"{user}@users.noreply.github.com"], cwd=repo_dir)

def git_has_changes(repo_dir: Path) -> bool:
    out = sh(["git", "status", "--porcelain"], cwd=repo_dir, capture=True).stdout.strip()
    return bool(out)

def git_add_commit(repo_dir: Path, msg: str) -> bool:
    sh(["git", "add", "-A"], cwd=repo_dir)
    if git_has_changes(repo_dir):
        sh(["git", "commit", "-m", msg], cwd=repo_dir)
        return True
    return False

def create_repo_remote(user: str, repo: str, private: bool, token: str | None, prefer_gh: bool):
    if prefer_gh and which("gh"):
        sh(["gh", "repo", "create", f"{user}/{repo}", "--private" if private else "--public", "--confirm"])
        return
    if not token:
        raise RuntimeError("无法创建远程：未登录 gh，且未提供 GITHUB_TOKEN。")
    payload = {"name": repo, "private": bool(private), "auto_init": False}
    code, body = http_json("POST", "https://api.github.com/user/repos", token=token, payload=payload)
    if code not in (200, 201):
        raise RuntimeError(f"创建仓库失败（HTTP {code}）: {body}")

def set_remote(repo_dir: Path, name: str, url: str):
    cur = set(filter(None, sh(["git", "remote"], cwd=repo_dir, capture=True).stdout.splitlines()))
    if name in cur: sh(["git", "remote", "set-url", name, url], cwd=repo_dir)
    else:           sh(["git", "remote", "add", name, url], cwd=repo_dir)

def push(repo_dir: Path, branch: str, remote: str = "origin"):
    # capture=True 便于判断错误类型
    return sh(["git", "push", "-u", remote, branch], cwd=repo_dir, capture=True)

def main():
    p = argparse.ArgumentParser(description="仅备份 .py 到 GitHub（SSH 优先，自动处理远程已有提交）")
    p.add_argument("--src", type=str, default="~/autodl-tmp/slh/grpo", help="源目录")
    p.add_argument("--github-user", type=str, default="zhuwangwang888", help="GitHub 用户名")
    p.add_argument("--repo-name", type=str, default="grpo-code-backup", help="目标仓库名")
    p.add_argument("--branch", type=str, default="main", help="分支名")
    p.add_argument("--private", action="store_true", help="创建为私有仓库（仅在需要创建时生效）")
    p.add_argument("--public", action="store_true", help="创建为公开仓库（仅在需要创建时生效）")
    p.add_argument("--create-if-missing", action="store_true", help="远程缺失时自动创建")
    p.add_argument("--prefer-gh", action="store_true", help="优先 gh 创建远程")
    p.add_argument("--staging", type=str, default="/root/autodl-tmp/.cache/grpo-backup", help="本地暂存根目录")
    p.add_argument("--message", type=str, default=None, help="提交信息")
    args = p.parse_args()

    src = Path(os.path.expanduser(args.src)).resolve()
    if not src.exists(): print(f"[FATAL] 源目录不存在：{src}"); sys.exit(1)

    staging_root = Path(os.path.expanduser(args.staging)).resolve()
    repo_dir = staging_root / args.repo_name
    repo_dir.mkdir(parents=True, exist_ok=True)

    ensure_local_repo(repo_dir, args.branch, args.github_user)

    # 清空工作区（不删 .git）
    for child in repo_dir.iterdir():
        if child.name == ".git": continue
        shutil.rmtree(child) if child.is_dir() else child.unlink()

    copied = copy_filtered(src, repo_dir, exts=(".py",))
    print(f"[INFO] 已复制 {copied} 个文件到 {repo_dir}" if copied else f"[WARN] 在 {src} 未找到 .py 文件。")

    # README
    ts = time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime())
    readme = repo_dir / "README.md"
    if not readme.exists():
        readme.write_text(
            f"# Backup of .py from {src}\n\n- Automated backup of Python source files.\n"
            f"- Preserves relative paths.\n- First generated at: {ts}\n"
        )
    else:
        readme.open("a", encoding="utf-8").write(f"\nUpdated at: {ts}\n")

    git_add_commit(repo_dir, args.message or f"Update backup at {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # SSH 远程
    remote_url = f"git@github.com:{args.github_user}/{args.repo_name}.git"
    set_remote(repo_dir, "origin", remote_url)

    token = os.environ.get("GITHUB_TOKEN")
    private_flag = True if args.private and not args.public else False if args.public else True

    # 1) 直接尝试 push
    try:
        res = push(repo_dir, args.branch, remote="origin")
        if res.returncode == 0:
            pass
    except subprocess.CalledProcessError as e:
        out = (e.stdout or "").lower()
        # 2) 若远程不存在，按需创建
        if "repository not found" in out or "could not read from remote repository" in out:
            if args.create_if_missing:
                print(f"[INFO] 远程不存在，尝试创建 {args.github_user}/{args.repo_name} ...")
                try:
                    create_repo_remote(args.github_user, args.repo_name, private_flag, token, prefer_gh=args.prefer_gh)
                except Exception as ce:
                    print(f"[ERROR] 创建远程失败：{ce}"); sys.exit(3)
            else:
                print("[ERROR] 推送失败：远程仓库不存在。加 --create-if-missing 或先在网页创建。")
                sys.exit(3)

        # 3) 处理 non-fast-forward（远程已有提交，例如 README）
        print("[INFO] 远程有提交，尝试自动整合（rebase）...")
        sh(["git", "fetch", "origin", args.branch], cwd=repo_dir, check=False)
        try:
            sh(["git", "pull", "--rebase", "origin", args.branch], cwd=repo_dir)
        except subprocess.CalledProcessError:
            print("[INFO] rebase 冲突，自动 abort 并改用合并策略（保留本地为主）...")
            sh(["git", "rebase", "--abort"], cwd=repo_dir, check=False)
            sh([
                "git", "merge", "--allow-unrelated-histories",
                "-s", "ours",
                "-m", f"Auto-merge remote {args.branch} (keep local files)",
                f"origin/{args.branch}"
            ], cwd=repo_dir)


        # 4) 再推
        sh(["git", "push", "-u", "origin", args.branch], cwd=repo_dir)

    print(f"\n✅ 完成！仓库：https://github.com/{args.github_user}/{args.repo_name}")
    print(f"   本地暂存目录：{repo_dir}")

if __name__ == "__main__":
    if not which("git"):
        print("[FATAL] 未找到 git。请先安装： sudo apt-get update && sudo apt-get install -y git")
        sys.exit(1)
    try:
        main()
    except KeyboardInterrupt:
        print("\n[WARN] 已中断。"); sys.exit(130)
