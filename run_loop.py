# -*- coding: utf-8 -*-
# run_loop.py
import sys, subprocess

def main():
    if len(sys.argv) < 2:
        print("用法: python run_loop.py <epochs> [run_all 的其它参数...]")
        sys.exit(1)

    epochs = int(sys.argv[1])
    raw_extra  = sys.argv[2:]  # 其余参数全部透传给 run_all.py

    fresh_once = False
    step1_once = False
    extra = []
    for arg in raw_extra:
        if arg == "--fresh-run":
            fresh_once = True
            continue
        if arg == "--step1-once":
            step1_once = True
            continue
        extra.append(arg)

    def _override_from(args, from_step: int):
        """
        移除已有 --from <x>，改写为新的 from_step。
        """
        out = []
        skip_next = False
        for a in args:
            if skip_next:
                skip_next = False
                continue
            if a == "--from":
                skip_next = True
                continue
            out.append(a)
        out += ["--from", str(from_step)]
        return out

    for i in range(1, epochs+1):
        print(f"====== EPOCH {i}/{epochs} ======")
        # 将本轮 epoch 号显式传给 run_all
        iter_extra = list(extra)

        # 只在第 1 轮跑 Step1，后续从 Step2 开始并同步最新假说快照
        if step1_once and i > 1:
            iter_extra = _override_from(iter_extra, 2)
            if "--sync-latest-hypotheses" not in iter_extra:
                iter_extra.append("--sync-latest-hypotheses")

        cmd = [sys.executable, "run_all.py"] + iter_extra
        if fresh_once and i == 1:
            cmd.append("--fresh-run")
        cmd += ["--epoch", str(i)]
        subprocess.run(cmd, check=False)

    print("[OK] 所有轮次结束，已生成/追加 ledger 与 evolution。")

if __name__ == "__main__":
    main()
