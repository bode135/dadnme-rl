"""Evaluate the stage 10 policy. Defaults: ASSIST=on, FAR_MODE=respect_dir."""
import argparse, json, os, statistics as st, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("DADNME_LOGIC_ONLY", "1")
os.environ.setdefault("DADNME_BASE", str(HERE.parent))
os.environ.setdefault("DADNME_SERVER_BIN", str(HERE.parent / "dist-node" / "serverbin.mjs"))
# 必须与训练（macboss6_rd）同条件：ASSIST=on + FAR_MODE=respect_dir。
# 缺 FAR_MODE 时远距离动作被 auto 逻辑改写，实测同模型胜率会从 ~50% 掉到 0~1%。
os.environ["ASSIST"] = os.environ.get("ASSIST", "on")
os.environ["FAR_MODE"] = os.environ.get("FAR_MODE", "respect_dir")
sys.path.insert(0, str(HERE))

CFG = {"god": False, "noClip": False, "heal": None, "maxCk": 10, "startCk": 10}


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round(q * (len(s) - 1)))))
    return s[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--max-decisions", type=int, default=3500)
    ap.add_argument("--seed0", type=int, default=20000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("--sample", action="store_true",
                    help="按策略分布采样动作（默认 argmax，会退化成龟缩）")
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from rl_env_node import NodeEnv

    m = PPO.load(args.model, device="cpu")
    env = NodeEnv(cfg=CFG, frameskip=3, max_decisions=args.max_decisions, seed=args.seed0)

    rows = []
    t0 = time.time()
    for i in range(args.episodes):
        obs, _ = env.reset(seed=args.seed0 + i)
        done = False
        steps = 0
        info = {}
        while not done:
            a, _ = m.predict(obs, deterministic=not args.sample)
            obs, r, term, trunc, info = env.step(int(a))
            steps += 1
            done = term or trunc
        rows.append({
            "seed": args.seed0 + i,
            "steps": steps,
            "boss_hp_end": float(info.get("boss_hp_end", -1)),
            "boss_hp_min": float(info.get("boss_hp_min", -1)),
            "php_end": float(obs[2]) * 100.0,
        })
        if (i + 1) % 10 == 0:
            print("  %d/%d  %.0fs" % (i + 1, args.episodes, time.time() - t0), flush=True)
    env.close()

    be = [r["boss_hp_end"] for r in rows]
    bm = [r["boss_hp_min"] for r in rows]
    wins = sum(1 for x in be if x <= 0.5)
    full = sum(1 for r in rows if r["steps"] >= args.max_decisions - 50)
    out = {
        "label": args.label,
        "model": str(args.model),
        "episodes": len(rows),
        "win_rate": round(wins / len(rows), 4),
        "wins": wins,
        "boss_hp_end_mean": round(st.mean(be), 2),
        "boss_hp_end_median": round(st.median(be), 2),
        "boss_hp_end_min": round(min(be), 2),
        "boss_hp_end_p10": round(pct(be, 0.10), 2),
        "boss_hp_min_mean": round(st.mean(bm), 2),
        "boss_hp_min_min": round(min(bm), 2),
        "steps_mean": round(st.mean([r["steps"] for r in rows]), 1),
        "full_ratio": round(full / len(rows), 4),
        "php_end_mean": round(st.mean([r["php_end"] for r in rows]), 1),
        "wall_s": round(time.time() - t0, 1),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in out.items() if k != "rows"},
                     ensure_ascii=False, indent=2), flush=True)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved -> %s" % p, flush=True)


if __name__ == "__main__":
    main()
