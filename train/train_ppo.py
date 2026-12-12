"""PPO training for dadnme-2p combat, with checkpoint/resume + fast-iteration logging.

Runs N parallel Playwright-backed envs via SubprocVecEnv. Stops after --time-budget
seconds (so we iterate in 10-20 min chunks), saves latest.zip, and can be resumed
with --resume latest.zip (num_timesteps keeps accumulating).
"""
import argparse
import csv
import json
import os
import time
from collections import deque
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

BASE = Path(os.environ.get(
    "DADNME_BASE",
    Path(__file__).resolve().parent.parent,
))


def make_env(cfg, frameskip, max_decisions, rank, backend="node"):
    def _thunk():
        from rl_env_node import NodeEnv
        return Monitor(NodeEnv(cfg=cfg, frameskip=frameskip, max_decisions=max_decisions,
                               seed=1000 + rank * 13))
    return _thunk


class StatCallback(BaseCallback):
    def __init__(self, run_name, save_every, log_every, time_budget, verbose=0):
        super().__init__(verbose)
        self.run_name = run_name
        self.save_every = save_every
        self.log_every = log_every
        self.time_budget = time_budget
        self.t0 = time.time()
        self.ts0 = None
        self.last_log = 0
        self.last_save = 0
        self.model_dir = BASE / "models" / run_name
        self.log_dir = BASE / "logs"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / f"metrics_{run_name}.csv"
        self.csv_cols = ["timestep", "wall_s", "ep_rew_mean", "ep_len_mean", "fps",
                         "boss_hp_mean", "boss_hp_min", "boss_win"]
        self._ensure_header()
        # 每局一行的原始记录：boss_hp_min 不平滑就靠这个文件
        self.ep_csv_path = self.log_dir / f"episodes_{run_name}.csv"
        self.ep_csv_cols = ["timestep", "boss_hp_end", "boss_hp_min", "ep_len", "ep_rew"]
        self._ensure_ep_header()
        self.status_path = self.log_dir / f"status_{run_name}.json"
        self.ep_returns = deque(maxlen=100)
        self.ep_lengths = deque(maxlen=100)
        # 窗口统一 100 局，跟 SB3 的 ep_rew_mean / ep_len_mean 保持一致
        self.boss_end = deque(maxlen=100)   # 每局结束时 Boss 剩余血量
        self.boss_min = deque(maxlen=100)   # 每局过程中 Boss 最低血量（=打掉最多）
        self.n_ep = 0

    def _ensure_ep_header(self):
        """每局记录文件；不存在就写表头，已存在就追加（不重写历史）。"""
        if not self.ep_csv_path.exists():
            with self.ep_csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.ep_csv_cols)

    def _ensure_header(self):
        """保证 CSV 表头含 boss 列；旧 5 列文件就地迁移，旧行补空。"""
        cols = self.csv_cols
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(cols)
            return
        try:
            with self.csv_path.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
        except Exception:
            rows = []
        if rows and len(rows[0]) >= len(cols):
            return
        tmp = self.csv_path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for r in rows[1:]:
                head = list(r[:5])
                w.writerow(head + [""] * (len(cols) - len(head)))
        tmp.replace(self.csv_path)

    def _val(self, key):
        v = self.logger.name_to_value.get(key) if self.logger else None
        try:
            return round(float(v), 4)
        except (TypeError, ValueError):
            return None

    def _collect_episodes(self):
        infos = self.locals.get("infos") or []
        ts = int(self.num_timesteps)
        for info in infos:
            if isinstance(info, dict) and "episode" in info:
                ep = info["episode"]
                er = float(ep["r"])
                el = float(ep["l"])
                self.ep_returns.append(er)
                self.ep_lengths.append(el)
                self.n_ep += 1
                if "boss_hp_end" in info:
                    be = float(info["boss_hp_end"])
                    bm = float(info.get("boss_hp_min", be))
                    self.boss_end.append(be)
                    self.boss_min.append(bm)
                    # 每局立刻落一行原始值 —— 这就是「不平滑的 boss_hp_min」
                    try:
                        with self.ep_csv_path.open("a", newline="", encoding="utf-8") as f:
                            csv.writer(f).writerow([ts, round(be, 2), round(bm, 2),
                                                    int(el), round(er, 2)])
                    except Exception:
                        pass

    def _write(self, force=False):
        ts = int(self.num_timesteps)
        wall = round(time.time() - self.t0, 1)
        rew = (round(sum(self.ep_returns) / len(self.ep_returns), 4)
               if self.ep_returns else self._val("rollout/ep_rew_mean"))
        ln = (round(sum(self.ep_lengths) / len(self.ep_lengths), 1)
              if self.ep_lengths else self._val("rollout/ep_len_mean"))
        fps = round((ts - (self.ts0 or 0)) / wall, 1) if wall > 0 else None
        be_l = list(self.boss_end)
        bm_l = list(self.boss_min)
        boss_mean = round(sum(be_l) / len(be_l), 2) if be_l else ""
        boss_low = round(sum(bm_l) / len(bm_l), 2) if bm_l else ""
        boss_win = round(sum(1 for x in be_l if x <= 0.5) / len(be_l), 4) if be_l else ""
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ts, wall, rew if rew is not None else "",
                                     ln if ln is not None else "", fps if fps is not None else "",
                                     boss_mean, boss_low, boss_win])
        status = {"run": self.run_name, "timestep": ts, "wall_s": wall,
                  "ep_rew_mean": rew, "ep_len_mean": ln, "fps": fps,
                  "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self.status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        # ---- Boss 剩余血量统计 -> TensorBoard ----
        if self.boss_end:
            import numpy as _np
            be = _np.asarray(self.boss_end, dtype=float)
            bm = _np.asarray(self.boss_min, dtype=float)
            self.logger.record("boss/hp_end_mean", float(be.mean()))
            self.logger.record("boss/hp_min_mean", float(bm.mean()))
            self.logger.record("boss/win_rate", float((be <= 0.5).mean()))
            # 剩余血量分桶（每桶 = 最近 200 局里落进该区间的比例）
            edges = [0.0, 1.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 401.0]
            hist, _ = _np.histogram(be, bins=edges)
            n_eps = max(1, len(be))
            for a2, b2, cnt in zip(edges[:-1], edges[1:], hist):
                hi = int(b2 - 1) if b2 <= 400 else 400
                self.logger.record("boss/left_%d-%d" % (int(a2), hi), float(cnt) / n_eps)
            # 直方图（TensorBoard 的 Histograms 页）
            for fmt in getattr(self.logger, "output_formats", []):
                w = getattr(fmt, "writer", None)
                if w is not None:
                    try:
                        w.add_histogram("boss/hp_end_hist", be, int(self.num_timesteps))
                        w.add_histogram("boss/hp_min_hist", bm, int(self.num_timesteps))
                        w.flush()
                    except Exception:
                        pass
        print(f"[stat] ts={ts} wall={wall}s n_ep={self.n_ep} ep_rew_mean={rew} ep_len_mean={ln} fps={fps}", flush=True)

    def _on_step(self):
        self._collect_episodes()
        ts = int(self.num_timesteps)
        if self.ts0 is None:
            self.ts0 = ts
            self.last_log = ts
            self.last_save = ts
        if ts - self.last_log >= self.log_every:
            self.last_log = ts
            self._write()
        if self.save_every and ts - self.last_save >= self.save_every:
            self.last_save = ts
            self.model.save(str(self.model_dir / "latest.zip"))
            self.model.save(str(self.model_dir / f"ckpt_{ts}.zip"))
        if self.time_budget and (time.time() - self.t0) >= self.time_budget:
            print(f"[stat] TIME BUDGET {self.time_budget}s reached at ts={ts}; stopping.", flush=True)
            self.model.save(str(self.model_dir / "latest.zip"))
            self._write()
            return False
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--frameskip", type=int, default=3)
    ap.add_argument("--max-decisions", type=int, default=3000)
    ap.add_argument("--time-budget", type=int, default=900)
    ap.add_argument("--total-steps", type=int, default=200_000_000)
    ap.add_argument("--save-every", type=int, default=8192)
    ap.add_argument("--log-every", type=int, default=2048)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--god", type=int, default=1)
    ap.add_argument("--noclip", type=int, default=1)
    ap.add_argument("--heal", type=float, default=-1.0)  # <0 => None
    ap.add_argument("--max-ck", type=int, default=99)
    ap.add_argument("--start-ck", type=int, default=0)  # >0 => jump straight to this stage
    ap.add_argument("--backend", choices=["node"], default="node")
    ap.add_argument("--n-steps", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--torch-threads", type=int, default=0)
    ap.add_argument("--base", default=None)
    args = ap.parse_args()

    global BASE
    if args.base:
        BASE = Path(args.base)
    if args.torch_threads > 0:
        import torch
        torch.set_num_threads(args.torch_threads)

    cfg = {"god": bool(args.god), "noClip": bool(args.noclip),
           "heal": (None if args.heal < 0 else args.heal), "maxCk": int(args.max_ck),
           "startCk": int(args.start_ck)}
    print(f"[cfg] {cfg} backend={args.backend} base={BASE} workers={args.workers} frameskip={args.frameskip} "
          f"max_decisions={args.max_decisions} budget={args.time_budget}s resume={args.resume} n_steps={args.n_steps} n_epochs={args.n_epochs} lr={args.lr}", flush=True)

    envs = SubprocVecEnv([make_env(cfg, args.frameskip, args.max_decisions, i, args.backend)
                          for i in range(args.workers)])
    if args.resume and Path(args.resume).exists():
        print(f"[resume] loading {args.resume}", flush=True)
        model = PPO.load(args.resume, env=envs, device="cpu")
    else:
        model = PPO(
            "MlpPolicy", envs, device="cpu", verbose=0,
            n_steps=args.n_steps, batch_size=args.batch_size,
            n_epochs=args.n_epochs, learning_rate=args.lr,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.02,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        )

    cb = StatCallback(args.run_name, args.save_every, args.log_every, args.time_budget)
    model.learn(total_timesteps=args.total_steps, callback=cb, reset_num_timesteps=False,
                log_interval=1)
    model.save(str(BASE / "models" / args.run_name / "latest.zip"))
    print(f"[done] saved latest.zip at ts={model.num_timesteps}", flush=True)
    envs.close()


if __name__ == "__main__":
    main()
