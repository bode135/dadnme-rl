"""Gymnasium adapter for a user-supplied Node backend (51 little-endian floats)."""
import os
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from gymnasium import spaces
import gymnasium as gym
from stable_baselines3.common.vec_env import VecEnv

SERVER = os.environ.get(
    "DADNME_SERVER_BIN",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "dist-node", "serverbin.mjs"),
)
NODE = os.environ.get("DADNME_NODE", "node")

OBS_BYTES = 204
STEP_BYTES = OBS_BYTES + 9


def _spawn(env_root):
    env = dict(os.environ)
    env["DADNME_LOGIC_ONLY"] = "1"
    err_path = os.environ.get("DADNME_NE_LOG") or os.path.join(tempfile.gettempdir(), "ne.log")
    return subprocess.Popen(
        [NODE, SERVER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=open(err_path, "ab"),
        cwd=env_root,
        env=env,
    )


def _obs(raw):
    return np.frombuffer(raw, dtype="<f4").astype(np.float32)


class NodeVecEnv(VecEnv):
    def __init__(self, n_envs, cfg, frameskip=3, max_decisions=3000, seed=1000,
                 env_root=None):
        self.cfg = dict(cfg)
        self.frameskip = int(frameskip)
        self.max_decisions = int(max_decisions)
        self.seed = int(seed)
        self.env_root = env_root or os.path.dirname(
            os.path.dirname(os.path.abspath(SERVER)))
        self.procs = []
        self.decisions = [0] * int(n_envs)
        self._bmin = [400.0] * int(n_envs)
        self._seen = [False] * int(n_envs)

        obs_space = spaces.Box(-np.inf, np.inf, shape=(51,), dtype=np.float32)
        act_space = spaces.Discrete(12)
        super().__init__(int(n_envs), obs_space, act_space)
        self.pool = ThreadPoolExecutor(max_workers=max(1, int(n_envs)))
        for _ in range(int(n_envs)):
            self.procs.append(_spawn(self.env_root))
        self._last_obs = np.stack([self._reset_one(i) for i in range(self.num_envs)])

    # ------------------------------------------------------------ plumbing --
    def _reset_one(self, i):
        self.decisions[i] = 0
        self._bmin[i] = 400.0
        self._seen[i] = False
        msg = (b"R" + __import__("json").dumps(
            {"seed": self.seed + i * 13, "cfg": self.cfg}).encode() + b"\n")
        p = self.procs[i]
        p.stdin.write(msg)
        p.stdin.flush()
        raw = p.stdout.read(OBS_BYTES)
        if len(raw) != OBS_BYTES:
            raise RuntimeError("node env %d died on reset" % i)
        return _obs(raw)

    def _step_one(self, i):
        a = int(self.actions[i])
        p = self.procs[i]
        p.stdin.write(bytes((0x53, a, self.frameskip)))
        p.stdin.flush()
        raw = p.stdout.read(STEP_BYTES)
        if len(raw) != STEP_BYTES:
            raise RuntimeError("node env %d died on step" % i)
        obs = _obs(raw[:OBS_BYTES])
        rew = struct.unpack_from("<d", raw, OBS_BYTES)[0]
        flags = raw[OBS_BYTES + 8]
        self.decisions[i] += 1
        done = bool(flags & 1) or self.decisions[i] >= self.max_decisions
        info = {"advanced": True} if (flags & 2) else {}
        boss_hp = float(obs[12]) * 400.0 if float(obs[9]) > 0.5 else 0.0
        if float(obs[9]) > 0.5:
            self._seen[i] = True
            self._bmin[i] = min(self._bmin[i], boss_hp)
        elif self._seen[i]:
            boss_hp = 0.0
            self._bmin[i] = 0.0
        if done:
            info["TimeLimit.truncated"] = not bool(flags & 1)
            info["boss_hp_end"] = boss_hp
            info["boss_hp_min"] = self._bmin[i]
        return obs, float(rew), done, info

    # ----------------------------------------------------------- VecEnv API --
    def reset(self):
        self._last_obs = np.stack(
            [self._reset_one(i) for i in range(self.num_envs)]).astype(np.float32)
        return self._last_obs.copy()

    def step_async(self, actions):
        self.actions = np.asarray(actions)

    def step_wait(self):
        results = list(self.pool.map(self._step_one, range(self.num_envs)))
        obs = np.stack([r[0] for r in results]).astype(np.float32)
        rew = np.asarray([r[1] for r in results], dtype=np.float32)
        dones = np.asarray([r[2] for r in results], dtype=bool)
        infos = [r[3] for r in results]
        if dones.any():
            for i in np.where(dones)[0]:
                k = int(i)
                self.decisions[k] = 0
                try:
                    self.procs[k].stdin.write(b"C")
                    self.procs[k].stdin.flush()
                except Exception:
                    pass
                try:
                    self.procs[k].kill()
                except Exception:
                    pass
                self.procs[k] = _spawn(self.env_root)
                obs[k] = self._reset_one(k)
        self._last_obs = obs
        return obs, rew, dones, infos

    def close(self):
        for p in self.procs:
            try:
                p.stdin.write(b"C")
                p.stdin.flush()
            except Exception:
                pass
        for p in self.procs:
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()
        try:
            self.pool.shutdown(wait=False)
        except Exception:
            pass

    # ---------------------------------------------- VecEnv introspection API --
    def get_attr(self, attr_name, indices=None):
        idx = range(self.num_envs) if indices is None else indices
        return [getattr(self, attr_name) for _ in idx]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


class NodeEnv(gym.Env):
    """Single game instance, for SubprocVecEnv (one Python core per game)."""

    metadata = {"render_modes": []}

    def __init__(self, cfg=None, frameskip=3, max_decisions=3000, seed=1000,
                 env_root=None):
        self.cfg = dict(cfg or {})
        self.frameskip = int(frameskip)
        self.max_decisions = int(max_decisions)
        self.seed_value = int(seed)
        self.env_root = env_root or os.path.dirname(
            os.path.dirname(os.path.abspath(SERVER)))
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(51,),
                                            dtype=np.float32)
        self.action_space = spaces.Discrete(12)
        self.render_mode = None
        self.p = _spawn(self.env_root)
        self.decisions = 0
        self._bmin = 400.0
        self._seen_boss = False
        self._obs = self._reset_one()

    def _reset_one(self):
        self.decisions = 0
        self._bmin = 400.0
        self._seen_boss = False
        msg = (b"R" + __import__("json").dumps(
            {"seed": self.seed_value, "cfg": self.cfg}).encode() + b"\n")
        p = self.p
        p.stdin.write(msg)
        p.stdin.flush()
        raw = p.stdout.read(OBS_BYTES)
        if len(raw) != OBS_BYTES:
            raise RuntimeError("node env died on reset")
        return _obs(raw)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.seed_value = int(seed)
        self._obs = self._reset_one()
        return self._obs.copy(), {}

    def step(self, action):
        a = int(action)
        p = self.p
        p.stdin.write(bytes((0x53, a, self.frameskip)))
        p.stdin.flush()
        raw = p.stdout.read(STEP_BYTES)
        if len(raw) != STEP_BYTES:
            raise RuntimeError("node env died on step")
        obs = _obs(raw[:OBS_BYTES])
        rew = struct.unpack_from("<d", raw, OBS_BYTES)[0]
        flags = raw[OBS_BYTES + 8]
        self.decisions += 1
        terminated = bool(flags & 1)
        truncated = (not terminated) and self.decisions >= self.max_decisions
        info = {"advanced": True} if (flags & 2) else {}
        # Boss 剩余血量：obs[9]>0.5 表示 Boss 存在，obs[12] = hp/400
        boss_hp = float(obs[12]) * 400.0 if float(obs[9]) > 0.5 else 0.0
        if float(obs[9]) > 0.5:
            self._seen_boss = True
            self._bmin = min(self._bmin, boss_hp)
        elif self._seen_boss:
            boss_hp = 0.0
            self._bmin = 0.0
        if terminated or truncated:
            info["boss_hp_end"] = boss_hp
            info["boss_hp_min"] = self._bmin
        return obs, float(rew), terminated, truncated, info

    def close(self):
        try:
            self.p.stdin.write(b"C")
            self.p.stdin.flush()
        except Exception:
            pass
        try:
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


if __name__ == "__main__":
    import time

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    cfg = {"god": True, "noClip": True, "heal": None, "startCk": 10, "maxCk": 10}
    venv = NodeVecEnv(n, cfg, frameskip=3, max_decisions=2500)
    obs = venv.reset()
    print("reset ok", obs.shape, obs.dtype, flush=True)
    t0 = time.perf_counter()
    for i in range(steps):
        venv.step_async(np.asarray([i % 12] * n))
        venv.step_wait()
    dt = time.perf_counter() - t0
    print("%d env x %d steps: %.1f steps/s (%.2f ms/step/env)"
          % (n, steps, n * steps / dt, dt * 1000 / steps), flush=True)
    venv.close()
