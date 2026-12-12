"""实时把 metrics_<run>.csv / episodes_<run>.csv 的新行喂进 TensorBoard。

两条数据源：
  metrics_<run>.csv   —— 统计窗口聚合值（ep_rew_mean / ep_len_mean / fps /
                         boss_hp_mean / boss_win）
  episodes_<run>.csv  —— 每局一行的原始值，boss_hp_min 从这里直接取，
                         一个点 = 一局真实最低血量，不做任何平滑

只处理 DADNME_TB_RUNS 白名单里的 run；并在 TEXT 页写一份指标/奖励说明。
"""
import csv, os, sys, glob, time, json
from torch.utils.tensorboard import SummaryWriter

ROOT = os.environ.get("DADNME_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TB = os.path.join(ROOT, "tb")
LOG = os.path.join(ROOT, "logs")
os.makedirs(LOG, exist_ok=True)
STATE = os.path.join(LOG, "tb_live_state.json")
ONLY = [x.strip() for x in os.environ.get("DADNME_TB_RUNS", "main").split(",") if x.strip()]
os.makedirs(TB, exist_ok=True)

# 这两列由 episodes CSV 以「每局一个点」的方式写入，metrics CSV 里的聚合值跳过
EP_COLS = {"boss_hp_min"}

DOC_MD = """# dadnme RL 训练指标说明

## 一、图表字段（每条曲线是什么意思）

| 标签 | 含义 | 窗口 | 范围 | 怎么看 |
|---|---|---|---|---|
| `ep_rew_mean` | 平均回报 | 最近 **100 局** | 分 | 越高越好 |
| `ep_len_mean` | 平均局长 | 最近 **100 局** | 决策步 | 每步 = 3 帧；3500 = 时间到 |
| `fps` | 每秒推进的环境步数 | 当前 | 步/秒 | 只是速度，不代表变强 |
| `boss_hp_mean` | 局末 Boss 剩余血量 | 最近 **100 局** | 0-400 | 越低越好，0 = 打赢 |
| `boss_hp_min` | **每一局的真实最低血量** | **每局一个点，不平滑** | 0-400 | 能打进去多深，抖是正常的 |
| `boss_win` | 胜率 | 最近 **100 局** | 0-1 | 0.05 = 5% |

> `boss_hp_min` 每局写一个原始值，不做跨局平均。
> 想看单局真实值，把右上角 **Smoothing 拉到 0**（TB 默认 0.6 会把它抹平）。

## 二、当前奖励函数（每个奖励是什么意思）

| 事件 | 分值 | 说明 |
|---|---|---|
| 打 Boss 掉 1 血 | +2.0 × 血量系数 | 血量系数 = 1 + 3×(1−Boss 剩余血量比)，Boss 越残越值钱（x1 → x4） |
| 打小怪掉 1 血 | +1.0 | 小怪分量只有 Boss 一半 |
| 自己掉 1 血 | -8.0 | 挨打很贵，逼它学会防 |
| 死亡 | -300 | 一局死掉扣 300 |
| 打死 Boss | +800 | 一次性，但几乎摸不到 |
| 闪避 | +0.35/步 | Boss 在 160px 内、本步又没掉血 |
| 连续 8 步没造成伤害 | -0.3/步 | 逼它主动打，别绕圈 |
| 离 Boss > 220px / |dy| > 60 | -0.3/步 | 逼它靠近，别站着不动 |
| Boss 进入 crazy | +0.5 | 鼓励在危险阶段活下来 |

## 三、环境参数

- 观测：51 维 float
- 动作：12 个离散动作（上下左右/单拳/双拳/带方向拳/dash 左右）
- frameskip：3（一个决策 = 3 帧）
- 起点：第 10 关 Boss 关（SUNCHIPS），max_decisions = **3500**
- **ASSIST=off**：env 不再替模型做任何决策。历史 run（stgboss* / macboss1-4）
  全部是 ASSIST=on 训出来的，实测 33.5% 的决策被 env 改写
  （其中 26.4% 是距离 >220px 时模型动作被直接丢弃、强制自动走位）。
"""

writers = {}
last = {}
try:
    with open(STATE, "r", encoding="utf-8") as _f:
        last = {str(k): int(v) for k, v in json.load(_f).items()}
    print("resume state", last, flush=True)
except Exception:
    last = {}


def get_writer(run):
    if run not in writers:
        d = os.path.join(TB, run)
        os.makedirs(d, exist_ok=True)
        w = SummaryWriter(log_dir=d)
        w.add_text("指标说明", DOC_MD, 0)
        w.flush()
        writers[run] = w
        print(f"writer {run} -> {d}", flush=True)
    return writers[run]


def save_state():
    try:
        with open(STATE, "w", encoding="utf-8") as f:
            json.dump(last, f)
    except Exception:
        pass


def scan_metrics(run):
    """统计窗口聚合值。"""
    path = os.path.join(LOG, f"metrics_{run}.csv")
    if not os.path.exists(path):
        return
    prev = last.get(run, -1)
    try:
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return
    new = []
    for r in rows:
        try:
            ts = int(float(r["timestep"]))
        except Exception:
            continue
        if ts > prev:
            new.append((ts, r))
    if not new:
        return
    w = get_writer(run)
    for ts, r in new:
        for col, v in r.items():
            if col == "timestep" or col in EP_COLS:
                continue
            if v in ("", None):
                continue
            try:
                val = float(v)
            except Exception:
                continue
            w.add_scalar(col, val, ts)
    last[run] = new[-1][0]
    w.flush()
    save_state()
    print(f"{run}: metrics +{len(new)} rows -> ts={last[run]}", flush=True)


def scan_episodes(run):
    """每局一行的原始值：boss_hp_min 一个点 = 一局，不平滑。

    用「已处理行数」而不是 timestep 做游标，因为多 env 会同一 timestep 结束多局。
    """
    path = os.path.join(LOG, f"episodes_{run}.csv")
    if not os.path.exists(path):
        return
    key = "__epn__" + run
    try:
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return
    start = last.get(key, 0)
    if len(rows) <= start:
        return
    w = get_writer(run)
    added = 0
    for r in rows[start:]:
        try:
            ts = int(float(r["timestep"]))
            hpmin = float(r["boss_hp_min"])
        except Exception:
            continue
        w.add_scalar("boss_hp_min", hpmin, ts)
        added += 1
    last[key] = len(rows)
    w.flush()
    save_state()
    print(f"{run}: episodes +{added} -> n={len(rows)}", flush=True)


def scan():
    runs = set()
    for path in glob.glob(os.path.join(LOG, "metrics_*.csv")):
        runs.add(os.path.basename(path)[len("metrics_"):-4])
    for path in glob.glob(os.path.join(LOG, "episodes_*.csv")):
        runs.add(os.path.basename(path)[len("episodes_"):-4])
    for run in sorted(runs):
        if ONLY and run not in ONLY:
            continue
        scan_metrics(run)
        scan_episodes(run)


if __name__ == "__main__":
    print("tb_live start | runs=%s" % (ONLY or "ALL"), flush=True)
    while True:
        try:
            scan()
        except Exception as e:
            print("err", repr(e), flush=True)
        time.sleep(20)
