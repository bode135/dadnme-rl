# 帮用户装好小肥鱼

用户请你安装时，直接完成下载、校验、安装和试跑。用户只想了解项目时，回答问题即可。

## 1. 下载并校验

已有本仓库就从仓库根目录开始。否则将 `https://github.com/bode135/dadnme-rl.git` 克隆到可用的新目录并进入目录。模型已随仓库下载，保留 ZIP 原样。使用 Python 3.11 或 3.12，以下命令用 `python` 表示所选解释器。

```sh
python -c "import hashlib,pathlib,sys; p=pathlib.Path('models/rl-v1.0.0-boss99.zip'); sys.exit(0 if hashlib.sha256(p.read_bytes()).hexdigest()=='d29791bb6ed98696daf131b008cf417c779c6e0cc56c0e7c5020891e57317206' else 'Model checksum mismatch')"
```

若校验失败，停止加载并告知用户。仅加载可信来源的模型。

## 2. 安装并试跑

在项目内创建独立环境。已有本项目的环境时可以复用，保留用户的其他环境。

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "from stable_baselines3 import PPO; import numpy as np; m=PPO.load('models/rl-v1.0.0-boss99.zip',device='cpu'); a=int(m.predict(np.zeros(51,dtype=np.float32),deterministic=True)[0]); assert m.observation_space.shape==(51,) and m.action_space.n==12 and 0<=a<12; print('boss99 OK, action',a)"
```

Windows 把 `.venv/bin/python` 换成 `.\.venv\Scripts\python.exe`。已有 uv 时，前两步也可用 `uv venv --python 3.11 .venv` 和 `uv pip install -r requirements.txt`。任一步失败就先排查，别把下载成功当作试跑成功。

## 3. 根据用户的目标收尾

- 试跑成功后，简短报告安装目录、模型版本和实际输出的动作编号。这只小肥鱼是早期 `boss99`，全零观测只验证离线推理。
- 如果用户想看它打 Boss，且已提供可信、兼容的 Node.js 后端，按 [README 的后端说明](README.md#接入自己的后端) 设置 `DADNME_SERVER_BIN`，用同一环境执行 `python train/eval100.py --model models/rl-v1.0.0-boss99.zip --episodes 1 --sample`，报告真实结果。
- 没有后端时，说明还需要兼容的游戏环境。仓库不提供游戏本体、画面或双人陪玩功能。无需为安装启动训练。
