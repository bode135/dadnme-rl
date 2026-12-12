> **如果你是 Agent，请先阅读 [AGENT.md](./AGENT.md)，按指引安装并试跑小肥鱼。**

# dadnme-rl

用 PPO 训练智能体挑战《Dad ’n Me》（狂扁小朋友）第 10 关 Boss。仓库提供 Python 训练和评测代码、Gymnasium 适配器，以及一份可直接加载的 Stable-Baselines3 策略模型。

**离线推理无需游戏。** 训练与对战评测需要自行提供有权使用的兼容 Node.js 后端。本仓库不含游戏、反编译脚本、画面、音频或上游引擎。

## 模型表现

| 随附模型 | 开启环境辅助 | 关闭环境辅助 |
| --- | ---: | ---: |
| [rl-v1.0.0-boss99](models/README.md) | 99% | 63% |

表中是原实验环境的历史通关率。比较结果时请固定 `ASSIST`、`FAR_MODE`、采样方式和后端版本。后续无辅助 292/300 的成绩来自另一份续训权重，此处仅收录表中版本。

## 离线试跑

建议使用 Python 3.11 或 3.12 的独立虚拟环境。在仓库根目录执行，加载前请先[核对 SHA-256](models/README.md)。

```bash
python -m pip install -r requirements.txt
python -c "from stable_baselines3 import PPO; import numpy as np; m=PPO.load('models/rl-v1.0.0-boss99.zip',device='cpu'); print(m.observation_space,m.action_space); print(m.predict(np.zeros(51,dtype=np.float32),deterministic=True)[0])"
```

这里用全零观测验证推理接口。实际对战需要每一步的游戏状态。

## 接入自己的后端

将 `DADNME_SERVER_BIN` 设为后端入口的绝对路径，默认使用 PATH 中的 `node`。可用 `DADNME_NODE` 指定可执行文件。工作目录为入口文件所在目录的上一级。协议见 [Gymnasium 适配器](train/rl_env_node.py)。

| 请求 | 标准输入 | 标准输出 |
| --- | --- | --- |
| 重置 | ASCII `R` + 包含 `seed`、`cfg` 的单行 JSON + 换行 | 51 个小端 float32，共 204 字节 |
| 决策 | 3 字节，依次为 `0x53`、动作编号 0–11、frameskip | 204 字节观测 + 小端 float64 奖励 + 1 字节标志位 |

标志位的最低位表示结束，次低位表示推进。调试日志写入 stderr。观测顺序、归一化及动作含义也必须与训练环境一致。

以下示例使用 Bash。`--sample` 按策略分布采样，省略时取确定性动作。关闭辅助时将 `ASSIST` 设为 `off`。

```bash
export DADNME_SERVER_BIN=/absolute/path/to/dist-node/serverbin.mjs
export ASSIST=on FAR_MODE=respect_dir
python train/eval100.py --model models/rl-v1.0.0-boss99.zip --episodes 100 --sample
python train/train_ppo.py --workers 3 --start-ck 10 --max-ck 10 --god 0 --noclip 0 --heal -1 --run-name main --time-budget 900
```

训练输出到 `models/main/` 和 `logs/`。另开终端执行 `python train/tb_live.py`，再用 `tensorboard --logdir tb` 查看指标。可用 `DADNME_BASE` 更改输出根目录。

## 许可

原创训练和评测代码采用 [MIT](LICENSE)。[模型说明](models/README.md) 单独列出权重用途。游戏名称仅用于标识研究对象，相关权利归原权利人所有。本项目与游戏作者无隶属关系。
