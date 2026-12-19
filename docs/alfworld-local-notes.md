# ALFWorld 原环境小规模复现

实验使用 AdaMEM 上游提交 `4ea93e239f8dbec2fa6013a28bc8555419037e12`、ALFWorld 0.4.2 和 TextWorld 1.8.0。官方任务在 Ubuntu 22.04 WSL2 中执行，Windows 上的 RTX 5070 运行 llama.cpp b9000。训练和评估清单按任务类型分层，以种子 42 对任务 ID 稳定排序。每类分别选 3 个训练任务和 2 个未见评估任务。

## 原始环境和数据布局

- WSL 依赖位于 `~/.cache/replaymem-alfworld/env`，CPU 版 PyTorch 2.6.0 和 torchvision 0.21.0 位于同一缓存的 `torch` 子目录。
- [官方任务和 PDDL 源](https://github.com/alfworld/alfworld/releases)以三个发布压缩包安装到缓存的 `data` 子目录。文件为 `json_2.1.1_json.zip`、`json_2.1.1_pddl.zip` 和 `json_2.1.3_tw-pddl.zip`。
- `.build/alfworld/embedding.gguf` 是 [Qwen3-Embedding-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF)。生成使用 `.build/qwen.gguf` 中的 Qwen3-4B-Instruct-2507 Q4_K_M。两者都经 llama.cpp CUDA 提供服务。
- 两种检索使用同一批先前从训练集采集到的成功轨迹。Synapse 构建回合级索引，LOW 构建步骤级索引。模型温度 0.7，top-k 为 1，历史保留 16 步，单回合上限 50 步，动作和策略生成各限制为 256 token。

## 在本机复跑

在工作区打开三个终端。启动 Windows GPU 服务与 WSL 回环转接。

```powershell
python replaymem/alfworld/serve.py
```

```powershell
wsl -d Ubuntu-22.04 -- python3 replaymem/alfworld/bridge.py 127.0.0.1 .build/alfworld/stop-servers.flag
```

服务进程通过共享的 `.build/alfworld/stop-servers.flag` 退出。复跑前移走这枚标记。两个后端分别监听 8001 和 8002。当前实验使用相同程序绑定 WSL 主机接口，通过 Windows curl 互操作回到宿主机。

在 WSL 工作区中运行评测。首次建立实验副本和任务清单的命令如下。已经存在的副本和清单可以直接复用。

```bash
python3 -m replaymem.prepare_alfworld patch .scratch-upstream .build/alfworld/adamem-final
python3 -m replaymem.prepare_alfworld manifest \
  "$HOME/.cache/replaymem-alfworld/data/json_2.1.1" .build/alfworld/games.json
bash replaymem/alfworld/run.sh smoke
bash replaymem/alfworld/run.sh train
```

用本次训练输出的绝对轨迹路径建索引，随后运行三组对照。

```bash
bash replaymem/alfworld/run.sh index /path/to/traj_train_..._train18.json
bash replaymem/alfworld/run.sh eval ""
bash replaymem/alfworld/run.sh eval synapse
bash replaymem/alfworld/run.sh eval adamem-low
```

日志目录为 `.build/alfworld/adamem-final/logs/alfworld/Qwen_Qwen3-4B-Instruct-2507`。上游不会覆盖已有轨迹。重复跑时保存新原始文件，并按本次运行标记汇总。

## 上游兼容修改

实验副本保留官方任务状态、动作、终止与成功判定，沿用上游的策略复用、刷新判断和 HNSW 查询。单机顺序执行代替了 Ray 调度。补齐固定游戏清单、逐局 ID、上游 LOW 的历史变量引用、Synapse 的开局检索与重复注入、训练轨迹路径和 token 用量记录。为了兼容本机 GGUF 的聊天模板，三组共享简短理由标签并优先输出规定字段。上游提示中的特殊 `<think>` 标签在当前 llama.cpp 配置下会使模型立即停止。

原文使用完整未见划分的 134 项任务、每组 3 次运行和 1596 条成功训练轨迹。原文设置的嵌入模型为 Qwen3-Embedding-4B，最大生成长度为 2048。对照时应报告本机分子和分母，百分点差值为描述统计。这个小样本的单个任务占 8.3 个百分点。[AdaMEM 论文表 1 和附录 A](https://arxiv.org/pdf/2606.05684)
