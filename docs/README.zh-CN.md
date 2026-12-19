# ReplayMem

ReplayMem 是一个基于 LangGraph 的 Agent。遇到新情况时，它会查找过去成功的做法，再决定下一步怎么做。需要人工确认时，它可以先暂停，重启后从原来的位置继续。项目还包含一套可续跑的 ALFWorld 评测流程，用一张 RTX 5070 完成了 **3,553 局经验采集**和 **2,466 局评测**。

[![CI](https://github.com/zimingwu18/ReplayMem/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zimingwu18/ReplayMem/actions/workflows/ci.yml) [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](../LICENSE) [![Release v0.1.0](https://img.shields.io/badge/release-v0.1.0-purple)](https://github.com/zimingwu18/ReplayMem/releases/tag/v0.1.0)

[快速开始](#快速开始) · [Agent 记忆](#agent-记忆) · [状态与恢复](#状态与恢复) · [实验结果](#实验结果) · [技术报告](technical-report.md) · [English](../README.md)

![真实 Qwen 运行轨迹。读取处理卡并冲洗，寄送前保存检查点，新进程批准后完成寄送。](assets/resume-trace.zh-CN.png)

ReplayMem 用文本打包任务展示 Agent 如何检索经验、更新策略和跨进程继续执行。上图来自 RTX 5070 上的 [真实 Qwen 轨迹](../benchmarks/packing-resume.json)。[ALFWorld 单卡长跑](#alfworld-全量评测) 使用同一张显卡，完成 **6,019 局训练集轨迹采集与正式评估**，可按批次断点续跑。

## 快速开始

在解压后的源码根目录操作，使用 Python 3.11。首次运行用确定性模拟后端，无需显卡、权重或 API 密钥。

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux 或 macOS Bash**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

激活环境后依次运行。

```sh
python -m pip install -r requirements-graph.txt
python -m replaymem.graph_agent start --db results/packing.db --thread-id demo-01 --task eval-01 --backend fixture --mode gated --review-dispatch
python -m replaymem.graph_agent status --db results/packing.db --thread-id demo-01
python -m replaymem.graph_agent resume --db results/packing.db --thread-id demo-01 --approve
```

| 命令 | 预期输出 |
|---|---|
| `start` | 已处理完包裹，`environment.stage = 2`，`next = ["review"]`，等待批准 `dispatch alternate` |
| `status` | 从 SQLite 读出同一个等待审批的检查点 |
| `resume --approve` | 新进程继续寄送，得到 `status = "succeeded"`，保留完整的三步工具历史 |

再次演示时换一个 `thread_id`。如需验证拒绝路径，在新线程暂停后执行 `resume --reject`。

```sh
python -m replaymem.bench --runner graph --backend fixture --limit 6 --output results/graph-fixture.jsonl
python -m unittest discover -s tests -v
```

第一条运行四组共 24 局流程检查，每组成功 6 局。模拟后端的 token 字段为 `null`，重复评测时使用新输出文件名。第二条验证模拟寄送提交后立即强制退出的场景，恢复后只存在一条寄送回执。

## Agent 记忆

ReplayMem 从 12 条训练任务的成功轨迹建立只读经验库。开局静态检索按任务目标匹配整条轨迹。两个动态模式用当前观察匹配历史步骤，通过 Jaccard 相似度排序，再将观察和命中片段交给 Qwen 合成短期策略。下一次行动提示会附上这条策略。

按需刷新组首步跳过检索，后续只有在**观察变化且仍有预算**时才重新生成策略，其余步骤沿用已有策略。四组评测比较无记忆、开局静态检索、逐步刷新和按需刷新。

| 实测中 Agent 看到了什么 | 检索到的经验 | 传给行动模型的策略 |
|---|---|---|
| 花瓶的处理卡还没翻开 | 无 | 首步跳过刷新 |
| 卡片显示需要冲洗 | `train-00` | `rinse` |
| 冲洗完成，现场要求走备用寄送站 | `train-01` | `dispatch alternate` |

[真实 Qwen 轨迹](../benchmarks/packing-resume.json) 逐步记录了 `retrieved_ids`、`refresh_reason`、`strategy` 和工具动作。[检索与刷新逻辑](../replaymem/bench.py) · [LangGraph 策略节点](../replaymem/graph_agent.py)

## 状态与恢复

模型从当前观察选择动作。LangGraph 校验动作，决定是否刷新策略、是否等待审批，并路由到读卡、处理、寄送三个 LangChain 工具。

| 记录 | 解决的问题 |
|---|---|
| 成功轨迹库 | 跨任务复用经验。门控模式在观察变化且仍有预算时检索并生成新策略 |
| LangGraph 检查点 | 用 SQLite 文件和 `thread_id` 找回当前任务的环境、动作历史和待审批状态 |
| 工具操作回执 | 用稳定操作 ID 找回已提交的模拟结果，覆盖工具提交完成、图检查点尚未写入的故障窗口 |

回执机制适用于本地模拟环境。接入真实交易或寄送服务时，外部工具也需要支持自己的幂等机制。 [崩溃测试源码](../tests/test_graph_recovery.py)

<details>
<summary>展开查看执行图</summary>

![执行图展示策略刷新、动作校验、寄送审批、工具执行和终止条件](execution-flow.png)

</details>

## 实验结果

### 打包任务四组对照

在 RTX 5070 上用 Qwen3-4B-Instruct-2507 Q4_K_M 跑完四组共 **192 局**。每组使用相同的 48 个任务。token 包含输入和输出，评测关闭人工审批并使用内存 SQLite。

![四组每局平均 token。无记忆 240.7，开局静态检索 477.7，逐步刷新 540.4，按需刷新 437.3。](assets/memory-benchmark.zh-CN.png)

| 模式 | 成功数 | 平均请求 | 平均刷新 | 平均 token | P95 回合耗时 |
|---|---:|---:|---:|---:|---:|
| 无记忆 | 48/48 | 3 | 0 | 240.7 | 0.198 s |
| 开局静态检索 | 48/48 | 3 | 0 | 477.7 | 0.234 s |
| 逐步刷新 | 48/48 | 6 | 3 | 540.4 | 0.464 s |
| 按需刷新 | 48/48 | 5 | 2 | 437.3 | 0.354 s |

按需刷新相较逐步刷新少 **16.7% 请求、19.1% token**。四组均达到成功率上限，因此这批任务支持成本结论，成功率收益仍待验证。 [实验配置和汇总](../benchmarks/packing-graph-qwen-q4.json)

### 复跑真实模型

使用本地 [llama.cpp 服务](https://github.com/ggml-org/llama.cpp/releases/tag/b9000) 加载 [Qwen Q4_K_M 权重](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF)。将命令中的模型路径替换为实际文件。

```sh
llama-server -m /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --alias qwen-local --jinja -ngl 99 -c 8192 -np 1 --host 127.0.0.1 --port 8080
```

在另一个已激活虚拟环境的终端运行评测。测试连接可先加 `--limit 1`。本地服务要求鉴权时，从环境变量 `REPLAYMEM_API_KEY` 提供密钥。

```sh
python -m replaymem.bench --runner graph --backend openai --url http://127.0.0.1:8080/v1 --model qwen-local --output results/graph-qwen-q4.jsonl
```

### ALFWorld 全量评测

管线将 AdaMEM 运行器适配到 Windows 本地 CUDA 推理和 WSL2 官方游戏环境。固定任务清单和推理协议，按批校验任务 ID 与结果，原子写入完整批次。中断后从磁盘复用已完成批次，两个检索组共用同一份成功轨迹库。

| 阶段 | RTX 5070 单卡实测 |
|---|---|
| 轨迹采集与建库 | 在训练集执行 **3,553 局**，筛选 **849 条成功轨迹**建立检索索引 |
| 全量配对评测 | 覆盖官方 seen 140 个、unseen 134 个游戏，三种模式、三个种子，共 **2,466 局** |
| 长跑与恢复 | 落盘 **513 个完成批次**。从首个训练批次落盘到最终汇总跨约 **64.5 小时**，包含暂停与恢复 |

AdaMEM-LOW 在两个划分都优于 Synapse，分别高 **7.14** 和 **3.98 个百分点**。Unseen 上 LOW 相对无记忆净多成功 3 局，论文的完整排序未重现。 [本地协议与上游差异](alfworld.md) · [逐种子汇总](../benchmarks/alfworld-full-q4.json)

## 许可与引用

代码采用 [Apache License 2.0](../LICENSE)。ALFWorld 路径使用 [AdaMEM 上游代码](https://github.com/yunx-z/AdaMEM) 的本地适配版本。自建打包任务、门控策略与 LangGraph 恢复机制见 [技术报告](technical-report.md)。上游模型权重、数据和推理框架遵循各自的分发条件。 [AdaMEM 论文](https://proceedings.mlr.press/v306/zhang26cn.html)
