# gp-context-lab

> 面向 [`gp`（Go Coding Agent Harness）](https://github.com/npc1607/gp) 的**上下文权重计算、隐性关联发现与缓存友好型工作集（Working Set）实验项目**。

---

## 为什么开这个独立实验项目？

在长周期 Coding / 运维排查会话中，每次 LLM 请求把全量历史原封不动发给模型，会同时带来 **Token 成本爆炸、首字延迟升高、上下文腐烂（Context Rot）** 三个问题。

[`gp`](https://github.com/npc1607/gp) 此前已经通过 [`Observation-Masking与DTOC上下文防污染方案.md`](https://github.com/npc1607/gp/blob/main/docs/Observation-Masking与DTOC上下文防污染方案.md) 解决了第一层“**工具长输出膨胀**”问题（最近 5 轮原文保留 + 早期大输出折叠 + `restore_observation` 按需还原）。但在进一步演化到**百轮级、超长程自主编码任务**时，仍然存在三个未被解决的核心矛盾：

1. **隐性多跳关联发现缺失**：只靠时间滑窗或纯向量相似度，无法解决“**A 和 B 表面毫无字面交集，但通过文件依赖、符号调用链或中间决策实际强相关**”的问题。
2. **自然语言摘要漂移与无溯源**：[`compactor.go`](https://github.com/npc1607/gp/blob/main/internal/core/compaction/compactor.go) 在到达 `0.80 * contextWindow` 后将早期对话压成 5 段自然语言文本，存在约束漂移、冲突无法仲裁、无法回查原始 `entry_id` 的隐患。
3. **Prompt Caching 前缀击穿陷阱**：[`applyObservationMasking`](https://github.com/npc1607/gp/blob/main/internal/agent/observation.go) 每新增一轮工具调用都会将 `cutoffIdx` 向前推进一轮，相当于**每轮都在改写前缀中的历史消息**；同时如果动态召回片段插在稳定前缀前面，会反复击穿 KV / Prefix Cache，导致“省了 token 反而账单更贵”。

本项目旨在**不直接改动 `gp` 主干稳定性**的前提下，先独立完成：
- **数学工具选型与公式收敛**（纠偏常见直觉误区，如裸 Surprisal 陷阱、Hawkes 全局衰减率歧义、卡尔曼滤波错误类比）；
- **可量化对比实验设计与照妖镜基准集构建**；
- **消融实验（Ablation Study）验证达标后**，再将验证通过的算法模块合入 `gp`。

---

## 项目目录结构

```text
gp-context-lab/
├── README.md                              # 项目定位、实验结论与文档导航
├── go.mod                                 # 零外部依赖纯 Go 实验模块
├── cmd/
│   ├── eval/                              # Phase 2 离线评测 Runner（Layer 1 检索 + LCP 缓存仿真 + 延迟）
│   └── e2e/                               # Phase 3 真实 LLM 端到端评测（Layer 2 硬断言 + Layer 3 盲评 + 统计检验）
├── internal/
│   ├── algo/                              # PPR、热核扩散、ACT-R 幂律、Budgeted MMR / k-DPP、RRF、密度惩罚
│   ├── cache/                             # Prompt Caching LCP 仿真、双厂商计费模型与 1D 分段 DP Oracle 下界
│   ├── dataset/                           # 基准数据集加载与 Schema 校验
│   ├── index/                             # 代码分词 BM25、Hash N-Gram 向量、实体抽取（含小驼峰）、异构图
│   ├── judge/                             # Layer 2 正则门禁、Layer 3 引号接地盲评裁判、四象限、McNemar/Bootstrap
│   ├── ledger/                            # ContextLedger 结构化约束状态机与启发式/真值抽取器
│   ├── llm/                               # OpenAI / Anthropic / DeepSeek / Qcoder 客户端与本地磁盘缓存
│   ├── metrics/                           # Layer 1 召回/桥接/污染/冗余与耗时分位数统计
│   ├── report/                            # 汇总报表、负收益切换审计与 Go/No-Go 准出判定
│   ├── strategy/                          # B0~B2 基线、E1~E5 消融、E4-Clean/Gate/Mass/Apex 与闭环校准器
│   └── tokenizer/                         # 符号/代码密度感知分词估算（对齐 gp）与前缀一致子词切分
├── docs/
│   ├── 01-问题诊断与总体目标.md             # 基于 gp 源码的现状诊断、争议修正与 4 项量化硬目标
│   ├── 02-数学工具清单与选型论证.md         # 11 类数学工具（含 1D DP / Ski-Rental / Lyapunov / 重尾准入）
│   ├── 03-结构化工作集与防丢信息架构.md     # 不可变仓库 + 结构化约束账本 + 溯源回查协议设计
│   ├── 04-实验设计与评测基准.md             # 4 类测试套件、对照/消融实验、计费模型与验收门槛
│   ├── 05-打分与评判机制设计.md             # 三层评分架构（检索层 / 硬断言 / Atomic Rubric 裁判 + 归因四象限）
│   ├── 06-Go离线评测Runner架构设计.md        # Phase 2 纯 Go 离线评测 Runner 架构、接口与缓存仿真设计
│   ├── 07-实验结果与准出评审报告.md         # Phase 2/3 实测数据、敏感性/校准验证与审慎准出结论
│   └── 08-Epoch收益门控与大输出感知实验设计.md # E4-Apex 实验设计、1D DP 对比及 gp 生产回流校准报告
├── scripts/
│   └── export_gpdb.py                     # 从 ~/.gp/gp.db 脱敏导出真实长会话回放轨迹
├── learn/                                 # 面向后台开发的前置知识学习笔记（01~04 课）
└── datasets/                              # 28 个合成基准用例（Suite A/B/C/D）+ real_replay/（本地忽略导出）+ Schema
```

---

## 核心实验结论（`E4-Apex` 已完成准出验证并合入 `gp`）

在 **28 个合成基准用例**（Suite A 6 个、Suite B 11 个[含 5 个无显式关键词对抗用例]、Suite C 6 个、Suite D 5 个）与 **7 条真实 `gp.db` 长会话脱敏轨迹**（含生产异常长会话 `sess_918000`）上完成了离线仿真、1D 分段 DP 下界对比、闭环校准与生产回流消融，详表见 [**07 - 实验结果与准出评审报告**](docs/07-实验结果与准出评审报告.md) 与 [**08 - Epoch 收益门控与大输出感知实验设计**](docs/08-Epoch收益门控与大输出感知实验设计.md)。

### 1. 关键指标对比（符号感知分词器口径，`--extractor heuristic --epoch 16 --base-tools-tokens 1024`）

#### (a) 28 个合成用例（代表多跳召回、冲突防污染与高熵噪音过滤）

| 策略 | SuiteA% | Bridge% | SuiteB% | Contam% (`heur`/`oracle`) | SuiteC% | SuiteD% | CacheHit% | CostDrop (Ant) | OAI-Dp | Neg/Sw | p95 延迟 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0`（全量发送） | 100.0% | 100.0% | 100.0% | 91.7% / 91.7% | 100.0% | 100.0% | 95.9% | 0.0% | 0.0% | 0/0 | 0.92 ms |
| `B1`（诚实版 `gp` 旧基线） | 83.3% | 50.0% | 100.0% | 91.7% / 91.7% | 100.0% | 100.0% | 41.3% | -29.9% | 39.2% | 0/0 | 0.32 ms |
| `B2`（朴素 RAG） | 55.6% | 16.7% | 95.8% | 91.7% / — | 83.3% | 100.0% | 44.9% | -1.2% | 52.0% | 0/0 | 0.09 ms |
| `E4-A`（固定 Epoch=16） | 100.0% | 100.0% | 100.0% | 33.3% / **0.0%** | 100.0% | 100.0% | 78.8% | 35.9% | 59.9% | 12/154 | 0.31 ms |
| `E4-Gate`（Ski-Rental 门控） | 100.0% | 100.0% | 100.0% | 33.3% / **0.0%** | 100.0% | 100.0% | **80.7%** | 37.9% | 60.0% | **0/91** | 0.32 ms |
| **`E4-Apex`（推荐方案）** | **100.0%** | **100.0%** | **100.0%** | **33.3% / 0.0%** | **100.0%** | **100.0%** | 76.7% | **38.7%** | **62.8%** | **0/157** | **0.35 ms** |
| `Oracle-Win-DP`（理论下界） | — | — | — | — | — | — | 84.4% | 39.2% | 58.0% | 0/66 | — |

#### (b) 7 条真实 `gp.db` 长轨迹 & `sess_918000` 单样本（含 `~8k` 重尾与负收益缓存击穿复现）

| 策略 | 7 轨迹 `SuiteD%` | 7 轨迹 `CacheHit%` | 7 轨迹 `CostDrop` | 7 轨迹 `Neg/Sw` | `sess_918000` `SuiteD%` | `sess_918000` `CostDrop` | `sess_918000` `Neg/Sw` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0`（全量发送） | 100.0% | 98.2% | 0.0% | 0/0 | 100.0% | 0.0% | 0/0 |
| `B1`（诚实版） | 29.5% | 58.8% | 33.2% | 0/0 | 0.0% | 48.2% | 0/0 |
| `E4-A`（固定 Epoch=16） | 61.5% | 80.1% | 48.8% | 14/159 | 0.0% | 67.4% | 2/28 |
| `E4-Gate`（Ski-Rental + Lyapunov） | 61.5% | 82.0% | 51.1% | **0/91** | 0.0% | 66.7% | **0/16** |
| **`E4-Apex`（+ 重尾准入 + 显著提取）** | **66.7%** | **84.3%** | **52.7%** | **0/63** | **33.3%** | **70.5%**（OAI **83.7%**） | **0/11** |
| `Oracle-Win-DP`（1D DP 理论下界） | — | 87.0% | 60.4% | 0/58 | — | 71.8%（OAI 83.1%） | 0/10 |

### 2. 五条核心结论与生产校准边界声明

1. **用 2-竞争 Ski-Rental + Lyapunov 漂移替代固定步长（负收益切换清零）**：
   - 修复了 `E4-A` 单 Epoch 二次击穿问题，并以累计持有租金 $R \ge C_{\text{rebuild}} / P(\rho)$ 与硬防线 $\Delta_{\text{net}} \ge \max(2048, 0.12 L_{\text{inv}})$ 替代机械 `Epoch=16`，彻底杜绝 `sess_918000` Turn 72 / Turn 108 类高代价低收益缓存击穿（`Neg/Sw` 降至 **`0`**，28 用例与 `sess_918000` 成本降幅分别逼近 1D DP 理论下界 `0.5pp` 与 `1.3pp`）。
2. **重尾消费后折叠 + 查询显著段落提取突破高底座与召回盲区**：
   - 保留当步消费窗口后对 `> 2400 tokens` 重尾输出执行结构化头+锚点+尾折叠，并对超预算历史候选在活跃查询时提取查询显著原文片段（不覆写原向量以避免 MMR 自互斥），将 `sess_918000` 召回从 `0.0%` 提升至 `33.3%`。
3. **生产回流校准：代码密度加权 + 闭环 `input_tokens` 边际 EMA**：
   - `gp` 生产（[`367ac8e`](https://github.com/npc1607/gp/commit/367ac8e)、[`02fb5a9`](https://github.com/npc1607/gp/commit/02fb5a9)、[`e20e8c5`](https://github.com/npc1607/gp/commit/e20e8c5)，Qoder GLM-5.4 180k）实测 Go/SQL/JSON 密度仅 `2.5~3.1 B/tok`，`bytes/4` 低估 20%~35% 且存在上游提示词偏置（`87,460` vs `116,660`，边际 `TokenScale=1.1034`）。实验仓已对齐符号感知分词（ASCII 标点 `3/4` 加权）、默认 `HeavyTokens=2400`，并引入 `TokenCalibrator` 与 `HeavyModeFrozen/Hysteresis` 消融验证（避免 `TokenScale` 上跳触发边界历史条目一次性补折抖动）。
4. **启发式关键词抽取不可用于生产（`0%` 污染率需降级）**：
   - 在含隐晦变更用例（`suite_b_07`–`11`）上 `HeuristicExtractor` 污染率为 `33.3%–41.7%`，而输入准确状态事件时（`--extractor oracle`）为 **`0.0%`**。生产中 `ContextLedger` 必须由 **结构化 LLM 提取或显式工具调用** 维护。
5. **诚实基线与前置布局优势**：
   - 在 `Epoch=16` 下，将动态 `WorkingSet` 置于 `EpochRecentWindow` 之前的 `E4-A` 布局全档位优于后置 `E4-B`（`78.8%` vs `73.4%` 缓存命中，7 条真实轨迹 `80.1%` vs `51.5%`）。

---

## 快速复现运行

```bash
# 1. 运行全部单元测试（算法、1D DP 下界、符号感知分词、缓存 LCP 仿真、闭环校准与策略边界测试）
go test -v ./...

# 2. 运行 28 个合成基准用例全策略对照（含 Oracle-Win-DP 与 Oracle-Prefix-DP 下界）
go run ./cmd/eval --datasets ./datasets --strategies all --extractor heuristic --epoch 16 --base-tools-tokens 1024

# 3. 导出本地 ~/.gp/gp.db 真实长会话并运行真实轨迹回放、超参敏感性扫描与校准/补折消融
python3 scripts/export_gpdb.py
go run ./cmd/eval --datasets ./datasets/real_replay --strategies all --epoch 16 --base-tools-tokens 1024
go run ./cmd/eval --datasets ./datasets/real_replay --sweep-adaptive --epoch 16 --base-tools-tokens 1024
go run ./cmd/eval --datasets ./datasets/real_replay --ablate-calibration --epoch 16 --base-tools-tokens 1024

# 4. 运行 Phase 3 端到端评测（支持 mock 零成本演练，或接入 deepseek/openai/anthropic/qcoder）
go run ./cmd/e2e --provider mock --strategies B0,B1,B2,E4-A,E4-B
```

---

## 文档阅读顺序

1. [**01 - 问题诊断与总体目标**](docs/01-问题诊断与总体目标.md)：对齐“我们要解决什么问题”“吸收了哪些理论纠偏”“实验成功的 4 条量化标准是什么”。
2. [**02 - 数学工具清单与选型论证**](docs/02-数学工具清单与选型论证.md)：系统梳理 11 类数学工具（PPR、热核扩散、Budgeted MMR / k-DPP、ACT-R、信息增益+RRF、前缀稳定性背包、1D 分段 DP 下界、2-竞争 Ski-Rental 门控、Lyapunov 压力漂移、重尾准入与显著段落提取）的公式与反直觉陷阱。
3. [**03 - 结构化工作集与防丢信息架构**](docs/03-结构化工作集与防丢信息架构.md)：说明如何用 `结构化 JSON 约束账本 + entry_id 溯源指针 + 外置回查工具` 替代脆弱的自然语言摘要，并与 `gp` 的 `SessionTree` / `SQLite` 对接。
4. [**04 - 实验设计与评测基准**](docs/04-实验设计与评测基准.md)：给出可直接落地的对照实验矩阵（含 Prompt Caching 拼接顺序 A/B 实验与负对照验证）。
5. [**05 - 打分与评判机制设计**](docs/05-打分与评判机制设计.md)：定义“确定性检索评分 + 回答硬断言一票否决 + Atomic Rubric 盲评裁判 + 归因四象限”的完整评判标准，解决 LLM-as-a-Judge 漂移与阶段混淆问题。
6. [**06 - Phase 2 Go 离线评测 Runner 架构设计**](docs/06-Go离线评测Runner架构设计.md)：定义纯 Go 离线评测器的包结构、`ContextStrategy` 接口、逐轮 LCP 缓存仿真、双模式抽取防泄露及性能优化设计。
7. [**07 - 实验结果与准出评审报告**](docs/07-实验结果与准出评审报告.md)：汇总 28 个基准用例与早期 6 条真实轨迹在诚实 `B1`、`Epoch` 敏感性曲线、Tokenizer 校准、隐晦对抗集及 DeepSeek-Chat 端到端下的完整实测。
8. [**08 - Epoch 收益门控与大输出感知实验设计**](docs/08-Epoch收益门控与大输出感知实验设计.md)：记录 `sess_918000` 生产痛点定位、`E4-Apex` 消融准出对比，以及合入 `gp`（`367ac8e` / `02fb5a9` / `e20e8c5`）后的闭环校准与边界补折回流数据。
