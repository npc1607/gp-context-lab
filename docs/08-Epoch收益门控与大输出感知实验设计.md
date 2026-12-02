# 08 - Epoch 缓存击穿与净收益门控实验设计（源自 `gp.db` 真实长会话诊断）

> **来源项目**：[`gp`](https://github.com/npc1607/gp)（真实运行会话 `sess_918000`，2026-12-01）  
> **实验项目**：[`gp-context-lab`](https://github.com/npc1607/gp-context-lab)  
> **关联样本**：[`datasets/real_replay/suite_d_real_07_sess_918000.json`](https://github.com/npc1607/gp-context-lab/blob/main/datasets/real_replay/suite_d_real_07_sess_918000.json)  
> **约束原则**：先在 [`gp-context-lab`](https://github.com/npc1607/gp-context-lab) 完成建模、对照实验与消融验收；**实验指标通过前，不向 [`gp`](https://github.com/npc1607/gp) 主干移植任何策略改动**。

---

## 1. 生产现场发现的问题

在 `gp` 实际运行一次连续 **115 步 ReAct 自主编程/分析任务**（`sess_918000`，`230` 条消息，模型 `qoder / gmodel_latest`，上下文策略 `e4a_pr2`）后，联合分析 `context_metrics` 与 `quota_snapshots` 发现：

- 会话累计输入 `5,330,020 tokens`（其中 Prefix Cache 命中 `4,937,664`，总体命中率 `92.64%`），未命中输入 `392,356`，输出 `38,544`，峰值单次上下文 `93,767 tokens`，个人额度从 `1892` 消耗到 `2090 / 3000 cr`（**累计 `198.0 cr`**）。
- **单步消耗在后半程明显恶化**：前 42 步均耗 `1.19 cr/步`，Turn 43~68 均耗 `1.38 cr/步`，而最后 Turn 107~115 的 9 步飙升至 **`3.67 cr/步`（共 `+33.0 cr`）**。

### 关键异常：固定步长 Epoch 切换出现“省小亏大”的负收益缓存击穿

下表直接取自 `gp.db` `context_metrics` 实测值（默认 `epochStride = 16`, `minRecentToolTurns = 5`）：

| Epoch 切换点 | 遮罩条目变化 | 上下文实际缩减 | 当轮重建的未命中缓存 (`uncached_in`) | 性价比评估 |
| :--- | :--- | :--- | :--- | :--- |
| Turn 21 → 22 (`Epoch 0→1`) | `0 → 14` (+14) | `53,129 → 28,377` (**-24,752**) | `20,953` | 正收益（上下文腰斩） |
| Turn 37 → 38 (`Epoch 1→2`) | `14 → 29` (+15) | `46,221 → 23,260` (**-22,961**) | `15,836` | 正收益（上下文腰斩） |
| **Turn 71 → 72 (`Epoch 3→4`)** | `38 → 40` (+2) | `42,902 → 42,549` (**仅 -353**) | **`34,869`**（`cache_read` `41,664 → 7,680`） | **严重负收益** |
| Turn 87 → 88 (`Epoch 4→5`) | `40 → 55` (+15) | `65,835 → 48,897` (**-16,938**) | `41,473` | 收益勉强持平 |
| **Turn 107 → 108 (`Epoch 5→6`)** | `55 → 63` (+8) | `90,698 → 88,592` (**仅 -2,106**) | **`81,168`**（`cache_read` `90,368 → 7,424`） | **严重负收益** |

在 Turn 107~115 这 9 步里，全段未命中输入共 `86,872 tokens`，其中 **Turn 108 单轮缓存失效重建就占了 `81,168`（93.4%）**，直接导致该段均耗飙到 `3.67 cr/步`。

### 伴随现象：近期窗口内连续大工具输出抬高底座

- Turn 99、101、105、106 连续出现 4 次约 `8k tokens` 的大工具输出（`8,029` / `8,029` / `8,009` / `7,979`），它们停留在近期保留窗口内，导致上下文底座升至 `90k+`（约占 `128k` 窗口的 73%）。
- 此时新 Epoch 边界只吃进前面几条小工具结果（仅省 `2.1k`），却要让整段 `81k+` 的历史前缀失效重算。
- 同时该会话中 `ledger_active_cnt` 全程为 `0`、`recall_calls = 0`。

---

## 2. 根因定位

1. **盲目的固定步长触发**（[`gp/internal/agent/observation.go`](https://github.com/npc1607/gp/blob/main/internal/agent/observation.go#L81-L142) 中 `ApplyEpochObservationMaskingWithOffset`）：
   - 当前仅依据工具调用轮数 `globalFreezeTurn := (globalCutoffTurn / epochStride) * epochStride` 机械推进 Epoch，完全不估算：
     - 拟新增遮罩区间**实际可节省的 Token 数** `Δ_saved`；
     - 推进冻结边界将**击穿的已缓存前缀体量** `C_prefix`。
   - 当一个 Epoch 内多数是小体积工具调用（如短 grep / status / 小文件读）或只有 2 条超阈值工具结果时，切换收益远低于重算整段前缀的成本。
2. **固定步长与大输出膨胀脱节**：
   - 大输出（`~8k`）留在窗口内会迅速推高 `C_prefix`，而小输出区间推进 Epoch 又无法把底座压下来，最终出现“底座越来越重 × 缓存反复击穿”的放大效应。

---

## 3. 已同步到本实验仓的基线样本与现状

已将 `sess_918000` 脱敏导出为 [`datasets/real_replay/suite_d_real_07_sess_918000.json`](https://github.com/npc1607/gp-context-lab/blob/main/datasets/real_replay/suite_d_real_07_sess_918000.json)（230 条消息，6000 token_budget）。当前基线（`--epoch 16`）在该样本上的离线评测输出如下：

```text
B0   | SuiteD%=100.0% | TokDrop=0.0%  | CacheHit%=98.5% | CostDrop=0.0%  | p95=3.05ms
B1   | SuiteD%=0.0%   | TokDrop=89.6% | CacheHit%=56.5% | CostDrop=46.6% | p95=2.62ms
E4-A | SuiteD%=0.0%   | TokDrop=87.7% | CacheHit%=78.6% | CostDrop=63.6% | p95=2.03ms
```

（注：可见该样本同时暴露出 `E4-A` 在单步大输出/多跳证据下的 `SuiteD%` 召回盲区与 `CacheHit%` 下降空间。）

---

## 4. 待开展的实验设计与消融矩阵

建议在 [`internal/strategy/`](https://github.com/npc1607/gp-context-lab/blob/main/internal/strategy/experiments.go) 与 [`cmd/eval/`](https://github.com/npc1607/gp-context-lab/blob/main/cmd/eval/main.go) 中围绕以下假设设计对照实验，严禁针对单一样本硬编码：

### 实验组 A：Epoch 净收益门控（Savings-Gated Epoch）
- **核心公式**：当逻辑轮数达到 `epochStride` 检查点时，先统计待冻结区间 `[prevFreezeBoundary, candidateFreezeBoundary)` 的实际可节省 Token `Δ_saved`（原文 Token 减去占位符 Token），并估算当前已缓存前缀 `C_prefix`：
  - 若 `Δ_saved < max(MinEpochSavingsTokens, SavingsRatio * C_prefix)`（例如 `max(4096, 0.15 * C_prefix)`），且当前总上下文尚未逼近硬上限（如 `< 0.75 * contextWindow`），则**跳过本次 Epoch 冻结边界推进**，继续沿用 `prevFreezeBoundary` 保持 append-only 前缀稳定；
  - 仅当累积可省收益跨过阈值（或触发高水位安全阀）时才提交新 Epoch。
- **待扫参维度**：`MinEpochSavingsTokens ∈ {2048, 4096, 6144, 8192}`、`SavingsRatio ∈ {0.10, 0.15, 0.20}`。

### 实验组 B：超大工具输出分级 / 窗口感知
- 针对单条 `>= 4k~8k` tokens 的大工具输出，测试是否在超出一定年龄/轮次（如超过 2~3 步或当上下文总长突破 60k）时采用更激进的摘要/头尾保留 + `restore_observation` 引用，并与实验组 A 的收益门控正交组合，检验是否既压住底座又避免频繁击穿缓存。

### 实验组 C：统一评估基线（28 合成用例 + 7 真实回放轨迹）
所有候选策略必须在以下全部套件跑通对照（`E4-A` 原版 vs `E4-A-gated` vs `E4-A-gated+largeobs`）：
1. **28 个合成基准用例**（[`datasets/`](https://github.com/npc1607/gp-context-lab/tree/main/datasets) 中 `Suite A / B / C / D`）：验证多跳召回、过时约束污染与合成成本降幅无任何回退。
2. **7 条真实 `gp.db` 回放轨迹**（[`datasets/real_replay/`](https://github.com/npc1607/gp-context-lab/tree/main/datasets/real_replay) 下 `suite_d_real_01..07`）：重点对比 `CacheHit%`、`CostDrop`（[`internal/cache/simulator.go`](https://github.com/npc1607/gp-context-lab/blob/main/internal/cache/simulator.go) Anthropic 与 OpenAI 双计费模型）、`SuiteD%` 召回率与 `p95` 延迟。
3. **新增专门审计指标**：统计“负收益 Epoch 切换次数”（即 `Δ_saved < 0.10 * invalidatedPrefixTokens` 的次数），目标降至 **0 次**。

---

## 5. 移植回 `gp` 的准出门槛（Go / No-Go）

全部满足以下条件后再移植回 [`gp/internal/agent/observation.go`](https://github.com/npc1607/gp/blob/main/internal/agent/observation.go#L81-L142) 与 [`gp/internal/agent/compact.go`](https://github.com/npc1607/gp/blob/main/internal/agent/compact.go)：
1. **负收益 Epoch 切换归零**：在 [`datasets/real_replay/`](https://github.com/npc1607/gp-context-lab/tree/main/datasets/real_replay)（尤其是 [`suite_d_real_07_sess_918000.json`](https://github.com/npc1607/gp-context-lab/blob/main/datasets/real_replay/suite_d_real_07_sess_918000.json)）上不再出现类似 Turn 72 / Turn 108 的高代价低收益缓存击穿；
2. **真实轨迹成本与命中率双提升**：`CacheHit%` 与 `CostDrop` 均严格优于原固定 `epoch=16` 基线；
3. **召回与合成套件零回退**：28 个合成用例与真实轨迹 `SuiteD%` 召回率不低于当前 `E4-A` 基线，且 `p95 <= 5ms`；
4. **单元测试完备**：补充边界测试（小输出长链推迟切换、高水位强制兜底、跨压缩 `priorToolTurnOffset` 单调性等）。

---

## 6. 实验结论与准出评审（已完成，结果：**GO — 已合入 `gp`**）

已在 28 合成用例 + 7 条真实轨迹完成全量消融与 1D DP Oracle 下界对比（详见 [02 - 数学工具清单与选型论证](02-数学工具清单与选型论证.md) 工具 8–11）：
- **第一轮（原始分词口径，`HeavyTokens=3000`）**：7 条真实轨迹 `E4-Apex` 将 `Neg/Sw` 由 `14/159` 降至 `0/64`，`CacheHit%` 升至 `85.3%`，`CostDrop` 升至 `49.9%`，`SuiteD%` 升至 `69.2%`。
- **生产回流校准后（符号感知分词器对齐 `gp` + `HeavyTokens=2400`）**：
  - **28 合成用例（`--epoch 16`）**：`E4-Apex` 保持 `Suite A/B/C/D = 100.0%`，`Neg/Sw` 由 `E4-A` 的 `12/154` 降至 **`0/157`**，`CostDrop` 由 `35.9%` 升至 **`38.7%`**（距 `Oracle-Win-DP` `39.2%` 仅 `0.5pp`），`OAI-Dp` 由 `59.9%` 升至 **`62.8%`**，`p95 = 0.35ms`。
  - **7 条真实轨迹**：`E4-Apex` 将 `Neg/Sw` 由 `14/159` 降至 **`0/63`**，`CacheHit%` 由 `80.1%` 升至 **`84.3%`**（逼近 `Oracle-Win-DP` `87.0%`），`CostDrop` 由 `48.8%` 升至 **`52.7%`**，`SuiteD%` 由 `61.5%` 升至 **`66.7%`**，`p95 = 1.93ms`。
  - **`sess_918000` 单样本**：`E4-Apex` 将 `SuiteD%` 由 `0.0%` 提升至 **`33.3%`**，`CacheHit%` 由 `79.1%` 升至 **`81.3%`**，`CostDrop` 由 `67.4%` 升至 **`70.5%`**（距 `Oracle-Win-DP` `71.8%` 仅 `1.3pp`），`OAI-Dp = 83.7%`（超过 `Oracle-Win-DP` 的 `83.1%`），`Neg/Sw = 0/11`（`E4-A` 为 `2/28`），`p95 = 2.06ms`。

---

## 7. 生产仓 `gp` 移植落地与闭环校准回流（commits: `367ac8e`, `02fb5a9`, `e20e8c5`）

`E4-Apex` 已在 [`gp`](https://github.com/npc1607/gp) 主干完成三步合入（[`367ac8e`](https://github.com/npc1607/gp/commit/367ac8e)、[`02fb5a9`](https://github.com/npc1607/gp/commit/02fb5a9)、[`e20e8c5`](https://github.com/npc1607/gp/commit/e20e8c5)），并在真实生产会话 `sess_918000`（Qoder GLM-5.4 **180k** 异构窗口）完成端到端回放验证。生产实测反馈的 4 项关键物理规律已同步回流到本实验仓（[tokenizer.go](../internal/tokenizer/tokenizer.go)、[adaptive_epoch.go](../internal/strategy/adaptive_epoch.go)、[experiments.go](../internal/strategy/experiments.go)、[cmd/eval/main.go](../cmd/eval/main.go)）：

### 7.1 代码密度符号感知估算与 `HeavyTokens = 2400`
- **生产实测**：真实 API 对 Go/SQL/JSON 代码的压缩率仅 **`2.5~3.1 B/tok`**，旧 `bytes/4` 低估了 **20%~35%**（例如 `11,565B` 源码旧估算 `2,935`，实际增长 **`+4,209 tokens`**；`8KB` 文件实际增长 **`+2,550~3,223 tokens`**），导致旧 `HeavyTokens = 3000` 漏抓大量 `8KB` 代码文件。
- **回流校准**：参照 [`gp/internal/core/compaction/tokens.go`](https://github.com/npc1607/gp/blob/e20e8c5/internal/core/compaction/tokens.go) 将实验仓分词估算器更新为代码/符号感知加权（ASCII 词元 `4 B/tok`、空白 `6 B/tok`、ASCII 标点/代码符号按 **`3/4` token** 加权、非 ASCII 按 `2/3` 加权，按行边界隔离以保持严格前缀 LCP），并将 `E4-Apex` 默认 `HeavyTokens` 下修为 **`2400`**（严格高于 `1200` 负收益红线且稳定捕获 `8KB` 代码工具输出）。

### 7.2 闭环 `input_tokens` 边际 EMA 校准与 180k 高压验证
- **生产实测**：受上游隐藏提示词偏置与分词倍率差影响，生产中观测到 **`local est = 87,460` vs `API input_tokens = 116,660`**（边际 `token_scale = 1.1034`）。若不做闭环校准，计算出的 $\rho = 87{,}460 / 144{,}000 = 0.607$ 会被误判留在 Lyapunov 死区（小于等于 `0.70`），而校准后真实占用率 $\rho = 116{,}660 / 144{,}000 = \mathbf{0.810}$ 正常激活高压泄压曲线。
- **回流实验（7 条真实轨迹 `--ablate-calibration`）**：在仿真器加入偏置 + 边际倍率噪声（`bias=1500, scale=1.1034x` 与 `bias=2500, scale=1.25x`）后，开启闭环 EMA 校准（参照 [`gp/internal/agent/compact.go`](https://github.com/npc1607/gp/blob/e20e8c5/internal/agent/compact.go) `RecordObservedInputTokens` 与 [`gp/internal/agent/observation.go`](https://github.com/npc1607/gp/blob/e20e8c5/internal/agent/observation.go) `CalibrateContextTokens`）：
  - `scale=1.1034x` 下：`SuiteD%` 由 `66.7%` 升至 **`70.5%`**，`TokDrop` 由 `79.6%` 升至 **`81.2%`**，`OAIDp` 由 `71.5%` 升至 **`72.6%`**，`Neg/Sw = 0/84`；
  - `scale=1.25x` 下：`SuiteD%` 由 `66.7%` 升至 **`69.2%`**，`TokDrop` 升至 **`82.5%`**，`OAIDp` 升至 **`73.5%`**，证实闭环校准在高压下平滑恢复了泄压能力。

### 7.3 Turn 137 `TokenScale` 上跳导致“边界历史条目补折”消融
- **生产现象**：在 `sess_918000` 真实回放的 Turn 137，当 `TokenScale` 从 `1.0` 上跳至 `1.1034` 时，`[EpochCommitTurn, curBoundary)` 内 3 条原估值在临界带内的历史条目（`est = 2247 / 2394 / 2398 <= 2400`）乘以 `1.1034` 后越过 `2400` 被一次性补折，导致单步 `cache_read` 从 `120k` 短暂回落到 `93.9k`，随后自愈至 `99%`；且在连续 `37.3KB` 串行文件读取后，最终输入反而**净降 `6.6k` tokens** 并保持 **`99%` 缓存命中**。
- **回流消融对比（7 条真实轨迹全历史前缀模型 `TokenScale: 1.0 → 1.1034`）**：

| 重估模式 (`HeavyReevalMode`) | 平均 Prompt Tok | `CacheHit%` | `AntCostDrop` | `OAICostDrop` | 跳变步补折条数 (`RetroRefolds`) | 跳变步最大丢缓存 (`MaxDropToks`) | 跳变步最低命中 (`JumpHit%`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dynamic`（动态重算 `gp` 现状） | **27,025** | 95.8% | **38.7%** | **46.5%** | 4 | 5,256 | 63.7% |
| `frozen`（消费后单次冻结） | 27,599 | **96.0%** | 38.0% | 45.6% | **0** | **0** | **100.0%** |
| `hysteresis`（冻结 + 25% 迟滞带） | 27,599 | **96.0%** | 38.0% | 45.6% | **0** | **0** | **100.0%** |

- **工程权衡结论**：
  - 若剩余 Epoch 较长（超过 $12$ 步），`dynamic` 的一次性补折可在后续步骤摊销回本，总体 `CostDrop` 略高 `+0.7pp`（`38.7%` vs `38.0%`），即生产上观察到的“短暂跌至 93.9k 后自愈到 99% 且净降 6.6k”；
  - 若追求**绝对零 Epoch 内缓存抖动**（短剩余窗口或严格 SLA），实验仓推荐默认采用 `frozen`（或 `hysteresis` 仅在超 `+25%` 迟滞带 / $\rho \ge 0.88$ 高压时才允许补折），可完全消除单步 `JumpHit` 下探。
