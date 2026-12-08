# 数学与数据契约规范 · asphalt_mixer_feats

## 1. 传感器流与特征契约字段定义

| 字段名 | 类型 | 物理单位与合理范围 | 所属生成代别 |
|---|---|---|---|
| `fines_0075_pct` | `float` | `0.075 mm` 筛孔通过率（`%`，`[0.0, 25.0]`） | `v3`（`v1`: `fines_band`，`v2`: `agg_0075`） |
| `mid_236_pct` | `float` | `2.36 mm` 筛孔通过率（`%`，`[0.0, 75.0]`） | `v3`（`v1`: `mid_band`，`v2`: `agg_236`） |
| `coarse_475_pct` | `float` | `4.75 mm` 筛孔通过率（`%`，`[0.0, 95.0]`） | `v3`（`v1`: `coarse_band`，`v2`: `agg_475`） |
| `bitumen_ratio` | `float` | 沥青油石比小数（`[0.01, 0.12]`） | `v3`（`v1`: `bitumen_band`，`v2`: `asphalt_pct / 100`） |
| `discharge_temp_c` | `float` | 混合料出料红外测温（`°C`，`[60.0, 260.0]`） | `v3`（`v1`: `temp_tier`，`v2`: `ir_temp_c`） |
| `mixer_current_a` | `float` | 拌合锅主电机电流（`A`，`[0.0, 650.0]`） | `v3`（`v1`: `current_band`，`v2`: `pot_amp`） |

## 2. 核心数学与算子规约

### 2.1 因果时间截断规约

对每条原始遥测记录 $r$ 与决策时刻 $t_{\text{dec}}$：
1. 统一解析为 UTC 秒级时间戳 $t_{\text{evt}} = \text{UTC}(r.\text{event\_ts})$；
2. 仅当 $t_{\text{evt}} \le \min(t_{\text{dec}}, \text{UTC}(r.\text{decision\_ts}))$ 时保留该帧，否则计入 `rejected_frame_ids` 并附带 `FUTURE_EVENT_TRUNCATED`；
3. 若载荷包含 `compaction_density`、`post_paving_voids`、`core_sample_grade`、`marshall_stability_kn` 或任意 `future_*` 键，则无条件剥离并记录 `FUTURE_LABEL_STRIPPED`。

### 2.2 Welford 单趟归约与 Chan 并行归并

给定样本序列 $\{x_1, \dots, x_n\}$，初值 $\mu_0 = 0, M_{2,0} = 0$：
$$\delta_k = x_k - \mu_{k-1}, \quad \mu_k = \mu_{k-1} + \frac{\delta_k}{k}, \quad M_{2,k} = M_{2,k-1} + \delta_k (x_k - \mu_k)$$
总体方差 $\sigma^2 = \max(0, M_{2,n} / n)$。对标准化输出：
$$z_i = \begin{cases} 0.0, & \text{if } x_{\max} = x_{\min} \text{ or } M_{2,n} \le 10^{-18} \\ \dfrac{x_i - \mu_n}{\sqrt{\sigma^2 + \varepsilon}}, & \text{otherwise } (\varepsilon = 10^{-12}) \end{cases}$$
对两个独立分片状态 $(n_A, \mu_A, M_{2,A})$ 与 $(n_B, \mu_B, M_{2,B})$：
$$n = n_A + n_B, \quad \Delta = \mu_B - \mu_A, \quad \mu = \mu_A + \Delta \frac{n_B}{n}, \quad M_2 = M_{2,A} + M_{2,B} + \Delta^2 \frac{n_A n_B}{n}$$

### 2.3 三级红外断流优先级仲裁

来源优先级固定为：`live_sensor (0) < nearest_valid (1) < unit_sliding_baseline (2) < plant_global_default (3)`。
其中 `nearest_valid` 须同时满足 $0 \le t_{\text{dec}} - t_{\text{cand}} \le L_{\max}$（默认 $45\text{ s}$），超时或超前候选均被拒绝；所有合法候选按 `(priority, lag_s, source, value)` 字典序择小胜出，保证结果与候选输入顺序无关。

### 2.3b 因果料仓滑窗兜底与选源（探头突断 + 料仓切换）

对机台 $u$、料仓 $s$、通道 $f$ 各自维护一条有界滑窗 $W_{u,s,f}$，仅在有效帧到达时追加读数。决策时点 $t_{\text{dec}}$ 的采信规则：

1. **因果截断**：仅当 $t_{\text{evt}} \le t_{\text{dec}}$ 的读数可进入候选，$t_{\text{evt}} > t_{\text{dec}}$ 的读数记 `FUTURE_READING_REJECTED`，杜绝未来泄漏；
2. **超龄淘汰**：因果读数中满足 $t_{\text{dec}} - t_{\text{evt}} > A_{\max}$（`max_reading_age_s`，默认 $120\text{ s}$）者记 `READING_OVER_AGE_REJECTED` 并剔除；
3. **三帧门槛**：剩余新鲜读数数量 $n_{\text{fresh}} < N_{\min}$（`min_window_frames`，默认 $3$）时，整条窗口记 `WINDOW_INELIGIBLE_NO_FALLBACK` 并淘汰，**禁止用不足三帧或超龄窗口兜底，也不得伪造窗口值**；
4. **料仓隔离**：滑窗按 `(mixer_id, silo_id)` 物理分区，任何显式候选若 `silo_id` 与决策料仓不一致，一律记 `CROSS_SILO_READING_REJECTED`。断流前刚切换料仓时，旧仓读数因此在结构上无法进入新料，系统不会把上一仓带进来；
5. **选源裁定**：窗口合格时优先 `causal_nearest_valid`（最新同仓读数，保留真实升温趋势），其次 `causal_window_baseline`（新鲜读数均值）；窗口淘汰时降级 `unit_sliding_baseline` → `plant_global_default`，保证链路可终止。全序键仍为 `(priority, lag_s, source, value)`，与候选顺序、入库顺序均无关。

**重试快照与契约失效**：首次裁定为每个断流通道签发 `RetryToken`，冻结当时的因果读数集合（`window_digest`）、请求输入（`request_digest`）、胜出源与数值。重试必须在冻结快照上重放：契约换版导致 `config_hash` 不一致记 `RETRY_CONTRACT_VERSION_CHANGED`，快照被篡改记 `RETRY_SNAPSHOT_TAMPERED`，重放选源或数值变化记 `RETRY_SOURCE_SWITCHED`，一律拒绝，**重试不得改换滑窗快照与选源**。契约发布/回滚广播失效时清空决策缓存与全部重试令牌。

### 2.4 拼批掩码隔离与批不变性

对批内第 $b$ 条样本序列 $\{(x_{b,t}, m_{b,t})\}_{t=1}^{T}$，所有统计量仅对 $m_{b,t} = \text{True}$ 的步长集合 $V_b$ 独立归约，填充槽位 $m_{b,t} = \text{False}$ 即使填充极端值也不参与任何加权或最大/方差计算，满足：
$$\max_{b, j} \left| F_{\text{single}}(x_b)_j - F_{\text{batch}}(X, M)_{b,j} \right| < 10^{-6}$$
若 $V_b = \emptyset$（全掩码行），显式置 `all_masked = true` 并输出全零向量。

### 2.5 分布漂移 PSI / JS 散度与空正样本安全评估

对分箱概率向量 $p_{\text{base}}$ 与 $p_{\text{curr}}$（经 $\varepsilon = 10^{-6}$ 平滑后归一化使 $\sum p_i = 1$）：
$$\text{PSI} = \sum_{i} (p_{\text{curr},i} - p_{\text{base},i}) \ln \frac{p_{\text{curr},i}}{p_{\text{base},i}}, \quad \text{JS} = \frac{1}{2} \sum_{i} \left( p_{\text{base},i} \log_2 \frac{p_{\text{base},i}}{m_i} + p_{\text{curr},i} \log_2 \frac{p_{\text{curr},i}}{m_i} \right)$$
其中 $m_i = \frac{1}{2}(p_{\text{base},i} + p_{\text{curr},i})$。当基线与当前序列均退化为同一常数时，显式标记 `is_zero_variance = true` 且 $\text{PSI} = 0.0, \text{JS} = 0.0$。

对告警二分类评估，若 $TP + FN = 0$（空正样本集），`empty_positive_set = true`、`recall = null`、`recall_status = "EMPTY_POSITIVE_SET"`；若 $TP + FP = 0$，则 `precision = null`、`precision_status = "NO_POSITIVE_PREDICTIONS"`，禁止 `0/0` 异常或伪造 `1.0`。

### 2.6 SQLite WAL 乐观锁与 SHA-256 哈希链

契约发布与回滚在 `BEGIN IMMEDIATE` 事务中校验 `expected_version == active_version`；提交后递增 `version` 并计算 16 位十六进制 `config_hash`，同步广播失效 `bitumen_schema_bridge`、`pyrometer_outage_mux`、`paving_feat_audit` 缓存。审计链第 $k$ 条记录满足：
$$H_k = \text{SHA256}(\text{seq}_k \,\|\, \text{event\_ts}_k \,\|\, \text{station\_id}_k \,\|\, \text{mixer\_id}_k \,\|\, \text{config\_hash}_k \,\|\, \text{frame\_digest}_k \,\|\, H_{k-1})$$
其中 $H_0 = 0^{64}$。
