# 【2192】交付物逐项对照（SOP §4.2）

> 工单原文条目一律**照抄**，不改写、不合并、不概括。
> 工单没有独立【交付物】之外的清单节，但 description 的【Scope】里带数量词与列举格式的句子
> （指标名单、bootstrap 参数、分组规则）按交付物条目处理——那正是客户会逐项核对的东西。

## A. 【Deliverables】一节的原文条目

| # | 工单原文条目 | 证据（文件 / 测试名 / 说明段） | 状态 |
|---|---|---|---|
| 1 | `Evaluation script` | `cal/eval_match.py`（CLI + 报告装配，374 行）、`cal/metrics.py`（299 行，全部指标定义）、`cal/bootstrap.py`（251 行，按需求卡聚类的 bootstrap）。§1 Quick start 给出运行命令行 | 有 |
| 2 | `JSON output sample` | `sample_output/metrics.json`（真实跑出来的产物，非手写）。`tests/test_sample_output_matches_acs.py::test_sample_output_is_regenerable_and_byte_stable` 在临时目录重放 fixture 生成器 + 重跑 CLI，再与入库文件比 sha256 全等——样例不会与实现漂移。另有四条测试直接读这份样例核 AC（每个指标都有区间、`demand` 组只有 `n`、存在 NDCG 为 null 的卡、seed/resamples 被回写） | 有 |
| 3 | `unit tests` | `tests/` 9 个文件、**94 个测试**（`python -m pytest --collect-only -q` 计数：bootstrap 11 / exposure 17 / gini 12 / hand_sample 7 / semantics 17 / ndcg 7 / sample_output 5 / subgroup 6 / validation+cli 12）。AC 对应见 README §9 | 有 |
| 4 | `README with metric definitions` | `README.md` §2 Metric definitions（含 gain = 2^rel − 1、discount、idcg=0 → null 的理由）；§4 三条政策决定；§7 对接点 | 有 |

## B. 【Scope】里列举的指标（客户会逐项核对）

| # | 工单原文条目 | 证据 | 状态 |
|---|---|---|---|
| 5 | `Precision@5, Precision@10 (relevance ≥ 2 is considered relevant)` | `cal/metrics.py: precision_at_k`，阈值是命名常量 `RELEVANT_AT = 2`；`tests/test_metric_semantics.py::test_precision_relevant_threshold_is_two` | 有 |
| 6 | `NDCG@10 (graded relevance, gain = 2^rel − 1)` | `cal/metrics.py: gain / discount / dcg_at_k / idcg_at_k / ndcg_at_k`；`tests/test_ndcg_hand_computed.py` 的期望值由 60 位 `Decimal` 逐秩手算后写成字面量，不由实现生成 | 有 |
| 7 | `MRR` | `cal/metrics.py: reciprocal_rank`；`tests/test_metric_semantics.py::test_mrr_first_relevant_only` / `test_mrr_ignores_later_relevant_candidates` | 有 |
| 8 | `estimated review adoption rate (proportion of candidates above the display threshold with relevance ≥ 2)` | `cal/metrics.py: review_adoption_rate`。阈值**不是**本模块常量——它是展示策略，由 replay 文档携带并传参进来。`test_adoption_threshold_comes_from_the_document`（同一组候选在不同阈值下结果不同）、`test_adoption_threshold_is_inclusive`、`test_adoption_empty_denominator_is_none`（分母为空返回 `None` 而非 0） | 有 |
| 9 | `supply coverage rate (proportion of all candidate enterprises that have appeared in the top 10)` | `cal/metrics.py: supply_coverage(top10_ids, candidate_ids)`；候选池是 replay 文档的 `enterprises` 节（`eval_match.py:56` 校验其存在，`cal/metrics.py: recommendation_counts` 保留零曝光企业），所以「一次都没出现」也计在分母里。`tests/test_exposure_metrics.py::test_coverage_*` 四条 | 有 |
| 10 | `exposure Gini coefficient` | `cal/metrics.py: gini`（O(n²) 双和式）与 `cal/bootstrap.py: gini_sorted`（O(n log n) 闭式）两条实现；`tests/test_gini_uniform_is_zero.py` 用 `== 0.0` 恒等式而非近似比较，并在 `test_gini_sorted_is_exactly_zero_for_uniform_non_integer_counts` 里对**同一组**非整数均匀向量（`[1/3]*7`、`[0.1]*9`、`[2.5]*4`、`[1/7]*23`）同时钉两个实现。实测记录：闭式在无守卫时对 `[1/3]*7` 给 `-2.220446049250313e-16`、对 `[0.1]*9` 给 `+2.220446049250313e-16`——报告里出现负的基尼不是舍入细节，是不可能值；整数向量恰好精确抵消，所以只测整数会漏掉这个缺陷 | 有 |
| 11 | `head concentration (exposure share of the top 10% of enterprises by recommendation count)` | `cal/metrics.py: head_concentration`，比例常量 `HEAD_SHARE`；取整规则由 `tests/test_exposure_metrics.py::test_head_grows_to_two_at_eleven_enterprises`（11 家时头部取 2 家）与 `test_head_concentration_is_independent_of_dict_order` 钉住 | 有 |
| 12 | `new-member exposure share (enterprises within 90 days of joining)` | `cal/metrics.py: new_member_exposure_share`，窗口常量 `NEW_MEMBER_DAYS = 90`；`tests/test_exposure_metrics.py::test_new_member_window_is_inclusive_at_ninety_days`（tenure 90 计入、91 不计）、`test_negative_tenure_is_never_counted_as_new`、`test_missing_join_date_contributes_nothing` | 有 |
| 13 | `All metrics shall report bootstrap 95% confidence intervals (resample 1,000 times grouped by requirement card, with a fixed seed)` | `cal/bootstrap.py`：`RESAMPLES = 1000`、`SEED = 20261204`、`CI_LOW_PCT / CI_HIGH_PCT = 2.5 / 97.5`，重采样单元是 `card` 而非 row。`tests/test_bootstrap_determinism.py::test_resample_count_is_one_thousand_by_default` / `test_seed_is_echoed_into_the_output` / `test_same_seed_same_interval_different_process` / `test_different_seed_changes_the_interval_but_not_the_point_estimate` / `test_resampling_unit_is_the_card_not_the_row` | 有 |
| 14 | `reported in subgroups by requirement type (if a subgroup has fewer than 30 samples, report only the sample size)` | `cal/eval_match.py: subgroup_blocks`；`tests/test_small_subgroup_reports_count_only.py` 六条：阈值常量 30、29 卡组只出样本数、30 卡组出全量指标、小组里不得漏出任何数值、边界按**卡数**而非候选数、小组暴露 `n_rows` 供审计 | 有 |
| 15 | `Evaluation results are written only to the calibration run record pending review; no online configuration is modified and no external notifications are sent` | `cal/eval_match.py` 的 run-record port（`RunRecordPort` 协议 + `LocalRunRecord` 进程内 double）：`--record` 才写，且 `write_pending_review` 对 `state != "pending_review"` 的行直接 `raise`——「只写待审核行」是实现里的强制检查，不是注释。`tests/test_validation_and_cli.py::test_cli_record_flag_writes_a_pending_review_row` 验证产出行。**没有网络调用面**：`cal/` 不 import 任何 http/socket 库（这一条靠代码结构保证，见 D 节的坦白） | 有 |
| 16 | `No monetary calculations are involved` | `cal/` 里没有任何金额字段或分/元换算；AC 与测试都不涉及货币 | 有（不适用即无） |
| 17 | `Only fictional data or de-identified snapshots are used` | `fixtures/generate_fixtures.py` 生成全部 `ent-0042` / `card-0042` / 日期；`python fixtures/generate_fixtures.py` 逐字节重放，所以审核者不必相信入库的 blob | 有 |

## C. 反向再读：交付出去的每个文件都能指回某一条

| 文件 | 指向条目 |
|---|---|
| `cal/{metrics,bootstrap,eval_match}.py` | A1、B5–B14 |
| `fixtures/*`（含生成脚本） | B17、AC1 |
| `sample_output/metrics.json` | A2 |
| `tests/*` | A3、AC1–AC3 |
| `README.md` | A4 |
| `scripts/mutcheck.py` | SOP §4.4 反向验证（非工单条目，见下方说明） |
| `audit/*` | SOP §4.4 / §4.7 证据（非工单条目） |
| `requirements.txt`、`pytest.ini` | 支撑「审核方 clone 后能直接跑」 |

**多余物说明**：`scripts/mutcheck.py` 与 `audit/` 不在工单【交付物】清单里，是 SOP §4.4/§4.7 的
硬要求（「测试真能拦住缺陷」这条 AC 没写但闸门要）。保留，并在 README §10 说明其用途，
避免审核方问「这是什么」。

`fixtures/__init__.py` 是空文件，只为了让 `fixtures.hand_sample` 能被测试导入；
`conftest.py` 只把工单目录塞进 `sys.path`。两者都不是产物，是运行前提。

## D. 自查时发现的问题与处置

这一节是自查的实际产出，不是走过场。三条是**这张表自己写错**后被代码回读推翻的，
说明「凭印象写证据」正是 §4.2 要防的事：

| 发现 | 处置 |
|---|---|
| 我原先把函数名写成 `adoption_rate` / `coverage_rate` / `new_member_share`，回读 `cal/metrics.py` 实名是 `review_adoption_rate` / `supply_coverage` / `new_member_exposure_share`；又写了「`test_validation_and_cli.py` 断言不存在网络/写库调用面」——那个文件里没有任何这类断言 | 已按实测全部改写。「无网络」这条改记为**由代码结构保证**（`cal/` 不 import http/socket），而不是由测试保证——诚实标注比虚报一条测试强 |
| 第一版对照表还写过「测试并没有把两种 Gini 实现互相比对」，这句**本身也错**：`test_gini_sorted_is_exactly_zero_for_uniform_non_integer_counts` 第 54 行对同一向量同时钉 `bs.gini_sorted` 与 `m.gini`，而且 `tests/test_bootstrap_determinism.py::test_frame_and_direct_definition_agree_on_coverage_and_head` 是货真价实的独立 oracle（矩阵 frame vs 字典路径，逐项 1e-12）。纠正过度，已改回精确表述 | 教训记在这一行本身：回读代码要读到断言行，不能只 grep 函数名就下结论 |
| `requirements.txt` 写的是版本下限（`numpy>=2.0` / `pytest>=8.0`），与 README §1「sha256 由测试重放断言」不自洽：下限允许 numpy 升级后浮点结果漂移，sha256 就不再成立。本机实测 `numpy 2.5.5` / `pytest 9.2.0` | 已修：`requirements.txt` 改为钉死 `numpy==2.5.5` / `pytest==9.2.0`，版本号来自 `audit/versions.txt` 的 import 回读 |
| `audit/` 里 `run_a.stdout` / `run_b.stdout` 是**两次独立 CLI 运行的报告全文**（用来证跨进程字节一致），不是 pytest 输出；这一单缺一份 pytest 原始输出留档 | 已补：`audit/test-run.txt`（`python -m pytest` 原始输出，94 passed in 5.16s） |
| mutcheck 18 个变异体，1 个标 `equivalent`（删掉双和式的 early return）。等价判定必须有依据 | 已核：该 early return 只影响耗时、不改变输出，`scripts/mutcheck.py` 里把理由写在 `EQUIVALENT` 标记行上（第 62 行），运行器区分 `equivalent_survived` 与 `SURVIVED`，README §10 明写这个幸存者 |
| `audit/` 缺「全新空目录 clone 后跑通」的记录（§4.6） | 待办：push 放行后再做（未放行不得 push），届时补 `audit/clone-check.txt` |
