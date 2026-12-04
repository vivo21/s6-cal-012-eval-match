【2192 S6-CAL-012】八道闸门自查报告 · 2026-12-04 17:33（本地时间）

**状态：已完成自查，未提交（未 push、未 POST solution），等待主人换模型交叉验证。**
R1 冻结中：放行前不动 `POST solution`、不建远程仓库。

---

## 4.1 内容与规格

- 三条 AC 全部有测试且测试名可反查（README §9 表）：AC1 → `test_ndcg_hand_computed.py`
  + `test_hand_sample_end_to_end.py`；AC2 → `test_gini_uniform_is_zero.py`（`== 0.0` 恒等）；
  AC3 → `test_small_subgroup_reports_count_only.py`（29 vs 30 按键集合边界）。
- 规格名词全部有定义与实现：`rel ≥ 2` 是命名常量 `RELEVANT_AT = 2`；gain/discount/idcg、
  cluster bootstrap（`SEED = 20261204`、`RESAMPLES = 1000`、CI 2.5/97.5）、
  曝光集中度（head share / coverage / new-member exposure）在 README §2 逐个给了公式与
  实现位置；`idcg = 0 → null` 的策略在 §4 说明理由。
- 边界输入：idcg=0、全零向量、恰好 29/30 样本、K > len、缺 join 日期、K 截断、
  单卡 bootstrap、空 replay/labels（`test_validation_and_cli.py` 12 条）。
- 夹具由 `fixtures/generate_fixtures.py` 生成，全部 id（`ent-0042`/`card-0042`）虚构，
  无真实个人信息。

## 4.2 交付物逐项对照

见 `audit/DELIVERABLES.md`：【Deliverables】4 条原文照抄（script / JSON sample / unit tests /
README）全部有证据；【Scope】列举的 13 个指标逐项对到函数与测试；反向再读一节列出仓库里
每个文件指向哪条，无多余物。本轮新增 `audit/test-run.txt`、`audit/versions.txt` 并已补进
该行（README §10 末尾新增 Evidence 清单同样引用它们）。
对照表自身经历过两轮纠错（函数名 `review_adoption_rate`/`supply_coverage`/
`new_member_exposure_share` 实名回读；Gini 双实现互比那条我先改错又改回），
纠错过程记在表 D 节。

## 4.3 证据覆盖（纯 CLI 单，无 UI，截图闸门以「可重跑产物留档」替代）

- `sample_output/metrics.json` —— 真实 CLI 产物，sha256 `b542bde1…51`（本轮 `sha256sum`
  复核一致）；`test_sample_output_matches_acs.py` 在临时目录重放生成器+重跑 CLI 后比 sha256 全等。
- `audit/run_a.stdout` / `run_b.stdout` / `run_b.json` —— 两个独立进程跑同一输入的字节一致证据。
- `audit/test-run.txt` —— 本轮新建：`python -m pytest` 原始输出，**94 passed in 5.16s**。
  （过程中发现 `pytest.ini addopts=-q` 再叠命令行 `-q` 会变成 `-qq` 吞掉汇总行，
  README Quick start 已改成 `python -m pytest` 并注明。）

## 4.4 测试有效性（反向验证）

`python scripts/mutcheck.py` → **18 个变异体：17 killed，1 个显式标记 `equivalent` 存活**
（去掉 double-sum Gini 的早退无可观测差异；`audit/mutcheck.json` 里 status =
`equivalent_survived`，不装作全绿）。README §10 与 Quick start 的「17/17 real mutants
killed」与 json 一致。期望值全部由 60 位 Decimal 手算写成字面量（`test_ndcg_hand_computed.py`
连 DCG/IDCG 中间量都在 1e-12 内钉住），无实现自生成的快照。

## 4.5 真实输入与独立 oracle

- **独立 oracle（有）**：①Decimal 手算表；②双实现互证（double-sum vs closed-form Gini、
  矩阵曝光框架 vs 字典路径）；③`test_hand_sample_end_to_end.py` 一张手算卡走全部指标。
- **第三方公开语料：不适用，如实标记。** 本单输入格式（replay/labels JSON）是工单自定义的
  合成结构，不存在对应的公开语料库。最接近的替代是「期望值来自与被测实现无关的算法路径
  （Decimal 精确算术 + 闭式公式）」，这条已做实。这是取舍，不是遗漏。

## 4.6 仓库与可访问性 —— **未到闸门，如实标记**

同 2194：远程未建（R1），匿名 raw 取回 / 全新 clone 跑通 / HEAD 对比三项待放行后执行。
本地侧无临时文件混入；`requirements.txt` 已钉版本（numpy==2.5.5、pytest==9.2.0，
钉版理由 = sha256 重放与 1e-12 容差是版本内赢得的）。

## 4.7 自述一致性（R3）

- README Quick start `94 tests` ↔ `audit/test-run.txt` `94 passed`，一致。
  `--collect-only` 分布 11/17/12/7/17/7/5/6/12 = 94，与 DELIVERABLES.md A3 行一致。
- `sample_output/metrics.json` sha256 与 README §1 一致（本轮实算）。
- 本轮新建 `audit/versions.txt`：Python 3.13.14 / numpy 2.5.5 / pytest 9.2.0，
  全部 import 回读；README §1 环境段落（3.13.14、numpy 2.5.5、pytest 9.2.0）与之吻合。
- README §10 末尾新增 Evidence 清单（test-run / mutcheck.json / run_a / run_b / metrics.json /
  DELIVERABLES.md），每一项都真实存在。
- Quick start 命令行改为 `python -m pytest`（避免 -qq 吞汇总行），说明写进行内注释。

## 4.8 经济动作

- 渠道 `platform_only`、`repo_visibility=public`、deadline 2027-01-11（余 38 天）、
  `max_rework=null`。`response_locale` 在 `GET /api/v1/problems/{id}` 的返回里**不存在**
  （openapi 声明该字段 default = `en`），题面本身是中文；README 与代码注释按英文写，
  与 openapi 默认值一致。这是可改项，不影响 AC。
- 交付形态：代码 → public 仓库 + solution payload（放行后）。
- 无网络、无在线配置改动、无货币计算 —— 运行面与提案承诺一致（无网络由代码结构保证：
  全包只 import 标准库 + numpy，见 DELIVERABLES.md 的纠正记录）。
- 验收后 96h 分享窗口待办已登记。

---

## 已知取舍与不确定性（给复核方）

1. `equivalent` 存活的 1 个变异体是设计决定（记录它，而不是删掉它凑 18/18）。
2. bootstrap 区间依赖钉死的 numpy 版本才能逐字节重放；换版本 1e-12 容差可能漂，
   requirements.txt 里写明。
3. 「第三方语料不适用」是格式使然，复核方若认为该构造外部输入，可要求追加。

## 本轮（自查收尾期）变更清单

| 文件 | 变更 | 为什么 |
|---|---|---|
| `audit/test-run.txt` | 新建 | §4.7 测试输出留档（94 passed in 5.16s） |
| `audit/versions.txt` | 新建 | 版本号 import 回读 |
| `README.md` | Quick start 去 `-q` 叠用；§10 末补 Evidence 清单 | 可复现命令 + 引用文件真实存在 |

---

## 交叉验证轮（2026-12-04 17:40–18:00）修复记录

复核方（独立重读代码 + 自建用例）发现的问题与处置。代码逻辑未变，94 条测试仍全绿。

| 文件 | 变更 | 为什么 |
|---|---|---|
| `README.md` §7 | `--record path/to/runs.jsonl` → `--record`（布尔，无参数），并写明真实表属于另一工单、本包只交端口 + 进程内 double | 实测 `python -m cal.eval_match ... --record path/to/runs.jsonl` 直接报 `unrecognized arguments`。README 描述了一个不存在的接口，客户照抄会失败 |
| `README.md` §4.3 | 补一段：子群的 exposure 指标以「该子群的卡 + 全量候选池」计算 | 复核方会问的口径；实现如此，原 README 未写 |
| `README.md` §10 | 列表项与「Every enterprise id…」段落之间补空行 | 原排版会把这段并进上一个列表项 |
| `tests/test_ndcg_hand_computed.py` | docstring 的 discount 行改为 `1, 1.585, 2, 2.322, 2.585, 2.807, 3, 3.170, 3.322, 3.459` | 原表 rank 4–10 的 d 值整体错位（rank 4 写 2.159、rank 6 写 2.585），复核方照表手算会对不上；`g/d` 与最终数值本身是对的 |
| `audit/DELIVERABLES.md` | A15 的 `RunRecord` + `FileRunRecord` → `RunRecordPort` + `LocalRunRecord`；D 节两条「待办」改为「已修/已补」 | 类名在代码里不存在；requirements 已钉版、`audit/test-run.txt` 已补，待办状态过期 |
| `audit/SELF-CHECK.md` | `response_locale=en` → 该字段在详情接口不存在（openapi default = en），题面是中文 | R3：不能声称一个没读到的字段值 |

复核方对 AC1 的手算抽查：Sample A 的 DCG 14.160133905986938、IDCG 16.058636891365361、
NDCG 0.881776828368338，按 `g=2^rel−1`、`d=log2(rank+1)` 逐秩复算一致；
Sample C「rank 11–12 不进 DCG、但进 IDCG」的非对称也一致。
