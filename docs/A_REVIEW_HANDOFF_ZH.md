# 给 A 的交接：B 实验、Gemma 扩展与 8 分钟展示

- **项目：** Agentic JIT / CS269
- **对应展示：** `Agentic_JIT_8min_v4_Gemma.pptx`
- **代码审阅：** [PR #1](https://github.com/lhrcode/Agentic_JIT/pull/1)，B 分支 `codex/b-full-experiments`，目前目标分支为 `a/runtime-handoff`，尚未合并。
- **完整本地证据包：** `Agentic_JIT_Gemma_Online_2026-12-01.zip`，需另行传递；Git 仓库只放代码、小型汇总数据和图。

## 一分钟了解当前结果

TREC 六分类共有 200 条教师预热请求和 4,000 条按时间顺序回放的评分请求。A 的单顺序系统基线中，始终问 DeepSeek 为 **86.725%**、4,200 次调用、估算 **$0.181765**；MiniLM 的 0.8 阈值级联为 **86.250%**、3,225 次调用、估算 **$0.14168**。B 的正式等预算实验按每批 200 条问教师 40 条、三个配对请求顺序进行，MiniLM+LR 最低置信度方案为 **79.075%** 最终返回准确率。

B 的后续探索把 Gemma 3 270M LoRA 接入同一批处理循环：先用 200 个教师标签训练，然后每批对全部 200 条预测，自动挑最低置信度 40 条问教师，最后在所有累计教师标签上继续微调 1 epoch。三个顺序的平均**反馈前学生准确率为 83.733%**，**最终返回准确率为 86.375%**，学生回答 80% 的评分请求，含预热共 1,000 次教师调用。全教师的 86.725% 比它高 **0.350 个百分点**。Gemma 的 4/10 次抽查方案为 86.050%/86.175%，均匀随机查询为 82.950%；抽查没有稳定提升，但其中一个顺序的 4 次抽查确实较好。

这些数字不是三个独立数据集的结果：三种子是同一 4,000 条问题的不同顺序。Gemma 试验是在看过早期模型结果后增加的，属于探索性扩展；要证明可迁移的优势，还需要独立新请求流。

## PPT 的来源与需要注意的口径

| 页 | 数据来源与讲述重点 | 需要避免的误解 |
| --- | --- | --- |
| P4 | `src/runner/` 的“预测→选择→教师查询→返回→重训练”循环。Gemma 每批继续微调；MiniLM 每批重拟合 LR。 | 正式 DeepSeek 标签来自原冻结账本；类型化 `@ai_function` 只通过本地 Qwen 冒烟，尚未重跑正式 DeepSeek 实验。 |
| P5 | A 的系统基线见 `report/SYSTEM_ZH.md`；Gemma 在线结果见 `report/GEMMA_ONLINE_ZH.md`。 | A 基线为单一顺序，Gemma 是三顺序平均；表内 Gemma 的 4.4¢ **仅是教师 token 费**，其他行是各自成本模型，不能当作统一的部署总价直接比较。 |
| P6–P7 | 四种 40/200 策略、学习曲线见 `report/gemma_online_summary.json`、`gemma_online_cumulative_curves.csv` 与同名图。 | “76/600 个抽查错误”只指 **10 次抽查**策略的合计；最终准确率还包括教师即时纠正。判断学习要看反馈前学生准确率。 |
| P8 | 72 条额外的 DeepSeek 开发标签选择 MiniLM 普通 LR、MiniLM 平衡 LR 或 BGE-small+LR；BGE 在 63 次选择中胜出 62 次，返回准确率 81.517%。 | Gemma 没有参加这个**模型选择器**。它只自动选择哪些请求问教师；不能把 4.7¢ 的 MiniLM/BGE 估算总成本当作 Gemma 成本。 |
| P9 | 旧固定 Gemma 200 标签＋40/200 为 83.875%；新逐批 Gemma 同为 1,000 次教师调用，达到 86.375%。 | 两个完整策略的预测排序和后续标签轨迹会分叉；“提高 2.5 个百分点”不能只归因于模型架构。 |
| P10 | Gemma 原始 softmax 的 ECE 约 0.136，风险覆盖与校准图在 `report/figures/`。 | 排序在本流有用，不等于 0.8/0.95 等绝对概率阈值已得到独立校准。 |
| P12 | 教师 token 费约 4.35¢，比全教师约 18.18¢ 少 13.8¢；本机 MPS 预热训练约 30 秒、在线训练约 341 秒、推理约 28 秒。 | 没有 AWS 实测账单、Gemma 完整美元成本或观察到的请求数盈亏点；$1.25/小时只是忽略模型加载等开销的条件式上限。 |

**展示顺序需要修正：** 当前 v4 文件把成本页 P12 放在 P11“Thank you”之后，但讲稿备注把成本安排在 6:15–6:50。正式展示请将**当前 P12 移到 P10 前**，顺序变为 P1–P9、成本页、置信度页、结论页；若不重排，可把成本页作为答问备用页。

## 请 A 审查的四项

1. **共享代码与接口。** 在 PR 中重点查看 `src/student/`、`src/teacher/` 与 `examples/runtime_replay.py` 的改动，以及它们与 A 维护的 `src/contracts.py` 是否兼容；确认 A 的系统基线和教师标签来源未被 B 的扩展改写。新的逐批 Gemma 代码位于 `examples/run_gemma_online.py`，没有修改 A 维护的学生核心模块。
2. **PPT 中 A 的数字。** 核对 P5 的全教师、精确缓存、语义缓存、0.8 级联、固定学生和 Decider 行是否仍与 `report/SYSTEM_ZH.md` 相同；尤其确认“成本”列的不同口径已经在讲稿中说明。
3. **实验证据。** 看 `report/GEMMA_ONLINE_ZH.md`、`gemma_online_manifest.json` 和三张新图。12 个运行都记录了 200 次预热＋800 次流内教师查询；同一 seed 的四策略首批预测完全相同。原始事件可由本地 ZIP 审核，未在 Git 中。
4. **集成顺序。** PR 目前仍开放，目标是 A 的 `a/runtime-handoff` 分支。按项目约定先审查共享接口和结果口径，再决定何时合并及如何进入 `main`。最终报告的系统部分由 A 核对，实验部分由 B 核对，结论两人共同审阅。

## 复现入口与环境

基础测试在现有 Conda `rl` 环境：

```bash
conda run -n rl python -m unittest discover -s tests -q
```

最近一次运行结果为 **105 项测试，4 项跳过，其余通过**。Gemma 逐批试验需要单独的 Mac MPS 环境，版本见 `requirements-gemma-online-mps.txt`；不要把它与仓库原有 `requirements-runtime.txt` 的 PyTorch 锁定同时安装。运行还需要固定 revision 的 Gemma 基座、三个 200 标签预热 adapter、冻结教师账本和准备好的 `artifacts/trec-s{7,19,41}`。基座权重不在 ZIP，须按模型使用条款单独取得；适配器、账本、逐题日志和已准备输入在本地证据包中。**回放本身不再调用付费 DeepSeek API。**

```bash
python examples/run_gemma_online_campaign.py \
  --repo . \
  --model-path /path/to/ac82b4e820549b854eebf28ce6dedaf9fdfa17b3 \
  --out results/gemma-online
python examples/summarize_gemma_online_campaign.py \
  --repo . --campaign results/gemma-online
```

GitHub PR 是待审查的最新源代码；本地 ZIP 是完整回放证据及旧版源码快照。请用 PR 代码审查，不要用 ZIP 中的源码覆盖 PR。若仅核对图与数字，无需再次训练 12 组：查看 `report/gemma_online_summary.json`、`gemma_online_per_seed.csv`、`gemma_online_manifest.json`；需要追溯某题时再打开 ZIP 中相应的 `experiment/results/s{seed}-{policy}/events.json`。

## 尚未完成、报告中应明确

- Gemma 尚未成为 MiniLM/BGE 自动**模型**选择器的候选。
- Gemma 原始 softmax 未校准；ECE 约 13.6%，阈值应在独立验证集选择。
- Gemma 训练和推理只测到本机 MPS 秒数，尚无云端总成本或可靠的实际 break-even 请求数。
- 正式 DeepSeek 数值仍来自原教师接口与冻结账本；新的 `@ai_function` 提示词若要用于正式结果，必须重新采集并单独标记教师标签。
