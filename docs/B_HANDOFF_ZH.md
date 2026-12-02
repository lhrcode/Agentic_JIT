# B 侧交接：JIT 策略、评估与报告

截至 2026-12-01。本文件对应开放的 B PR。A 的系统基线和 B 的配对实验均可用于展示，但预算与请求顺序不同。最终集成须由 A 审阅共享接口和教师/学生改动。

与 8 分钟 Gemma 幻灯片配套的逐页来源和 A 审查事项见 [给 A 的展示交接](A_REVIEW_HANDOFF_ZH.md)。

## 状态与入口

| 模块 | 状态 | 入口 |
| --- | --- | --- |
| 固定预算置信度、随机、4/10 次抽查策略；因果按批回放 | 三种子正式实验完成 | `src/policies/`, `src/runner/`, `examples/run_b_experiments.py` |
| 准确率、成本、时延、校准、风险–覆盖与错误分析 | 完成 | `src/evaluation/`, `report/EXPERIMENTS_ZH.md` |
| 阈值、学生阶梯、预算与经济敏感性 | 探索性完成 | `report/EXTENSIONS_ZH.md`, `report/BALANCED_BUDGET_ZH.md`, `report/AUTO_ROUTING_ECONOMICS_ZH.md` |
| 自动 MiniLM/BGE 学生选择 | 探索性完成；尚无 Gemma | `src/student/auto.py`, `examples/runtime_replay.py` |
| Gemma 3 270M LoRA 一次编译试验 | 六组完成；未计完整 MPS 成本 | `examples/run_gemma_lora_pilot.py`, `examples/evaluate_gemma_lora_pilot.py`, `report/GEMMA3_LORA_PILOT_ZH.md` |
| Gemma 3 270M LoRA 逐批 JIT | 三种子×四策略完成；教师预算和首批预测已核对 | `examples/run_gemma_online_campaign.py`, `report/GEMMA_ONLINE_ZH.md` |
| 真实类型化 `@ai_function` | 本地 Qwen 冒烟完成；正式 DeepSeek 回放未用此入口 | `src/teacher/ai_function.py`, `docs/AI_FUNCTION_ZH.md` |

## 结果口径

- A：始终问 DeepSeek 为 86.725%、4,200 次调用、$0.18177；0.8 级联为 86.250%、3,225 次、$0.14168。单一顺序。
- B 正式：三顺序、200 预热后 4,000 评分请求、每批 200 条问 40 条。最低置信度策略的反馈前学生准确率 72.375%，最终返回 79.075%；4/10 次随机抽查没有改善。
- B 探索：自动 MiniLM/BGE 选择为 81.517% 返回准确率、80% 学生覆盖率。Gemma LoRA 在 200 标签时为 83.875%、80% 覆盖率；1,000 标签时为 85.792%、64% 覆盖率。Gemma 只训练一次，原 B 每批重训，差异不能归因于架构一项。
- B 新增逐批 Gemma 扩展：同样 40/200、三种子，最低置信度查询为 83.733% 反馈前学生准确率、86.375% 最终返回准确率；4/10 次抽查为 86.050%/86.175%，随机查询 82.950%。Gemma 此时每批继续训练，须与上一条一次编译试验分开引用。
- 美元值基于记录的 DeepSeek token 与估算计算费率。Gemma 尚无完整训练/推理美元值；硬件折旧是情景假设，非实际账单。

## 接口与数据流

`Selection` 只接收 ID、预测和置信度。Runner 先让当前学生预测整批，策略再选教师查询 ID；教师标签加入累计训练集，供下一批使用。评估器之后才附加真值。自动模型选择器只看事先隔离的 72 条 DeepSeek 开发标签。测试真值不得进入训练、选样或路由。

冻结教师账本在本地 `artifacts/teacher/trec6/`；原始数据和结果在 `artifacts/`、`results/`。这些目录、模型权重、适配器、特征缓存及 API 凭据都不入 Git。Git 只提交源代码、实验配置、小型摘要 JSON/CSV、图与复现说明。Gemma 在线实验的 12 个逐题日志和适配器只在独立本地 ZIP，向外分享前检查账本与模型使用条款。

## 环境与复现

已有 Conda `rl` 环境可运行基础测试。安装 `requirements-runtime.txt`；模型阶梯另需 `requirements-student-ladder.txt`。Gemma 另需 `requirements-gemma-lora.txt`、接受模型使用条款并下载报告指定修订的基座权重；不要把权重放进 Git。

```bash
conda run -n rl python -m unittest discover -s tests -q
conda run -n rl python -m examples.run_b_experiments
conda run -n rl python -m src.evaluation.campaign
python -m examples.summarize_gemma_lora_pilot
```

Gemma 六组训练/评估命令、模型修订与数据哈希见 `report/GEMMA3_LORA_PILOT_ZH.md`；经济分析见 `examples/analyze_auto_economics.py`。旧账本回放无需新 API Key，但首次加载学生需要相应的本地模型。完整 `@ai_function` 复现见 `docs/AI_FUNCTION_ZH.md`。

逐批 Gemma 另使用 `requirements-gemma-online-mps.txt`，其 PyTorch 版本与原 `requirements-runtime.txt` 不同，不要在同一新环境中同时安装两份锁定文件。先提供三个 200 标签预热 adapter、冻结账本和固定修订的 Gemma 基座，再运行 `examples/run_gemma_online_campaign.py`；命令、成本口径和结果见 `report/GEMMA_ONLINE_ZH.md`。同一预算下 Gemma 更准，但还没有纳入自动**模型**选择器。

## PR 审查和下一步

1. 请 A 检查 `src/student/`、`src/teacher/` 的共享接口变动，确认不影响 A 的系统基线与旧日志格式。
2. 检查提交不含教师账本、原始数据、API Key、权重或适配器；核对测试、摘要 JSON、图和报告一致性。
3. 按 `report/FUTURE_WORK_ZH.md` 优先完成独立验证、把 Gemma 纳入自动模型选择、完整成本和概率校准。
4. 经另一成员审阅后再合并；在此之前，这些扩展属于开放 PR 的结果，不代表 `main` 已集成。
