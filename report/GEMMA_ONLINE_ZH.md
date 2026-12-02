# Gemma LoRA 逐批 JIT 扩展实验

这是 B 的**探索性扩展**，不替换既有 MiniLM+LR 正式抽查实验。它把先前只训练一次的 Gemma 3 270M LoRA 学生接入同一个按批预测、选样、查询、返回、重训练流程。结果来自本地冻结 DeepSeek 账本回放，没有新增付费 API 调用。原始数据、教师账本、适配器与逐题事件日志按项目约定保存在本地复现包，不提交到 Git。

## 协议与代码

- 数据：TREC 六分类，3 个配对请求顺序（7、19、41），每个顺序 200 条预热＋4,000 条评分请求。三种顺序使用同一批问题，不是三个独立数据集。
- 学生：`google/gemma-3-270m-it`，revision `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3`；LoRA rank 8、alpha 16，作用于 `q_proj` 和 `v_proj`，分类头可训练。约 2.6847 亿总参数，372,480 个可训练参数。
- 预热 adapter：200 个教师标签，5 epochs，来自既有 `run_gemma_lora_pilot.py`；每个策略独立加载同一 seed 的预热 adapter。预热权重的训练用时来自其原始 MPS 记录。
- 在线：每批 200 条先预测，再按策略恰好查询 40 条；被查询的答案来自教师，其他答案来自学生。随后对**所有迄今取得的教师标签**继续微调 1 epoch，供下一批使用。优化器在加载预热 adapter 后新建，然后跨在线批次保留。最后一批后的更新也执行并计入时间。
- 策略：最低置信度 40、36 低置信度＋4 随机抽查、30 低置信度＋10 随机抽查、均匀随机 40。批大小、教师预算与原 B 实验相同，具体查询对象由策略自动选取。
- 真值只在完整运行结束后由评分器读取。`examples/run_gemma_online.py` 复用 `src.runner.run_experiment` 和 `src.policies.audit`；`examples/run_gemma_online_campaign.py` 运行和核验配对实验；`examples/summarize_gemma_online_campaign.py` 由逐题日志重算汇总和图。参数清单见 `configs/trec_gemma_online.json`。

## 三种子均值

| 路由策略 | 反馈前学生准确率 | 返回准确率 | 教师调用（含预热） | 学生回答比例 | 教师 token 费估算 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 最低置信度 40 | 83.733% | **86.375%** | 1,000 | 80% | $0.04352 |
| 36 低置信度＋4 抽查 | 83.117% | 86.050% | 1,000 | 80% | $0.04347 |
| 30 低置信度＋10 抽查 | 83.517% | 86.175% | 1,000 | 80% | $0.04347 |
| 均匀随机 40 | 82.308% | 82.950% | 1,000 | 80% | $0.04327 |

始终问 DeepSeek 为 86.725%、4,200 次教师查询、按原账本费率估算 $0.181765。最低置信度 Gemma 距教师 0.350 个百分点，比同预算 MiniLM+LR 的 79.075% 高 7.300 个百分点。先前的“200 标签、只训练一次”Gemma 为 83.875%；这次继续学习后的方案高 2.500 个百分点。此差异包含模型更新、随之改变的置信度排序及获得的标签，不能单独解释为 LoRA 权重更新的纯因果效果。

按顺序看，最低置信度 Gemma 返回准确率为 86.100%、86.850%、86.175%；4 次抽查为 85.900%、85.575%、86.675%。因此抽查在本次三种子均值略低，但并非每个顺序均变差。随机查询 40 的均值明显更低。完整逐种子数据见 `gemma_online_per_seed.csv`，与 MiniLM 的对照见 `gemma_online_vs_minilm.csv`。

## 时间、费用与置信度

最低置信度方案在本机 MPS 上，预热训练平均 30.2 秒（既有记录），20 次在线更新平均 341.3 秒，4,000 条推理平均 28.2 秒。教师 token 费相对始终问教师少约 $0.13825。若只给这些本机计算秒数定价且忽略模型加载与其他部署费用，计算资源需低于约 $1.25/小时才在这 4,000 条窗口内保持费用优势。这是条件式敏感性上限，**不是 AWS 实测账单或 Gemma 的实际请求数盈亏点**。旧 MiniLM/BGE 的第 400 请求交叉点不能用于 Gemma。

Gemma 的置信度是未校准的 softmax 最大值；最低置信度方案 ECE 三种子均值为 0.1362。风险覆盖和校准图分别在 `figures/gemma_online_risk_coverage.png`、`figures/gemma_online_reliability.png`；逐批学习图在 `figures/gemma_online_accuracy_curve.png`。不要只用最终返回准确率判断置信度是否可靠。

## 复现与来源

本机 MPS 主要包版本见 `requirements-gemma-online-mps.txt`。先取得固定 revision 的 Gemma 基座权重、原始 TREC 文件、冻结 DeepSeek 账本和三个预热 adapter；后两者在独立本地复现包中，不能从公开仓库独立恢复。

```bash
python examples/run_gemma_online_campaign.py \
  --repo . \
  --model-path /path/to/ac82b4e820549b854eebf28ce6dedaf9fdfa17b3 \
  --out results/gemma-online
python examples/summarize_gemma_online_campaign.py \
  --repo . --campaign results/gemma-online
```

运行器在每个 seed 内验证四策略的首批预测逐项相同，并检查每个运行的 200 次预热和 800 次流内教师查询。汇总脚本再从逐题事件和隔离的真实标签重新计算准确率、逐批预算与图表。`gemma_online_manifest.json` 保存 12 个运行的事件与指标文件 SHA-256；`gemma_online_summary.json` 保存三种子均值和波动。报告中的小型 JSON、CSV、图和源代码入 Git，逐题日志、账本、检查点及基座权重不入 Git。

局限：调参与预热 adapter 来自先前探索；本实验没有用独立新数据确定置信度阈值，也没有把 Gemma 纳入 MiniLM/BGE 自动模型选择器。MiniLM 每批重新拟合 LR，Gemma 是保留权重的增量微调，因而比较的是完整学生方案。云端训练与推理成本仍需在目标机器测量。
