# 系统设计与 Person A 的实测结果

## 研究问题和系统边界

学生模型在把握不足时向教师求助，但持续把一类问题错分且置信度很高时，普通回退策略可能一直收不到相关反馈。本项目固定每批教师查询数，比较不同分配策略对**后续请求反馈前准确率**的影响。为当前请求查询教师后得到的返回答案准确率单独统计。

同一个分类函数接收英文问题并输出六类之一：缩写、描述、实体、人物或组织、地点、数值。教师只看到分类说明和问题。学生使用冻结的 384 维 MiniLM 向量和逻辑回归。每次重训仅使用该时点已释放的教师标签，保留训练 ID、输入摘要和模型版本。查询策略接触不到评测真值。评估器在运行结束后按 ID 加入原始 TREC 标签。原始数据、模型快照和参数详见[数据来源](https://cogcomp.seas.upenn.edu/Data/QA/QC/)和[学生实现](../docs/student.md)。

## 数据和复现条件

原始 `train_5500.label` 含 5,452 行。每条输入以原始行号生成稳定 ID。先按大小写折叠及空白归一化后的文本分组，再使用固定种子 269 分配开发 200、校准 100、预热 200 和评分流 4,000 条。重复问题保留在同一分区，允许缓存在真实重复请求上命中。正式运行一共 4,200 个 ID，按教师实际收到的精确文本去重后为 4,147 条。改变流顺序种子保留同一批请求和预热样本。官方测试集保留，所有实测表的分母均为相应评分流。

每个策略从相同预热模型状态开始，采用独立的教师访问记录、学生和缓存计费状态。选择按历史置信度排序，在本批新标签到达前保存预测。混合策略在本批置信度最低的 40 个候选以外抽取审计请求。相同预算仍可能有不同的 token 成本；事件日志同时保留查询原因和教师的服务用量。

## 完整系统基线

在固定顺序（种子 7）的 4,000 条评分请求上，Qwen 教师答对 2,138 条，准确率为 53.45%。该模型一次性生成了包含预热在内的 4,200 条标签，加载模型约 1.76 秒，逐条推理时间之和约 117.57 秒。实付 API 费用为 0 美元。使用这份完整标注即可在另一台机器上重放全部策略。

下表的美元列是**本地计算估值**。它将保存的独立部署组件时间按 CPU 每小时 0.10 美元、GPU 每小时 1 美元折算。每个需要 Qwen 的方法计一次教师模型加载，分别计算教师调用、学生训练、推理和缓存开销；Decider 计算自身的加载和推理。持续低于参考成本的请求序号从预热第一条开始计数，只在评分阶段判断。

| 系统 | 正确返回 / 4,000 | 含预热教师调用 | 计算估值（美元） | 此后持续低于每条查 Qwen 的请求序号 |
| --- | ---: | ---: | ---: | ---: |
| 每条查询 Qwen | 2,138 | 4,200 | 0.03315 | 参考 |
| 精确缓存 | 2,138 | 4,147 | 0.03273 | 201 |
| 语义缓存，阈值 0.9 | 2,125 | 3,938 | 0.03242 | 2,652 |
| 固定学生 | 1,545 | 200 | 0.00335 | 243 |
| 阈值级联，阈值 0.8 | 2,142 | 3,426 | 0.02868 | 1,305 |
| 原生 Strands Decider | 3,361 | 0 | 0.08441 | 观察期内未达到 |

固定学生的计算估值最低，同时正确率降至 38.625%。阈值级联减少 774 次查询，多答对 4 条；这个差异来自单一教师、单一顺序。Decider 的准确率为 84.025%，在上述费率下其独立运行成本超过 Qwen。若更换教师，返回标签、学生训练数据、路由决策和盈亏平衡点均需重新测量。逐方法统计和原始文件摘要见[运行结果](full_system_summary.json)。

## 开发试验

从开发分区单独抽取 24 条用于预热、48 条用于评分，与正式的 4,200 条在 ID 和规范化问题文本上分离。教师使用本地 `Qwen2.5-1.5B-Instruct`，按六个候选数字的下一 token 得分选类别，冻结模型修订 `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`。GPU 单条推理共处理 7,010 个输入 token 和 72 个输出 token；逐条计时合计约 2.67 秒，不含模型初始化。没有调用付费服务。

| 系统 | 正确返回 / 48 | 流内教师调用 | 含预热的调用 |
| --- | ---: | ---: | ---: |
| 每条查询教师 | 21 | 48 | 72 |
| 精确文本缓存 | 21 | 48 | 72 |
| 语义缓存，余弦阈值 0.9 | 21 | 48 | 72 |
| 固定 MiniLM + 逻辑回归 | 10 | 0 | 24 |
| 阈值级联，置信度阈值 0.8 | 21 | 48 | 72 |
| 零样本 Strands Decider | 38 | 0 | 0 |

两种缓存在这 48 条上均没有命中。阈值级联把全部评分请求交给教师。Qwen 的 43.75% 是本地这个教师在这批问题上的实测值，采用 DeepSeek 后需要重新评估教师质量。Decider 使用原生 `strands-decider==0.4.0` 和固定 E2B Gemma4 v2 检查点；GPU 上评分请求平均约 69 毫秒，模型初始化在预热期约 10.5 秒。旧版 Strands 检查点的公开材料列出 TREC-QC，目前无法确认本次检查点的训练数据与这些题目的重合程度。[Decider 实现及来源](../docs/baselines.md)

同一开发试验还接入了 B 的线上批处理 runner。种子为 7，每批 12 条，查询 3 条，合计 4 批。两种策略都恰好查询 24 条预热和 12 条流内样本。

| 策略 | 反馈前学生正确 / 48 | 返回答案正确 / 48 | 绕过教师的错误 / 36 |
| --- | ---: | ---: | ---: |
| 只查最低置信度 | 13 | 17 | 27 |
| 每批 2 次低置信度 + 1 次审计 | 11 | 16 | 28 |

两组第一批反馈前均答对 5/12。四次审计发现三次学生错误，其中两次师生答案不同。这说明师生分歧和独立真值上的错误需要分别计数。此表只验证真实标签下的集成行为；正式结论来自预先冻结配置后的多种子配对实验。

## DeepSeek 的预算

2026 年 11 月 30 日，`deepseek-flash` 对应 DeepSeek-V4.1-Flash-1017。本项目关闭思考模式，每题返回一个类别。使用公开 tokenizer、项目实际提示词及完整输入估算，4,147 个唯一问题共 561,684 个输入 token。按每条 3 个输出 token 和全部输入缓存未命中估算如下。[官方价格](https://api-docs.deepseek.com/quick_start/pricing/) · [官方 tokenizer](https://api-docs.deepseek.com/quick_start/token_usage/)

| 用途 | 唯一请求量 | 非高峰美元 | 高峰美元 |
| --- | ---: | ---: | ---: |
| 独立开发试验 | 72 | 0.00159 | 0.00318 |
| 正式数据集，缓存复用前的一次性标注 | 4,147 | 0.09172 | 0.18343 |
| 正式数据集，假设每条都用满 32 个输出 token | 4,147 | 0.16388 | 0.32775 |

正式标注预计约 **0.10–0.20 美元**。重试、额外开发和校准样本另计，以服务端用量和账单为准。建议项目级上限 1 美元。首次标注后，队友可以在本地重复所有策略和种子。账本区分真实付费尝试、重试和回放；每个模拟部署成本仍加上该方法使用的教师、向量、训练及推理。默认本地计算价格为零，表示未折算成美元，无法据此给出经济盈亏平衡点。预算工具和保守预留额的口径见[教师说明](../docs/teacher.md)。

从新克隆开始的复现步骤、正式运行命令及两人的交付边界见[交接指南](../docs/HANDOFF_ZH.md)。

## 完整离线基线的复现命令

将 A 提供的 `full-replay.zip` 解压至 `artifacts/trec-full/`。第一条命令重新生成相同顺序的请求、评分文件及摘要；第二条使用本地 Qwen 的逐条标注，在 CPU 上运行五种使用教师的方案。首次运行 MiniLM 时需要下载公开权重。

```bash
python -m src.data.trec --output artifacts/trec-full --order-seed 7
python -m src.baselines --warmup artifacts/trec-full/warmup.jsonl --stream artifacts/trec-full/stream.jsonl --truth artifacts/trec-full/scorer/truth.jsonl --teacher-records artifacts/trec-full/qwen.jsonl --embedding-cache artifacts/full-benchmark-embeddings --retrain-every 200 --seed 7 --threshold 0.8 --semantic-threshold 0.9 --output artifacts/trec-full/qwen-baselines.json
```

Decider 在独立环境使用相同输入，价格分析只需已有运行日志。CPU 每小时 0.10 美元、GPU 每小时 1 美元是便于比较的假设费率，均可替换。所有成本累计从预热期第一条请求开始。

```bash
python -m src.baselines --warmup artifacts/trec-full/warmup.jsonl --stream artifacts/trec-full/stream.jsonl --truth artifacts/trec-full/scorer/truth.jsonl --methods decider --decider-device cuda --output artifacts/trec-full/decider-results.json
python -m src.baselines.price_local --runs artifacts/trec-full/qwen-baselines.json artifacts/trec-full/decider-results.json --qwen-manifest artifacts/trec-full/qwen.manifest.json --cpu-per-hour 0.10 --gpu-per-hour 1.00 --output artifacts/trec-full/local-price-scenario.json
```
