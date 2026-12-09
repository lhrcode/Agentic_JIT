# 真实 Strands AI Function 教师入口

[`src/teacher/ai_function.py`](../src/teacher/ai_function.py) 使用官方 `strands-ai-functions==0.5.1` 的 `@ai_function` 装饰器，把 TREC 问题分类定义为只有 `label: Literal["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"]` 的 Pydantic 封闭输出。模型由 Strands 的 `OpenAIModel` 连接 DeepSeek 的 OpenAI 兼容 Chat Completions 地址；关闭思考模式，温度为 0。函数不提供外部工具或代码执行权限。输出还经过 Python 类别集合检查。这里的 `@ai_function` 是库的真实运行时接口，不是同名空装饰器。

适配器也能用本机 Ollama 模型作为免费教师，其估算 API 费用为 0；本地模型计算时间仍需单独定价。适配器实现现有的 `teacher.query(examples) -> TeacherResult[]`，所以 [`examples/runtime_replay.py`](../examples/runtime_replay.py) 的同一批处理 runner 可以在预热和后续回退时查询 AI Function，随后把教师标签加入已有标签集合重训学生。学生置信度及回退原因仍由 runner 的事件日志保存。教师没有原生可信置信度，账本中的 `confidence`、`votes` 为 `null`，不能把返回的类别伪装成校准后的概率。

每次 AI Function 调用先在**独立** `ledger.jsonl` 写入 `start`，再调用模型，记录每个请求 ID 的输入哈希、封闭类别、模型调用次数、输入与输出 token、缓存读取 token、估算费用、耗时与状态。账本不写问题原文。Strands 在本地试验中对一次 AI Function 分类执行了两次底层模型请求，因此调用上限限制的是**函数调用次数**，底层 HTTP 请求数和费用需以账本记录为准。若模型失败、输出越界或没有完整用量，接口不向学生释放标签；用量未知或账本存在未完成调用时阻止后续请求，等待人工核对。`max_estimated_usd` 是基于服务返回 token 的事后费用警戒线，不是能阻止单次请求越线的硬性账单上限。

## 本地验证与真实服务试跑

先安装可选依赖，再用无网络的测试验证**真实装饰器**、封闭输出、token 计量、账本和 runner 接口：

```bash
python -m pip install -r requirements-ai-function.txt
python -m unittest tests.runtime.test_ai_function_teacher -v
```

无需 API 凭据的本地试跑可用支持工具调用的 Qwen3 0.6B。先执行 `ollama pull qwen3:0.6b`，再跑 12 条玩具题的端到端小试验：

```bash
python -m examples.make_fixture --out artifacts/fixture
python -m examples.runtime_replay \
  --dataset artifacts/fixture \
  --ai-function-ledger artifacts/teacher/ai-function-qwen3-repro \
  --ai-function-provider ollama --ai-function-model qwen3:0.6b \
  --ai-function-max-output-tokens 256 --ai-function-max-attempts 2 \
  --out results/ai-function-qwen3-repro \
  --encoder hashing \
  --batch-size 4 --query-budget 1 \
  --max-teacher-function-calls 6 \
  --max-teacher-estimated-usd 0.01
```

要调用 DeepSeek，请把 `DEEPSEEK_API_KEY` 放进环境变量或仓库忽略的 `.env`，再使用单独账本运行同样的玩具题：

```bash
python -m examples.make_fixture --out artifacts/fixture
python -m examples.runtime_replay \
  --dataset artifacts/fixture \
  --ai-function-ledger artifacts/teacher/ai-function-trec6 \
  --out results/ai-function-smoke \
  --encoder hashing \
  --batch-size 4 --query-budget 1 \
  --allow-paid \
  --max-teacher-function-calls 6 \
  --max-teacher-estimated-usd 0.01
```

两条小试验各自查询 4 条预热题及两批各 1 条回退题，共 6 次 AI Function 调用。查看对应 `results/` 目录下的 `events.json`、`metrics.json`、`manifest.json` 与独立账本。正式试验可把 `--dataset` 指向 4,200 条请求的目录，设置足够的函数调用上限和预算，再按原报告的相同口径生成评估图。实际需要的调用量取决于所选路由策略；等预算 B 策略需要 200 次预热和 800 次评分流调用。

自动学生选择也可接在**同一个新 AI Function 教师**后：指定 `--student-class-weight auto --auto-bge --auto-validation-inputs <独立且只含 id/text 的开发集>`。运行器先检查开发集与正式请求无 ID 或规范化文本重合，然后从当前 AI Function 教师查询开发标签；之后每批按开发标签的教师一致率自动选择 MiniLM 普通 LR、平衡 LR 或 BGE-small LR，再查询低置信度请求并重训。开发教师调用计入相同账本及调用上限，指标另列一次性开发标签费用。正式 TREC 的旧 72 条 DeepSeek 标签不能用于新提示词的 AI Function 自动选择；新路径须重新采集同源开发标签。已用免费本地 Qwen3 0.6B 在两条独立开发题、四条预热题和八条评分题上跑通这条组合链路，独立账本记录 8 次函数调用、3 次自动选择；玩具题返回准确率为 25%，仅用于接口验证。由于本机没有 DeepSeek 凭据，尚未跑真实服务的完整自动实验。

已完成一次免费的本地 Qwen3 0.6B 真实模型小试验：[审阅用汇总](../report/ai_function_local_smoke.json)。4 条预热、8 条评分请求中有 2 条回退；6 次 AI Function 调用对应 12 次模型调用，共 4,541 个输入 token、90 个输出 token。评分流返回准确率为 **2/8 = 25%**，反馈前学生准确率为 **1/8 = 12.5%**；本地教师耗时之和约 **2.14 秒**，API 费为 0，但本地硬件成本尚未计入。这些手写玩具题只检验调用、回退和重训链路；Qwen3 0.6B 在这里不能充当高质量教师。汇总脚本为 `python -m examples.summarize_ai_function_smoke`，可传入新的运行目录、账本与模型清单路径。

## 实验边界

原先 DeepSeek 教师使用另一份固定提示词、普通 API 请求及已有 4,200 条标签账本。AI Function 的提示词、结构化输出和底层调用次数可能不同。不能把原账本当作 AI Function 已运行的证据，也不能把新标签混入旧账本后声称两个实验同条件。旧报告的阈值、缓存、固定预算及模型阶梯数字保持原样。要发表 AI Function 路径的准确率与成本，需要用它在新的独立样本或完整流上真正采集教师输出，再重跑路由；本机目前没有发现可用 DeepSeek API 凭据，因此尚未产生这条路径的真实服务准确率。

实现依据：[Strands AI Functions 官方仓库](https://github.com/strands-labs/ai-functions)、[Strands 模型提供方文档](https://strandsagents.com/docs/user-guide/sdk/model-providers/index)、[DeepSeek OpenAI 格式与价格](https://api-docs.deepseek.com/quick_start/pricing/)。
