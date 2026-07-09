# LIF-Memory 系统总架构

本文档用于给后续升级提供总览坐标。它描述当前项目的总体目标、模块分层、数据流、主要文件职责、运行方式、状态文件边界，以及后续升级时应该遵守的架构原则。

## 1. 项目定位

LIF-Memory 不是普通笔记摘要工具，也不是单纯的向量数据库封装。它的核心目标是：

```text
把 Obsidian 笔记中的长期问题、反复出现的主题、未完成的行动压力，
转换成一个可查询、可积累、可触发、可反馈学习的本地认知场。
```

它关注的不是“最近写了什么”，而是：

```text
哪些长期状态正在积累足够的解释张力或行动压力，需要被重新打开？
```

核心工作流是：

```text
Obsidian 笔记
-> Markdown 片段扫描
-> 证据片段 / observation
-> 稀疏语义信号
-> 可选 dense embedding
-> Obsidian 图关系扩散
-> 连续问题场
-> LIF 电压 / 阈值 / spike
-> LLM 洞察或多智能体辩论
-> 用户反馈
-> 参数和领域状态更新
```

原始笔记仍然保存在 Obsidian 中。项目代码只保存派生状态、场参数、会话历史、结论沉淀、embedding 缓存和反馈学习结果。

## 2. 总体架构图

```mermaid
flowchart TB
    subgraph Source["输入层 / Source"]
        Vault["Obsidian Vault\nMarkdown 笔记"]
        LocalCfg["本地配置\nconfig/*.json\n*.local.json"]
        UserQuery["用户问题 / 反馈"]
    end

    subgraph Scan["扫描与证据层"]
        Scanner["Markdown 扫描器\nscan_vault"]
        GraphMiner["Obsidian 图谱挖掘\nwikilink / tag / folder"]
        Evidence["NoteObservation\n证据片段 / 标题 / 时间 / snippet"]
    end

    subgraph Field["语义场层"]
        Sparse["稀疏语义向量\n关键词 / 规则 / 可解释信号"]
        Dense["Dense Embedding\nAPI 或本地 BGE / FlagEmbedding"]
        Graph["图扩散信号\ngraph_alpha / graph_steps"]
        Reconstruct["连续问题场重建\nreconstruct_field"]
    end

    subgraph LIF["LIF 控制层"]
        Voltage["主题电压\nv_fast / v_slow"]
        Threshold["阈值 / 衰减 / 完成抑制"]
        Spike["Spike 触发\n是否需要重新打开问题"]
        DomainNeurons["领域控制器神经元\nsemantic_density / novelty / conflict / action_pressure / integration"]
    end

    subgraph Reason["语义解释层"]
        LLM["LLM 适配器\nDeepSeek / Qwen / Kimi / GLM / OpenAI-compatible"]
        Debate["多智能体辩论\nExplorer / Skeptic / Integrator 等视角"]
        Answer["回答 / 洞察 / 追问"]
        Conclusion["精华结论沉淀\nlif_conclusions.json"]
    end

    subgraph Persist["持久化层"]
        FieldState["lif_field_state.json\n扫描缓存 / note vectors / voltage"]
        Params["lif_field_params.json\n阈值和场参数"]
        Sessions["lif_sessions.json\n网页历史会话"]
        DomainState["lif_domain_state.json\n领域状态 / reward / 神经元"]
        Log["LIF-Memory-进化日志.md\n演化日志"]
    end

    subgraph UI["交互层"]
        Web["lif_web_tuner.py\n本地网页服务 127.0.0.1:7860"]
        CLI["命令行工具\nlif_memory.py / continuous_problem_field.py 等"]
    end

    Vault --> Scanner --> Evidence
    Vault --> GraphMiner --> Graph
    LocalCfg --> Dense
    UserQuery --> Web
    Web --> Reconstruct
    Evidence --> Sparse --> Reconstruct
    Dense --> Reconstruct
    Graph --> Reconstruct
    Reconstruct --> Voltage --> Spike
    Threshold --> Voltage
    Reconstruct --> DomainNeurons
    Spike --> LLM
    Reconstruct --> LLM
    LLM --> Debate --> Answer
    Answer --> Conclusion
    UserQuery --> DomainNeurons
    DomainNeurons --> DomainState
    Web --> Sessions
    Web --> Log
    Scanner --> FieldState
    Voltage --> FieldState
    Params --> Reconstruct
    CLI --> Scanner
    CLI --> Reconstruct
```

## 3. 分层说明

### 3.1 输入层

输入层由三类信息组成：

```text
1. Obsidian vault 中的 Markdown 原始笔记
2. 本地配置文件和环境变量
3. 用户在网页端输入的问题、反馈和 API 配置
```

真实笔记库路径通过 `--vault` 指定。例如：

```powershell
python lif_web_tuner.py --vault "C:\Users\Administrator\Desktop\文档与笔记\元生系统" --llm-provider deepseek
```

注意：`C:\path\to\your\obsidian-vault` 只是 README 中的示例路径，不能直接当成真实路径使用。

### 3.2 扫描与证据层

这一层负责把 Markdown 笔记转换成系统可计算的 observation。

主要职责：

```text
递归扫描 Markdown
忽略 .git / .obsidian / __pycache__ / tests / examples 等目录
抽取标题、日期、片段、snippet、关键词
识别 Obsidian wikilink、标签、文件夹关系
生成可以用于语义场重建的 NoteObservation
```

相关模块：

```text
lif_web_tuner.py              scan_vault / restore_notes_from_field
continuous_problem_field.py   NoteObservation / field reconstruction
obsidian_graph_miner.py       Obsidian 图谱挖掘
memory_field.py               早期显式记忆场
unsupervised_memory_field.py  无监督 memory slot 原型
```

### 3.3 语义场层

语义场层把用户 query 和笔记 observation 放到同一个问题场中比较。

当前采用混合检索：

```text
hybrid_score =
  dense_similarity * dense_weight
  + sparse_similarity * sparse_weight
  + graph_signal
  + time_signal
  + LIF_pressure
```

其中：

```text
sparse_similarity  规则向量，可解释，适合知道为什么命中
dense_similarity   embedding 相似度，适合捕捉换一种说法的同义关系
graph_signal       Obsidian 链接关系和文件结构扩散
time_signal        笔记时间和当前查询窗口距离
LIF_pressure       长期未解决问题积累出来的压力
```

相关模块：

```text
continuous_problem_field.py   reconstruct_field / infer_topic / FieldHit
lif_field_learning.py         dense embedding / domain state / feedback reward
obsidian_graph_miner.py       wikilink 图谱
```

### 3.4 LIF 控制层

LIF 控制层是项目的核心边界。它负责判断“一个问题是否到了应该被重新打开的程度”。

它不直接生成答案，而是生成触发信号：

```text
input current
-> fast voltage / slow voltage
-> decay
-> completion inhibition
-> threshold crossing
-> spike
```

主要状态：

```text
v_fast      快速电压，反映短期集中出现的问题压力
v_slow      慢速电压，反映长期累积的背景压力
threshold   触发阈值
decay       泄漏系数
spike       是否触发重新打开
```

网页端还维护一组领域控制器神经元：

```text
semantic_density   当前证据密度
novelty            新组合、新方向、新信号
conflict           冲突、卡点、反复失败
action_pressure    行动压力
integration        需要沉淀为结论的整合压力
```

架构原则：

```text
LIF 层负责触发。
LLM 层负责解释。
反馈层负责轻量调整。
不要让 LLM 直接修改电压、阈值和最终控制策略。
```

### 3.5 语义解释层

这一层负责把 LIF 和问题场的结果翻译成人能理解的洞察。

主要能力：

```text
基于证据片段回答用户问题
基于 voltage 和 spike 状态指出问题压力
多智能体辩论
自动沉淀高价值结论
整理认知演化时间线
```

LLM 适配支持：

```text
DeepSeek
Qwen / DashScope
Kimi
GLM / Zhipu
自定义 OpenAI-compatible endpoint
```

相关模块：

```text
llm_adapter.py          统一 LLM 配置和调用
lif_web_tuner.py        call_llm / run_debate / distill_evolution_narrative
llm_report_reviewer.py  报告级 LLM review
aha_engine.py           Aha 卡片和模型更新
```

### 3.6 持久化层

这些文件保存在 vault 中，不应该上传到 GitHub，因为它们可能包含私人笔记派生信息：

```text
lif_field_state.json       扫描缓存、note vectors、主题电压、LLM 历史
lif_field_params.json      网页调参参数
lif_sessions.json          网页历史会话
lif_conclusions.json       精华结论
lif_domain_state.json      领域状态、神经元、反馈 reward
lif_embedding_cache.json   embedding 缓存
LIF-Memory-进化日志.md     对话和演化日志
```

这些文件已经被 `.gitignore` 排除。GitHub 保存的是代码，不保存私人状态。

## 4. 网页端架构

网页端是当前最完整的入口。

```mermaid
sequenceDiagram
    participant U as User
    participant B as Browser
    participant H as lif_web_tuner Handler
    participant S as AppState
    participant F as FieldStore
    participant CPF as continuous_problem_field
    participant L as LLM
    participant D as DomainState

    U->>B: 输入问题
    B->>H: POST /api/query
    H->>S: 设置 last_query / status
    H->>F: 如果 note_vectors 为空则 scan_vault
    H->>CPF: reconstruct_field(query, notes, params)
    CPF-->>H: hits / field_energy / daily_current / completion
    H->>S: 更新 v_fast / v_slow / spike
    H->>D: update_domain_after_query
    H->>L: call_llm 或 run_debate
    L-->>H: 洞察回答
    H->>S: 保存会话 / 日志 / 结论
    H-->>B: reply + voltage + field observation
    B-->>U: 显示回答、证据、状态
```

网页端主要 API：

```text
GET  /api/status              查看扫描状态、note_count、参数、电压、领域状态
GET  /api/field-state         查看领域状态摘要
GET  /api/conclusions         查看精华结论
GET  /api/sessions            查看会话列表
POST /api/scan                扫描 vault
POST /api/query               提问并触发连续问题场
POST /api/feedback            用户反馈和轻量调参
POST /api/llm-config          保存网页端 LLM 配置
POST /api/llm-test            测试 LLM 连接
POST /api/distill             整理认知演化时间线
```

## 5. 命令行工具矩阵

| 文件 | 作用 | 适合什么时候用 |
| --- | --- | --- |
| `lif_web_tuner.py` | 网页端主入口 | 日常使用、提问、调参、反馈、看状态 |
| `continuous_problem_field.py` | 连续问题场重建 | 单次 query 分析、调试 field hit |
| `lif_memory.py` | 基础 LIF 回放 | 对一段时间的笔记做 spike 回放 |
| `lif_memory_stateful.py` | 持久状态 LIF 回放 | 保留历史 voltage、闭环状态、策略 |
| `obsidian_graph_miner.py` | Obsidian 图谱分析 | 看 hub、bridge、链接结构和状态证据 |
| `insight_integrator.py` | 洞察整合 | 把弱信号整合成 latent question spike |
| `inspiration_engine.py` | 灵感回放 | 处理灵感、角色、领域交叉信号 |
| `relation_spike.py` | 关系触发 | 发现主题之间关系是否积累到 spike |
| `adaptive_relation_spike.py` | 自适应关系 schema | 统计和 LLM 辅助归纳概念关系 |
| `schema_policy_adapter.py` | schema 转策略 | 把关系 schema 转成 topic policy |
| `aha_engine.py` | Aha 卡片 | 从 spike 和证据中生成模型更新卡 |
| `amygdala_striatum_lif.py` | salience/action 控制器 | 情绪显著性和行动选择实验层 |
| `llm_report_reviewer.py` | 报告 review | 让 LLM 审阅 insight 和 graph 报告 |

## 6. 典型运行方式

### 6.1 启动网页端

```powershell
cd "C:\Users\Administrator\Desktop\文档与笔记\元生系统\lif-memory-latest"
python lif_web_tuner.py --vault "C:\Users\Administrator\Desktop\文档与笔记\元生系统" --llm-provider deepseek
```

打开：

```text
http://127.0.0.1:7860
```

### 6.2 单次问题场分析

```powershell
python continuous_problem_field.py `
  --vault "C:\Users\Administrator\Desktop\文档与笔记\元生系统" `
  --query "我最近的核心状态是什么" `
  --all-notes `
  --top-k 8
```

### 6.3 持久 LIF 回放

```powershell
python lif_memory_stateful.py `
  --vault "C:\Users\Administrator\Desktop\文档与笔记\元生系统" `
  --days 30 `
  --state-file lif_state.json
```

## 7. 当前架构计划

当前项目按三条主线推进。

### 7.1 主线一：网页端作为统一工作台

目标：

```text
把扫描、提问、证据、会话、结论、反馈、参数、LLM 配置集中到一个本地网页端。
```

当前已有：

```text
本地 HTTP 服务
扫描 vault
历史会话
精华结论
参数调节
LLM 配置
多智能体辩论
领域神经元状态
认知演化时间线
```

后续升级方向：

```text
启动时更明确显示当前 vault
扫描进度更细
证据面板更强
状态页更像 dashboard
增加 vault 路径防错检查
```

### 7.2 主线二：连续问题场作为核心检索和解释层

目标：

```text
从“找相似笔记”升级为“重建一个 query-specific cognitive field”。
```

当前已有：

```text
稀疏语义
dense embedding 可选
图扩散
时间信号
field_energy
FieldHit
topic infer
LIF voltage 接入
```

后续升级方向：

```text
更稳定的 topic schema
更好的概念归一化
embedding 缓存管理
可视化 field hit 来源
field replay 对比
```

### 7.3 主线三：反馈学习和认知演化

目标：

```text
让系统不是一次性回答，而是通过用户反馈、结论沉淀和领域状态持续调整。
```

当前已有：

```text
reward_from_feedback
reward_update
domain_summary
lif_domain_state.json
精华结论
历史会话
演化日志
```

后续升级方向：

```text
反馈类型结构化
结论可靠度和复用次数
跨会话长期记忆摘要
基于 profile 的 spike diagnosis
把行动结果写回闭环
```

## 8. 升级原则

后续升级时建议遵守这些边界：

```text
1. 原始笔记永远在 Obsidian，代码只处理派生状态。
2. LIF 层负责触发，不让 LLM 直接控制电压和阈值。
3. LLM 是语义解释器，不是状态真相来源。
4. 所有命中都应该能追溯到笔记片段、结论或历史会话。
5. 私人状态文件不进 GitHub。
6. 网页端是主入口，命令行工具用于调试、批处理和实验。
7. 新功能先接入现有状态文件和参数体系，不随便新增平行状态源。
8. 新的长期状态或神经元必须有明确输入信号、阈值意义和闭环动作。
```

## 9. 推荐的下一版架构目标

建议下一版按这个目标推进：

```text
vNext: Profile-Aware Cognitive Dashboard
```

重点包括：

```text
1. 启动页明确显示当前 vault、note_count、状态文件路径。
2. 增加“我的当前状态”专用视图，而不是只靠普通问答。
3. 把 spike、field_energy、domain neurons、最近结论合成一张状态卡。
4. 引入 profile 文件，只用于解释 spike，不参与电压计算。
5. 给每次回答附上证据来源、历史 echo、当前假设、最小行动。
6. 建立“行动结果反馈”入口，让系统知道某个 spike 是否真的闭环。
```

推荐状态卡 schema：

```text
current_state_card:
  dominant_topics
  active_voltage
  recent_spikes
  unresolved_tensions
  evidence_sources
  historical_echo
  current_hypothesis
  smallest_next_action
  observe_metric
```

## 10. 一句话总括

```text
LIF-Memory = Obsidian 原始笔记 + 连续语义场 + LIF 触发控制 + LLM 解释 + 用户反馈学习。
```

它的核心不是“总结笔记”，而是帮助你发现：

```text
哪些长期问题已经积累到了需要重新打开、重新解释、重新行动的程度。
```
