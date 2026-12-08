# Reporting Summary 与 Editorial Policy Checklist — 填表稿（定稿，供 PI 转录）

> 这是按 Nature Communications 表单栏目逐项写好的**填表稿**，PI 在投稿系统里照抄即可。
> 本稿是纯计算研究（无人类被试、无动物、无临床试验），多数栏目是 "Not applicable"，
> 但 NC 要求逐项明确声明，**留空会被退回**。每条后面括号里是稿内可引用的落点。
> 与 v93 交付包一致：11 道路门 + AUDIT + RELEASE 全绿，正文 5,997 词 / 摘要 147 词。
> 文中所有数字取自该版本的交付件；正式转录时若稿件再变，重新跑一遍门禁再抄。

## A. 研究类型

- Human research participants: **No**（实验对象全部是公开权重的语言模型，无人参与、无人体材料）
- Clinical trial: No
- Animal research: No
- Dual use research of concern: No

## B. 数据与代码

- Data availability statement: 有（正文 "Data availability"）。刺激、每个推理实验的逐条目 margin、每个训练臂的逐 seed 汇总
  都在 `reproduce/`；正文现指向仓库 URL，换 DOI 时正文两处一起换。
- Code availability statement: 有（正文 "Code availability"）。
- 复现门禁（包内可直接跑，均退出 0）：`verify_numbers`（每个上报数字从产物重算）、`check_text_numbers`
  （正文与 SI 的每个小数都能追到产物）、`check_si_tables`（SI 每格重算）、`check_figures`、`check_text_vs_table`、
  `check_ranges`、`check_splits`、`check_stimulus_manifest`、`check_si_refs`、`check_claims_binding`、
  `check_wording`（数字周围那句话：被推翻过的表述、句子级冲突、文字里的计数），外加 `audit_package`
  （结构、字体、分辨率、页数）。
  `check_release` 在空目录里从包内源码重建两份 PDF 与九张图并与交付件比对。
- 文献核验：`scripts/refs_crosscheck.py` 把 27 条参考文献逐条对 Crossref/DataCite 核对（标题、首作者、年份、来源、页码），
  25 条带 DOI；2 条无 DOI（Zhu 等 2024 为 PMLR；Turner 等 2023 的 arXiv 记录改过标题）。
- 模型：Qwen2.5-3B/7B/14B/32B-Instruct、Mistral-7B-Instruct-v0.3、Phi-3.5-mini-instruct、OLMo-2-7B-Instruct
  （全部公开权重；规范任务 6 个 checkpoint，标签条件 7 个，中文复现 6 个）
- 计算：单机 8×NVIDIA L40，bfloat16；七个 checkpoint 的 revision 锁在 `ENVIRONMENT.md`

## C. 样本量与统计

- 规范任务：**4 个交叉条件 × 每条件合计 48 条 = 192 条/模型**（8 个 cover story，均衡设计下每格 8 × 6 = 48 条）；
  另有**独立第二样本**（seed 29，同设计同规模）
- 自然版任务：16 领域 × 4 格 × 8 次重复 = 512 条/模型，证据句顺序 counterbalance
- 假信念电池：11 格 × 24 条 = 264 条/模型；其中 2 格 d=0（两选项同串，lure 无定义）不进分析，
  lure 分析用 d ≥ 1 的 **9 个分歧格（216 条）**
- 微调实验：16 个评估中未出现的领域，256 条/epoch，3 epoch，每臂 3 个训练数据重复（四写法臂 2 个）；
  重复改变的是**数据抽取与呈现顺序**，模型初始化种子固定
- 中文平行复现：16 领域 × 5 条件 × 8 种渲染 = 640 条/模型（逐条读数，无 padding）
- 第二个动作任务：16 个操作场景 × 2×2（记录 × 私见）= 64 条/模型
- 双名交互（Table S11）是**纯派生分析**，取 E41（英文四条件）与 E49（中文五条件）的 per-item 值，无新采样
- 统计：条目级回归 `margin = b0 + b_Ana·s_Ana + b_self·s_self`；比率用 delta 法。
  区间全部是 95% percentile bootstrap，**重采样单位与次数按实验族写明**：标签实验的泄漏区间为条目级 10,000 次
  （同一条目内两个证据条件配对保留）；自然版污染比与标签缩减为 16 领域整块 2,000 次；provenance 为域块 10,000 次；
  交互、中文与第二个动作任务为域块 4,000 次（详见表注与 Methods "Statistics"）
- 报告的不确定性：Table 1 给点估计；Table 2 对应 Supplementary Table S4；两个独立条目样本在 S5；
  训练臂逐 seed 值在 S6 及其图注；中文与第二个动作任务的系数与区间在 S10、S12，交互在 S11，点区间图在 Figure S2

## D. 随机化与盲法

- 条目生成用固定 seed（可复现），**不是**随机化对照试验
- 无人类评分者，因此无盲法；所有指标是模型 logits 的确定性函数
- 训练臂之间唯一的差别是训练数据里出现哪些写法（Methods "Fine-tuning"）

## E. 排除标准

- 规范任务：无排除
- 自然版任务：无排除
- 假信念电池：**d = 0 的两格被排除**，因为 agent 的信念与真实位置是同一个字符串，诱饵率无定义（SI 复现节写明）
- Mistral-7B 在规范任务上系数落到噪声底（k_Ana ≈ 1），其泄漏比不报告，正文标 "---"
- Phi-3.5-mini 的训练臂在旧协议下不学习该任务，如实报告为第三家族的观察，不进入 Table S6 的主比较

## F. 复现

- `reproduce/` 含全部脚本与 JSON 产物；`python scripts/verify_numbers.py` → ALL CHECKS PASS
- 按文档化命令重跑无标签臂，与存档产物逐位一致（12 种写法 max|Δleak| = 0.0000）
- clean-room：包解压到空目录后从包内源码重建九张图与两份 PDF，页数与文本层一致

## G. Editorial Policy Checklist 要点

- 作者贡献：正文 "Author contributions" 已写实（C.Y. 设计/实现/撰写；C.C. 指导/修订；两人讨论并批准）
- 利益冲突：正文已声明 "The authors declare no competing interests."
- 资助：正文 "Funding" 已写实（吉林省科技发展计划，Grant No. 20260203045SF）
- 数据可用性：`https://github.com/813319284/NC-LLM-Psych`，随稿版本为 `tag v1.0`；仓库已公开，匿名可读（见下节）
- 预注册：本研究**未预注册**（探索性计算研究）；若表单要求说明，用这句
- 报告规范：无适用的 EQUATOR 规范（非临床、非流行病学）；统计报告遵循 Methods "Statistics" 段
- 材料转让协议：无
- AI 使用：正文 "Use of AI-assisted tools" 声明仅用于语言润色，生成数据、分析与科学内容均无 AI 参与；PI 已于 2026-12-08 确认与事实一致

## PI 已确认（2026-12-08，无需再问）

1. **署名方式：公开署名**（不选双匿名，因此无需匿名化正文/SI/仓库/元数据）
2. **投稿窗口：2026-12-15 之前**
3. **数据与代码访问：GitHub 仓库 + `tag v1.0`**，不做 Zenodo DOI；仓库已公开且匿名可读
4. **许可证：代码 MIT（`LICENSE`）、数据与产物 CC BY 4.0（`LICENSE-DATA`）**，已随包发布
5. **AI 使用披露**："仅用于语言润色"与事实一致
6. **利益冲突 / 资助 / 作者贡献**：按现稿
7. **相关在审或已发表工作：无**（重复度一项填"无"）
8. **E34 闭源模型 API 基线：不做**（不影响本稿任何结论）
