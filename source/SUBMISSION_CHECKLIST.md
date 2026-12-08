# 投稿前清单（PI 用，按顺序做，30 分钟内可完成）

## 0. PI 已拍板（2026-12-08，全部落实）

- [x] 作者与单位：`Chen Yang` / `Chunyi Chen`（CUST），已写入 `source/main.tex`
- [x] Author contributions / Competing interests / Funding：正文末四节已写实，PI 确认照发
- [x] **署名方式：公开署名**（不走双匿名）
- [x] **投稿日期：2026-12-15 之前**
- [x] **不做 Zenodo DOI**：availability 用仓库 + `tag v1.0`
- [x] **许可证：代码 MIT（`LICENSE`）+ 数据与产物 CC BY 4.0（`LICENSE-DATA`）**
- [x] **公开仓库已就绪**：`https://github.com/813319284/NC-LLM-Psych`（`main` = 本包，`tag v1.0`），
      匿名校验 608/608 文件一致、`manuscript.pdf` 的 sha256 相同
- [x] **AI 使用披露**："仅用于语言润色"PI 确认与事实一致
- [x] **相关在审/已发表工作**：PI 确认无同类在投件，重复度一项可按"无"填写

## 0.5 上传三步（GPT 054 给的顺序，按系统实际字段顺序可微调）

1. **填元数据与声明**：文章类型选 Article + 对应 Collection；标题/摘要、全部作者与单位、通讯作者、
   contributions、competing interests、funding、Data/Code availability、**AI 使用披露**、政策确认。
2. **上传文件**：当前版本（`dist/` 下最新的 `NC-LLM-Psych_v*`）的 `manuscript.pdf`、`supplementary.pdf`、cover letter、Reporting Summary（如需）、
   系统要求的图件；核对仓库 DOI 与本包一致。首投允许正文与图合并为单一 PDF。
3. **核对系统合成版并提交**：打开系统生成的审稿 PDF，逐页看作者/图/表/SI/公式/符号与文件版本，
   必填项清零后再点 Submit，记下投稿编号。

## 1. 先跑十一道路门 + AUDIT（2 分钟）

```bash
cd /home/star/IEEE/NC-LLM-Psych
N=/home/star/miniconda3/envs/nc1/bin/python
PKG=$(ls -d dist/NC-LLM-Psych_v* | sort -V | tail -1); echo "$PKG"
$N scripts/verify_numbers.py            # ALL CHECKS PASS
$N scripts/check_text_numbers.py        # 两个文件都 "0 not found in reports/"
$N scripts/check_figures.py             # FIGURES CONSISTENT WITH THE MANUSCRIPT
$N scripts/check_si_refs.py             # SI REFERENCES CONSISTENT
$N scripts/check_si_tables.py           # SI TABLES CONSISTENT WITH THE ARTEFACTS
$N scripts/check_text_vs_table.py       # QUOTED NUMBERS MATCH THE TABLES THEY CITE
$N scripts/check_ranges.py              # RANGES CONSISTENT
$N scripts/check_splits.py              # SPLITS ARE DISJOINT
$N scripts/check_stimulus_manifest.py   # STIMULUS MANIFEST CONSISTENT
$N scripts/check_claims_binding.py      # QUOTED NUMBERS BOUND TO THEIR CELLS
$N scripts/check_wording.py             # WORDING CONSISTENT WITH THE ARTEFACTS
$N scripts/audit_package.py --pkg "$PKG"   # AUDIT PASS
```
任何一条非 0 退出 → 先别投，把输出发给执行体。
（括号里的项数随改动浮动，**判据只看退出码与最后一行**。）

最后再跑一条**交付包自检**（在临时目录里重建整个包）：

```bash
$N scripts/check_release.py --pkg "$PKG"   # RELEASE SELF-CHECK PASS（退出码 0）
$N scripts/refs_crosscheck.py              # 27 条文献对 Crossref/DataCite 逐条核对（需联网）
```

它做的事：把包拷到空目录 → 跑上面十一道门 + audit → 从包内脚本重建 9 张图并与交付图比对
（逐字节，不同则比文本层）→ 从包内源码重建两份 PDF 并与交付 PDF 比对页数与文本层。
**投稿前必须退出码 0**：它保证"审稿人拿到的那个包，能自己重建出全部证据"。
退出码 2 = 门禁与 PDF 都过了、但缺 matplotlib/Pillow 跳过图件重建，**不算通过**；
按包内 `requirements.txt` 装好再跑。审稿人从包内 `reproduce/` 直接跑同名命令即可（已支持无参数）。

> 若你刚改过 `main.tex`/`supplementary.tex`：`tex.py build` → 重新 `build_package.py` → 再跑门禁。
> 本窗口曾因漏掉这一步，导致包内 PDF 与包内源码不一致。

## 2. 上传的文件（都在 `$PKG`，即 `dist/` 下最新的 `NC-LLM-Psych_v*`）

| 投稿系统要的 | 用哪个文件 |
|---|---|
| Manuscript (PDF) | `manuscript.pdf`（19 页，7 图 3 表） |
| Supplementary information (PDF) | `supplementary.pdf`（15 页，17 张表） |
| Cover letter | `source/cover_letter.md`（转成 PDF 或直接粘贴） |
| Reporting Summary | **需在系统里填表**；草稿见 `source/REPORTING_SUMMARY_DRAFT.md` |
| Editorial Policy Checklist | 同上，草稿同一文件后半部分 |
| LaTeX source（通常修订阶段才要） | `source/`（不含 `build/`，可独立编译） |
| Data/Code | `reproduce/` 或把 `reproduce/` 传到仓库后填 DOI |

## 2b. 官方硬指标（已逐条核过，投稿系统会用这些卡人）

| 指标 | NC 要求 | 本稿 |
|---|---|---|
| 摘要 | ≤150 词 | **147** |
| 正文（不含图注与 Methods） | ≤6,000 词 | **5,991** |
| 显示项（图 + 表） | ≤10 | **10**（7 图 + 3 表；领域表已移入 SI 作 S8） |
| 参考文献 | ≤70 | **27**（25 条带 DOI，`scripts/refs_crosscheck.py` 逐条对过；2 条无 DOI：Zhu 等 2024 为 PMLR、Turner 等 2023 的 arXiv 记录改过标题） |
| 单条图注 | ≤350 词 | **154**（最长） |
| 标题 | 简短 | **13 词** |
| 位图分辨率 | ≥300 dpi | **327**（假信念热图；其余六图为矢量） |
| 字体嵌入 | 全部 | **30 个字体全部嵌入** |
| 可提取文本 | 有 | 40k+ 字符 |

## 3. 必须由 PI 决定的事项（其余都由门禁覆盖）

1. **仓库 DOI** —— 正文 `Data availability` 与 `Code availability` 两节里现在写的是仓库 URL
   （`https://github.com/813319284/NC-LLM-Psych`，各 1 处）；如果要换 Zenodo DOI，两处一起换，
   换完重跑第 1 步（`check_release` 会核对包内 README 与本包一致）。
2. **作者名单与顺序**、单位、通讯作者邮箱 —— 现为 `Chen Yang` / `Chunyi Chen`（CUST），
   要改就改 `source/main.tex` 的 `\author{...}`，重新 `tex.py build` + `build_package.py`。
3. **Author contributions** —— 现为 "C.Y. designed … C.C. supervised …"，如与事实不符请改。
4. **Competing interests** —— 现稿写的是 "The authors declare no competing interests."，如不成立请改。

另有一项门禁覆盖不到、必须人工确认：**AI 使用披露**（`Use of AI-assisted tools` 一节，
现写"仅用于语言润色"；如实描述才能过编辑政策审查）。

改完后**重跑第 1 步**（字数、数字、图-表一致性、包内一致性都还在门禁里）。

## 4. 投稿口径提醒（与特刊相关）

- 投的是 **Nature Communications**，Collection: *Large language models in psychology*，截稿 2026-12-15。
- 征稿页写明 machine psychology 更偏 *Communications AI & Computing*，但明确允许作者自选期刊，
  且 out of scope 时编辑会建议转投而不是直接拒。cover letter 已按"人类心理学理论（anchoring /
  source monitoring）+ 机器侧因果证据"的口径写，与特刊的心理学取向对齐。
- 本稿**无人类被试**：Reporting Summary 里逐项声明为 Not applicable，不要留空。

## 5. 送出去之前最后看一眼这四处

1. `manuscript.pdf` 第 1 页的标题与作者信息；
2. Fig. 1 的 caption 与 Fig. 7 的 caption（这两张是本稿的主图）；
3. `supplementary.pdf` 的 Table S4（bootstrap 区间）与 Table S5（两个独立条目样本）；
4. `source/cover_letter.md` 的最后一段（复现性声明）。

## 6. 已知的、不必再改的三件事

1. **Mistral-7B 的规范任务泄漏比标 "---"**：其 k_Ana ≈ 1，比率无定义；正文与图都如实处理。
2. **闭源前沿模型未测**：设计需要 logits 与激活；`src/e34_closed.py` 备好了纯行为版本，等 API 预算。
3. **机制没有"归属在哪里被计算"的正面定位**：head / 方向 / 深度三组都是阴性，且各有对照；
   正文已把主张限定在"已测的干预"。这是本稿的诚实边界，不再追加实验。
