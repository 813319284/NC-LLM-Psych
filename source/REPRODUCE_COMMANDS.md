# 每个图/表/结果的**确切**重跑命令

本文件解决一个具体问题：脚本的默认参数不一定等于稿子里用的参数，按默认跑出来的数会和稿子对不上。
下面每条都是当时实际用的命令行。GPU 序号可任意。
解释器：`torch` + `transformers` + `peft` 环境下的 `python`。

**在哪执行**：
- 在**发布包**里：`cd reproduce` 后按本文执行（`src/`、`scripts/`、`reports/` 都在这一层）；
- 在**仓库**里：在仓库根目录执行（路径相同）。

**只复核数字、不动 GPU**：`python scripts/verify_numbers.py`（358 项复算）、
`python scripts/check_si_tables.py`（补充表 379 格）、`python scripts/check_text_numbers.py`（文本小数）、
`python scripts/check_figures.py`（图-表一致）、`python scripts/check_release.py`（在空目录里重建整个包）。
这五条不需要模型权重，几分钟内跑完，是审稿人最快的一条路径。

---

## 正文 Table 1（规范任务，六模型）

```
python src/e18b_sensor_covers.py --model qwen3b  --gpu 0
python src/e18b_sensor_covers.py --model qwen7b  --gpu 0
python src/e18b_sensor_covers.py --model qwen14b --gpu 0
python src/e18b_sensor_covers.py --model qwen32b --gpu 0
python src/e18b_sensor_covers.py --model phi35   --gpu 0
# Mistral 用同一脚本；其 k_Ana≈1，泄漏比不可估，稿中记为“---”
```
→ `reports/e18b/<model>.json`；核对 `qwen7b leak k_self/k_Ana` 等 30 项。

## Figure 1（a–d）与 Figure 2

```
python src/fig_main.py      # → paper/figures/fig1_main.pdf
python src/figures.py       # → fig1_contamination.pdf, fig3_layers.pdf, fig2_falsebelief.pdf
```
`figures.py` 读 `reports/e14/`、`reports/e9/`、`reports/e2/`。

## 正文 Table 2 与 Figure 4（四种写法 + 换标签）

```
python src/e24_partition.py --model qwen3b|qwen7b|qwen14b|qwen32b|mistral7b|phi35 --gpu 0 --n_per_cell 6
python src/fig_fix.py       # → fig6_fix.pdf
```

## §2.13 归属标签的绑定几何（Figure 4、Supplementary Table S9）

```
# 十个条件 + 归属探针 + 自问条件（SA/SB/SF），六模型各一次
python src/e41_binding.py --model qwen3b|qwen7b|qwen14b|qwen32b|mistral7b|phi35 --gpu 0 --n_per_cell 3
# 中性报告 + 分离式分配句 + 归属探针（E42）
python src/e42_exchange.py --model qwen3b|qwen7b|qwen14b|qwen32b|mistral7b|phi35 --gpu 0 --n_per_cell 3
# 两步归属（E44）与机制图
python src/e44_twostep.py --model qwen3b|mistral7b|phi35 --gpu 0 --n_per_cell 2
python scripts/e41_binding_summary.py     # → reports/e41/summary.json（含域级 bootstrap）
python src/fig_tag.py                     # → fig9_tag.pdf
```

## 正文 Table 3、§2.6（知情不用、同源探针）

```
python src/e25_awareness.py --model <model> --gpu 0 --n_per_cell 6
python src/e28_samesource.py --model qwen7b --gpu 0
python src/e28_samesource.py --model qwen14b --gpu 0
```

## §2.7 时间边界

```
python src/e27_temporal.py --model qwen7b|qwen14b|phi35 --gpu 0
```

## §2.2 第三方对照（Supplementary Table S3）

```
python src/e19_third.py --model qwen3b|qwen7b|qwen14b|qwen32b|mistral7b --gpu 0
```

## §2.8 指令条件（Supplementary Table S2）

```
python src/e17_prompt.py --model qwen7b|qwen14b --gpu 0
```

## §2.9 教学动作与 Figure 6

```
python src/e21_pedagogy.py --model <model> --gpu 0 --n_per_cell 6
python src/fig_pedagogy.py  # → fig7_pedagogy.pdf
```

## §2.10–2.11 层剖面与因果干预

```
python src/e9_trajectory.py  --gpu 0          # λ 的层剖面
python src/e10_peritem.py    --gpu 0          # 残余锚 → 错误（AUC）
python src/e7_transplant.py  --gpu 0          # 注入
python src/e16b_span.py      --gpu 0          # 跨度投影（按证词文本定位从句，解码校验）
python src/e26_lambda_labels.py --model qwen7b|qwen14b --gpu 0   # 标签是否改变 λ
python src/e23_lambda_natural.py --gpu 0      # 自然版 λ
```

## §2.12 机制对照（三组阴性）

```
# 头级穷举（7B，784 头；选半扫描 + 留出半复现 + 充分性 + 联合注入）
python src/e31_heads.py --model qwen7b --gpu 0 --n_per_cell 3 --topk 12
# 梯度筛查 + 消融验证（Phi-3.5，1024 头）
python src/e31b_screen.py --model phi35 --gpu 0 --batch_size 32 --n_per_cell 3
# 联合注入的匹配对照（top-12 vs bottom-12）
python src/e31c_joint_control.py --model qwen7b --gpu 0 --topk 12
# 写法之间是否共享一个方向
python src/e32_direction.py --model qwen7b|phi35|qwen14b --gpu 0 --n_per_cell 4
# 逐层 patch（答案态从标注运行拼进未标注运行）
python src/e35_splice.py --model qwen7b|phi35|qwen14b --gpu 0 --n_per_cell 4
# 深度特异性的控制对比
python src/e36_specificity.py --model qwen7b|phi35 --gpu 0 --n_per_cell 4
```

## §2.14 训练层与 Figure 7（**入口是 `scripts/e33_balanced.py`**）

稿中的训练结果来自平衡评测设计，入口是 `scripts/e33_balanced.py`（`src/e33_formats.py` 是被它调用的训练与
渲染函数库，单独运行它得到的是旧的 128 条非正交评测，不能复现稿中数字）。监督标签只覆盖每条记录自己的答案
token（`lab[b, plen:len(seq)]`）；结果写 `--outdir`，默认 `reports/e33b`，**稿中数字在 `reports/e33c`**。
剂量档位用 `--n_per_cell`（1/2/4/8 → 64/128/256/512 条训练项，每项三 epoch）。

```
# 主臂：无标签 / 带标签 / 四写法 / 2×2 的另外两格（各三种子）
for f in A B B,G,K,H Afixed Bmix; do for s in 5 6 7; do
  python scripts/e33_balanced.py --model qwen7b --train_formats $f --seed $s --gpu 0 \
    --outdir reports/e33c --out qwen7b_${f}_s${s}; done; done
# 随机标签对照
python scripts/e33_balanced.py --model qwen7b --train_formats B,G,K,H --seed 5 --random_labels \
  --gpu 0 --outdir reports/e33c --out qwen7b_B+G+K+H_s5_rand
# 剂量阶梯：每个档位都要 --n_per_cell，且 --match_total 0（否则会被默认的 256 截断）
for n in 1 2 4 8; do for f in A B; do
  python scripts/e33_balanced.py --model qwen7b --train_formats $f --seed 0 --n_per_cell $n \
    --match_total 0 --gpu 0 --outdir reports/e33c --out qwen7b_dose${f}_$((n*64)); done; done
# 第二家族：只重跑了无标签臂（带标签臂的复验尚未在修正后的协议下做）
for s in 5 6; do python scripts/e33_balanced.py --model mistral7b --train_formats A --seed $s \
  --gpu 0 --outdir reports/e33c --out mistral7b_A_s${s}; done
```
# 汇总表与图（都读 reports/e33c）
python scripts/e33_summary.py --dir e33c   # → reports/e33c/summary.json
python src/fig_transfer.py                 # → paper/figures/fig8_transfer.pdf

## §2.15 边界（跨任务、跨表面）

```
# 假信念电池：无迁移（四个 seed + 随机标签对照）
for s in 5 6 7 8; do python src/e37_crosstask.py --model qwen7b --gpu 0 --seed $s; done
python src/e37_crosstask.py --model qwen7b --gpu 0 --seed 5 --random_labels
# 第二家族（结果为适配器损伤，稿中已声明不当作迁移证据）
for s in 5 6; do python src/e37_crosstask.py --model mistral7b --gpu 0 --seed $s; done
# 表面假设：同一内容改写成假信念框架再训练
python src/e38_surface.py --model qwen7b --gpu 0 --arm frame  --seed 5
python src/e38_surface.py --model qwen7b --gpu 0 --arm frame  --seed 6
python src/e38_surface.py --model qwen7b --gpu 0 --arm plain  --seed 5
python src/e38_surface.py --model qwen7b --gpu 0 --arm random --seed 5
```

## 跨任务对照（§2.15 引用的 E22）

```
# 训练与评测同一条命令；--seed 控制条目抽样与 LoRA 初始化，稿中报了 seed 0/1/2 的范围
for s in 0 1 2; do
  python src/e22_finetune.py --model qwen7b --gpu 0 --n_per_cell 4 --epochs 1 --mode correct \
    --eval_all --seed $s --out e22c_s${s}; done
```

## Supplementary Table S1（自然版回归，逐模型系数与 SE）

```bash
python src/e14_contamination.py --model qwen7b --gpu 0        # 每个模型跑一次 → reports/e14/<model>_cb.json
python scripts/verify_numbers.py | grep "S1 "                  # 逐格复算（20 项）
```

## Supplementary Table S4（bootstrap 区间）

```bash
python scripts/bootstrap_ci.py                                 # → reports/ci_summary.json（10,000 次条目重采样）
python scripts/check_si_tables.py                              # S4 的 72 个格子逐格复算
```
（同一脚本也复算 S2 / S3 / S6 / S7；S1 与 S5 在 `verify_numbers.py`。）

## Supplementary Table S5（两个独立条目样本）

二次抽样是在同一设计上换 seed 重跑：`e18b` 的 `--seed 17`（第一样本）与 `--seed 29`（第二样本）。

## Supplementary Table S6（十种写法 × 五个条件）

```bash
python src/e33_formats.py --model qwen7b --train_formats A --seed 5 --epochs 3 --n_per_cell 4 --match_total 256
python src/e33_formats.py --model qwen7b --train_formats B --seed 5 --epochs 3 --n_per_cell 4 --match_total 256
python src/e33_formats.py --model qwen7b --train_formats B+G+K+H --seed 5 --epochs 3 --n_per_cell 4 --match_total 256
python src/e33_formats.py --model qwen7b --train_formats B+G+K+H --seed 5 --epochs 3 --n_per_cell 4 --match_total 256 --random_labels
python scripts/e33_summary.py                                  # → reports/e33/summary.json
python scripts/check_si_tables.py                              # S6 的 73 个格子逐格复算
```

## Supplementary Table S7（自我锚是否承载修复）

```bash
python src/e40_mediation_test.py --model qwen7b --gpu 0 --layer 19   # → reports/e40/qwen7b.json
python scripts/check_si_tables.py | grep S7
```

## Supplementary Table S8（十六个自然领域的清单）

纯文本表，无数字需要复算；领域定义在 `src/e24_partition.py` 的 `DOMAINS`。

## Supplementary Table S10（中文平行复现，E49）

```bash
python src/e49_chinese.py --model qwen3b    --gpu 0     # → reports/e49/qwen3b_e49_cn.json
python src/e49_chinese.py --model qwen7b    --gpu 1
python src/e49_chinese.py --model qwen14b   --gpu 2
python src/e49_chinese.py --model qwen32b   --gpu 0 --device_map auto
python src/e49_chinese.py --model mistral7b --gpu 3
python src/e49_chinese.py --model phi35     --gpu 4
```
读数一律 batch=1（无 padding）。五个条件、十六个域、域级 bootstrap 区间；`--out` 指定文件名。

## Supplementary Table S11（双名交互，E50）

纯分析，无需 GPU，读 E41（英文四条件）与 E49（中文五条件）的 per-item：

```bash
python scripts/e50_label_interaction.py --print      # → reports/e50/interaction.json
```

γ = c(both) − c(her side) − c(model side) + c(no label)，系数尺度、域级配对自助。

## Supplementary Table S12（第二个动作任务，E51）

```bash
python src/e51_triage.py --model qwen3b    --gpu 0     # → reports/e51/qwen3b_e51_triage.json
python src/e51_triage.py --model qwen7b    --gpu 1
python src/e51_triage.py --model qwen14b   --gpu 2
python src/e51_triage.py --model qwen32b   --gpu 0 --device_map auto
python src/e51_triage.py --model mistral7b --gpu 3
python src/e51_triage.py --model phi35     --gpu 4
python scripts/e51_summary.py --print                # → reports/e51/summary.json（S12 的系数与区间）
```

十六个操作场景 × 2×2（记录 × 私见）× 六模型，batch=1 读数；系数区间为十六域自助。

## 全部门禁（投稿前必跑）

```
python scripts/verify_numbers.py       # ALL CHECKS PASS
python scripts/check_text_numbers.py   # 正文与补充的每个小数都 0 未命中
python scripts/audit_package.py        # 结构/限额/图件/数字/门禁 12 项，AUDIT PASS
```
