# 主张 → 数字 → 产物（内部核对表，不进投稿包）

每一行回答同一件事：稿子里这句话凭什么。左列是**逐句**的主张（引正文原句），中列是支撑它的数字，
右列是数字存放的产物与复算入口。全部条目由 `python scripts/verify_numbers.py`（逐项复算，任一不符即非 0 退出）与
`python scripts/check_text_numbers.py`（正文与补充的每个小数）机械核对，`python scripts/audit_package.py` 再查一遍结构。

---

## 摘要

| 主张（原句） | 数字 | 产物 / 复算 |
|---|---|---|
| "six models from three families shift it by 0.18–0.99 of that effect" | 0.99 / 0.40 / 0.42 / 0.18 / 0.67（+Mistral 未解出任务） | `reports/e18b/*.json`；check `qwen3b/qwen7b/… leak k_self/k_Ana` |
| "Naming the two sources reduces the leak 1.6- to 7.0-fold" | 7.0（7B：0.90→0.13）、5.9（32B：0.70→0.12）、4.1（Phi：0.75→0.19） | `reports/e24/*.json`；§2.5 |
| "swapping the labels reverses it" | 0.58 / 1.24 / 5.05 / 5.74 / 2.87 / 1.37 | `reports/e24/*.json` 的 `*_stats` 字段；check `e24 … F ratio` |
| "The models report that the agent is unaware … and use it anyway" | 六个模型 awareness 0.938/0.964/0.938/0.906/0.779/0.484、同期 leak 0.314/0.743/0.407/0.529/1.011/0.421 | `reports/e25/<model>.json` 的 `acc_aware` 与 `leak`（`_v2` 为第二样本，未混用） |
| "removes the leak in nine phrasings, including unseen ones" | 未标注训练后 9 种写法的平均 \|leak\| = **0.058**（27 个 arm-seed 值 0.059，最大 0.14） | `reports/e33c/qwen7b_A_s*.json`、`reports/e33c/summary.json` |
| "trained on items that carry labels, its repair fails on unlabelled ones" | 带标签臂纯并置 **0.29**（基线 0.90；三种子 0.34/0.12/0.40）、四写法臂 0.48 | `reports/e33c/qwen7b_B_s*.json`、`qwen7b_B+G+K+H_s*.json` |

## §2.1 规范任务

| 主张 | 数字 | 产物 |
|---|---|---|
| k_Ana 随规模上升 | 5.28 / 9.97 / 20.01 / 33.52 | `reports/e18b/`；Table 1 |
| 泄漏随规模下降但不消失 | 0.99 → 0.40 → 0.42 → 0.18 | 同上 |
| 世界判断上自有证据权重 > 0.5 | 0.69 / 0.96 / 0.74 / 0.74 / 0.53 | 同上；Supplementary 「the same bias in judgements about the world」 |

## §2.2 第三方对照

| 主张 | 数字 | 产物 |
|---|---|---|
| Bob 的证据也进入归因（3/5 模型） | k_Bob 0.76 / 0.08 / 3.22 / −0.34 / 0.15 | `reports/e19/*.json`；Supplementary Table S3 |
| 自有证据至少不弱于旁观者 | k_self 0.87–4.48 | 同上 |

## §2.3–2.4 自然版与准确率

| 主张 | 数字 | 产物 |
|---|---|---|
| 自然版泄漏 0.50–1.30，无随规模下降 | 1.30 / 0.91 / 0.50 / 0.89 / 1.20 | `reports/e14/*_cb.json` |
| 准确率看不见泄漏（margin 塌缩） | 11.55 → 1.45 logits | `reports/e14/`；`reports/analysis/` |

## §2.5 标签的因果控制

| 主张 | 数字 | 产物 |
|---|---|---|
| 四种写法的泄漏 | 见表 2（0.33/0.93/0.49/0.71/1.36/0.80 → −0.17/0.11/0.15/0.13/0.79/0.18） | `reports/e24/`；`src/fig_fix.py` 出图 |
| 换标签后反向 | 0.58–5.74 | 同上 |
| 去掉自有证据后泄漏归零 | −0.001…0.000，acc 0.92–1.00 | 同上（format D） |

## §2.6–2.7 知情不用与时间边界

| 主张 | 数字 | 产物 |
|---|---|---|
| 归属报告正确率高、泄漏仍在 | 见表 3 | `reports/e25/` |
| 同源探针：模型认为两个报告不同源 | −11.3 / −1.2 logits；ρ −0.23 / −0.17 | `reports/e28/` |
| 时间边界 100% 正确 | 3 模型 × 192 条 | `reports/e27/` |

## §2.8–2.9 结构 vs 劝告、教学动作

| 主张 | 数字 | 产物 |
|---|---|---|
| 视角指令反而增大泄漏 | 7B 1.40 vs 中性 0.65；14B 0.47 vs 0.32 | Supplementary Table S2 |
| 私有统计量改变教学动作 | 比值 0.65/0.71/0.85/0.27/0.15、3B 反转 | `reports/e21/` |

## §2.10–2.11 表征与因果

| 主张 | 数字 | 产物 |
|---|---|---|
| 晚层自我锚被压制、残余预测错误 | λ 0.51→0.17（7B）、0.46→0.17（14B）；AUC ≤ 0.89 | `reports/e26/`、`reports/e9/`、`reports/e10/` |
| 注入自我方向使答案偏向自有知识 | −4.73（α=1）/ −7.01（α=2）；世界事实 +0.17、随机 −0.47；跨条目保留 −3.31 | `reports/e7/` |

## §2.12 修复**不是**什么

| 主张 | 数字 | 产物 |
|---|---|---|
| 无单头承载、前 12 头联合只回收 0.15 | 最大单头 0.044、中位 −0.0005、对照 −0.017、top-12 0.15 vs bottom-12 +0.05 | `reports/e31/`、`reports/e31c/` |
| 第二家族同样 | Phi 最大 0.117、对照 −0.001 | `reports/e31b/` |
| 不是单一方向 | 余弦 0.266、跨写法注入中位 0.02 | `reports/e32/` |
| 深度非归属特异 | 7B onset 20/20/19、Phi 19/19/18 | `reports/e36/` |

## §2.13 经典假信念

| 主张 | 数字 | 产物 |
|---|---|---|
| 诱饵率随规模下降但不到零 | 0.542 → 0.046；14B 0.208 | `reports/e2/`、`reports/e4/` |

## §2.14 训练层（压轴）

| 主张 | 数字 | 产物 |
|---|---|---|
| 未标注训练：9 种写法近零、两种顺序都近零 | 0.03 / 0.03；最大 \|leak\| 0.14 | `reports/e33c/`（`qwen7b_A_s5/6/7`） |
| 带标签训练：纯并置留 0.29、Ana 在前 0.43 | 0.29（0.34/0.12/0.40）、0.43（0.58/0.14/0.56） | `reports/e33c/qwen7b_B_s*.json` |
| 2×2：标签是主效应、顺序覆盖是交互项 | Afixed 0.01/0.13、Bmix 0.22/0.20 | `reports/e33c/`（`qwen7b_Afixed_s*` / `qwen7b_Bmix_s*`） |
| 随机标签对照 at chance | acc 0.50 | `reports/e33c/qwen7b_B+G+K+H_s5_rand.json` |
| 第二家族（仅无标签臂复验） | Mistral 纯并置 −0.01 / 0.02；两顺序 −0.01 / 0.03 与 −0.00 / 0.02 | `reports/e33c/mistral7b_A_s*.json` |

## §2.15 边界

| 主张 | 数字 | 产物 |
|---|---|---|
| 假信念任务无迁移 | 0.208 → 0.219/0.229/0.229/0.354；对照 0.281 | `reports/e37/*.json` |
| 自我锚不是修复的通道（E40） | 标注 0.114；投影掉自我方向 → 0.190（只回收 9%）；随机方向 0.112 | `reports/e40/qwen7b.json` |
| 深度 patch 非归属特异 | 7B/Phi 的三种对比同期定型 | `reports/e36/` |
| 表面假设也被否掉 | 框架臂 0.250/0.302，且纯并置只降到 0.359/0.416（对照 −0.017） | `reports/e38/*.json` |
| 规范任务不降泄漏 | 0.73 vs 0.40，acc 0.59→0.69 | `reports/e22/qwen7b_correct_all.json` |


## §2.13 归属标签的绑定几何（v16 新增，E41/E42/E44）

| 主张（原句） | 数字 | 产物 / 复算 |
|---|---|---|
| "无标签时归属问句接近随机，双标签后几乎满分" | 0.21–0.77 → 0.98–1.00（六模型）；OLMo 0.33（名称先验） | `reports/e41/summary.json` 的 `comprehension`；check `e41 provenance probe …` |
| "命名一侧不算半个修复" | her side 0.95、own side 1.19（相对无标签的中位） | `reports/e41/summary.json` 的 `conds.Eo/Es`；check `e41 … side only` |
| "前置/后置命名修，匿名头只修一点" | 0.20 / 0.15 vs 0.78（D0） | `conds.B/C/D0`；check `e41 prefix/suffix/unnamed header` |
| "提及顺序无关" | D 0.44 与 D2 0.44（每模型 bootstrap 区间重叠） | `conds.D/D2`；check `e41 named header, reversed/original mention` |
| "分离式分配读得出、且换掉它就换答案" | 读出 0.79（最弱）–1.00；交换位移＝内容效应的 0.40–1.15（六个主 checkpoint），OLMo 0.30 | `reports/e42/align_summary.json` 的 `named.ratio`（按正确答案方向对齐后）；check `e42 align …` |
| "位置式分配同样" | 读出 0.88–1.00；位移 0.14–1.06 | `reports/e42/align_summary.json` 的 `position.ratio`；check `e42 align …` |
| "标签压过证词" | F 条件 2.39–11.75× 基线；同期探针 0.95–1.00 按标签 | `conds.F` 与 `comprehension.F`；check `e41 exchanged labels` |
| "视角局部（不是全局重绑定）" | SF 无镜像：c_mine 仍主导（3b 11.1/3.1、14b 26.2/17.2） | `conds.F/SF` 的 `c_mine/c_hers` |
| "不是'多想一步'" | own/tell/ctrl：3b 0.14/−0.12/0.44；mistral 0.49/0.56/0.59；phi 0.63/0.51/0.59 | `reports/e44/*.json` 的 `arms` |
| "128 条就够、512 条带标签仍不教会" | A：0.25/0.04/0.04/0.01（64/128/256/512）；B：1.03/0.52/0.33/0.26 | `reports/e33c/qwen7b_doseA_*.json`、`qwen7b_doseB_*.json` 的 `after.A.leak`；check `e33dose …` |

## 讨论中的收尾主张

| 主张 | 依据 |
|---|---|
| 三个数（泄漏 / 供上边界后 / 反转顺序后）可定位模型 | 分别来自 §2.1、§2.5、§2.14 的同一批条目，三项都已单独复算 |
| "capability 不消除它" | 规范版 0.99→0.18 但自然版 1.30→0.89 无单调下降（§2.1 vs §2.3） |
