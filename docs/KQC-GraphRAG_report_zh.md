# 知识质量控制优先：面向多模态痴呆诊断的 KQC-GraphRAG 与门控 GraphLLM 证据融合

**KQC-GraphRAG: Knowledge Quality Control and Gated GraphLLM Evidence for Multimodal Dementia Diagnosis**

作者：________  
单位：________  
代码与聚合结果：https://github.com/________/KQC-GraphRAG

---

## 摘要

GraphRAG 与 GraphLLM 为知识增强的多模态临床诊断提供了新路径，但其收益高度依赖患者级知识查询的质量。本文首先审计 DemRKGL 基线在 ADNI、AIBL、NACC 三个痴呆队列上的患者—知识图谱映射。我们发现，AIBL 全部 516 条查询都包含标签级节点（Alzheimer disease、Dementia），其中 315 条只包含同一组 11 个恒定节点；而 ADNI 与 NACC 的查询本身具有患者特异性。针对这一问题，我们提出 KQC（Knowledge Quality Control）：删除标签级节点、恒定/通用节点，仅对 APOE ε4 携带者重新加入 APOE，仅对 MMSE≤24 或 CDR≥0.5 的患者重新加入 Cognitive impairment。KQC 将 AIBL 的 test macro-F1 从 0.656 提升到 0.761（+0.105，配对 bootstrap p=0.014；10 seeds +0.099，p=0.015），AUC 提升为正趋势但不显著。随后我们实现 GraphRAG 路径检索、LLM 证据仲裁与门控 GraphLLM 证据头（M8）：M8 在 NACC 上相对 KQC 进一步获得 +0.0115 F1（p=0.0017），但在 AIBL 上中性、在 ADNI 上不显著；其 NACC AUC 增量不显著（p=0.100）。作为路线 A 的关系感知 R-GCN 子图编码（M9）在 AIBL 上低于 KQC。结果表明：知识质量控制是 GraphLLM 证据发挥作用的前提；GraphLLM 的增益是队列条件性的，而非全面 SOTA。PrimeKGL 在 ADNI 上仍最强。代码与聚合结果见上述 GitHub 链接。

**关键词：** 痴呆诊断；多模态学习；知识图谱；GraphRAG；GraphLLM；知识质量控制；统计显著性

## Abstract

Graph retrieval-augmented generation (GraphRAG) and graph large language models (GraphLLMs) are promising for knowledge-grounded clinical diagnosis, but their benefit depends on the quality of the patient-specific graph query. We audit the patient-to-knowledge-graph mappings of the DemRKGL baseline on ADNI, AIBL, and NACC. On AIBL, all 516 queries contain label-level nodes (`Alzheimer disease`, `Dementia`), and 315/516 contain only the same 11 constant nodes. We propose KQC, a deterministic knowledge quality control step that removes label-level, constant, and generic nodes and re-introduces APOE and cognitive nodes only for the corresponding patients. KQC improves AIBL test macro-F1 from 0.656 to 0.761 (+0.105, paired bootstrap p=0.014; 10 seeds +0.099, p=0.015), while its AUC gain is not significant. We then implement a GraphRAG/GraphLLM evidence pipeline and a gated evidence head (M8). M8 adds +0.0115 macro-F1 over KQC on NACC (p=0.0017) but is neutral on AIBL and not significant on ADNI; its NACC AUC gain is not significant (p=0.100). A relation-aware R-GCN subgraph variant (M9) does not exceed KQC. These results show that knowledge quality control is a prerequisite for GraphLLM evidence to help, and that GraphLLM gains are cohort-dependent rather than universal. Code and aggregate results: https://github.com/________/KQC-GraphRAG.

---

## 1 引言

阿尔茨海默病（AD）及其前驱阶段 MCI 的诊断，通常依赖多模态信息：脑 MRI、临床记录（EHR）和生物/认知指标（BIO）。知识图谱（KG）能够为每个患者提供医学概念和关系路径，因此 GraphRAG 与 GraphLLM 成为知识增强诊断的自然选择。然而，GraphRAG 不是“加了就涨”的万能模块：它要求图本身质量可靠、检索覆盖充分、关系路径确实包含患者特异证据。若图谱查询对所有患者都一样，LLM 只是在放大一个恒定先验。

本文从一个具体的质量问题出发。我们审计了 DemRKGL 基线的患者查询，发现 AIBL 的查询几乎完全退化：516/516 条都含 `Alzheimer disease` 与 `Dementia`，315/516 条只有 11 个恒定节点，只有 201 条包含 `Memory impairment`。相反，ADNI 与 NACC 的查询本身已经患者特异。这提出了一个可检验的问题：**在患者查询质量差的队列上，先做知识质量控制是否比继续堆叠 GraphLLM 更有效？**

我们提出 KQC（Knowledge Quality Control），一个确定性的知识映射清洗步骤。KQC 删除标签级、恒定和通用节点，并在满足临床条件时重新引入患者特异节点。KQC 仅依赖输入特征（APOE、MMSE、CDR）和预先设定的临床阈值，不使用测试标签。随后，我们实现 GraphRAG 路径检索与 LLM 证据仲裁，并把 LLM 证据接成门控的 GraphLLM 证据头（M8）；同时实现关系感知 R-GCN 子图编码（M9）作为路线 A。

主要贡献如下：

1. **发现并量化患者查询缺陷**：AIBL 的 11 个恒定节点、100% 标签节点、315 条恒定-only 查询；
2. **KQC**：一个可复现、可解释的知识质量控制方法，显著提升 AIBL F1；
3. **完整的 GraphRAG/GraphLLM 评估**：M4–M9 六个变体；M8 在 NACC 上获得显著 F1 增量；M9 是负结果；
4. **队列感知的结论**：KQC 是主要稳定性能来源，GraphLLM 是队列条件增益；不声称全面 SOTA。

---

## 2 相关工作

**GraphRAG 与 GraphLLM。** GraphRAG 原始工作（Edge et al., 2024）通过 LLM 构建图索引与社区摘要，主要面向全局查询式摘要。GraphLLM（Chai et al., 2023）把图编码器与 LLM 结合，提升图推理能力。Think-on-Graph（Sun et al., 2024）让 LLM 在知识图谱上做多跳推理。GNN-RAG（Mavromatis et al., 2025）用轻量 GNN 检索路径，再由 7B LLM 完成 KGQA。这些工作说明图检索与 LLM 结合是有效的，但主要证据来自问答/推理任务，而非小样本表格化临床分类。

**GraphRAG 的条件性。** 近期研究指出 GraphRAG 在很多真实任务上并不稳定优于普通 RAG（When to use Graphs in RAG，ICLR 2026）；医学 GraphRAG 综述也把图构建质量、上下文感知检索、生成忠实性与流程级评估列为四个瓶颈。CKD 指南决策支持研究同样发现 GraphRAG 的临床正确性并不稳定。我们的 AIBL 结果与这些结论一致：图质量和覆盖不足时，GraphLLM 很难靠提示词或路径特征弥补。

**关系图编码。** R-GCN（Schlichtkrull et al., 2018）与 Graph Transformer（Shi et al., 2020）为“关系感知子图编码”提供了基础。M4/M5 的路径平均向量丢掉了关系语义，因此我们用 M9 检验：把 2-hop 子图交给关系感知 R-GCN，是否比路径向量更强。

**多模态痴呆诊断。** 本文使用 ADNI、AIBL、NACC 三个公开队列；基线采用 DemRKGL/PrimeKGL 范式，以 MRI、EHR、BIO 与 KG 联合分类。我们保留原始数据划分与评估协议，以保证比较公平。

---

## 3 数据与知识质量审计

### 3.1 队列与划分

| 队列 | 患者数 | NC | MCI | AD |
|---|---:|---:|---:|---:|
| ADNI | 837 | 211 | 475 | 151 |
| AIBL | 516 | 358 | 86 | 72 |
| NACC | 3708 | 2116 | 879 | 713 |

所有记录均为唯一患者。采用固定 64%/16%/20% 的 train/validation/test 划分；主结果报告 seed 11、23、37、51、67 的 5-seed 均值与标准差；AIBL 另做 10-seed 稳健性。MRI 特征为 3D CNN 输出的 64 维向量，EHR/BIO 为表格特征；AIBL 沿用原始无缩放协议，ADNI/NACC 使用训练集中位数填充与标准化。

### 3.2 AIBL 查询缺陷

审计结果：

- 11 个节点出现在 100% 的 AIBL 查询中，包括标签级节点 `Alzheimer disease` 与 `Dementia`；
- 315/516 条查询只有这 11 个恒定节点；
- `Memory impairment` 仅在 201/516 条查询中出现；
- KQC 后，235/516 条患者有至少一个 KG 节点；281 条无节点，其中 278 条为 NC、3 条 MCI、0 条 AD。

KQC 后的节点分布呈现强类别条件性（图 2）：

| AIBL 类别 | Memory | Cognitive | APOE | 无 KG 节点 |
|---|---:|---:|---:|---:|
| AD | 95.8% | 100.0% | 19.4% | 0.0% |
| MCI | 77.9% | 93.0% | 11.6% | 3.5% |
| NC | 18.2% | 5.9% | 2.8% | 77.7% |

因此，KQC 并非“把知识删光”，而是把恒定的先验转换为类别条件化的患者证据。AIBL 的覆盖率只有 45.5%，这是方法的局限；但从类别看，所有 AD 与绝大多数 MCI 都有节点，而无节点者几乎全是 NC。

![图 2 AIBL 节点分布的类别条件性](../figures/heatmap_kqc_by_class.png)

*图 2：KQC 后 AIBL 各诊断类别的节点覆盖率。`Cognitive impairment` 在 AD 中 100%、MCI 中 93%，而 77.7% 的 NC 没有 KG 节点。*

---

## 4 方法

### 4.1 总体框架

![图 1 KQC-GraphRAG 框架](../figures/architecture.png)

*图 1：KQC-GraphRAG 框架。KQC 清洗患者查询；GraphRAG 检索 2-hop 路径并由 LLM 仲裁；M3 为 KQC 多模态主干；M8 在冻结 M3 上接门控 GraphLLM 证据头。M9 是关系感知 R-GCN 子图路线，作为负结果对照。*

框架分为四个阶段：

1. **KQC 查询生成**：从原始患者映射中删除标签/恒定节点，按临床条件加入 APOE/Cognitive；
2. **GraphRAG 证据检索**：以 KQC 节点为起点检索 2-hop 路径，由 Qwen 仲裁；
3. **M3 多模态主干**：MRI/EHR/BIO 编码器与 KQC 节点序列做交叉注意力，输出分类 logits；
4. **M8 门控证据融合**：冻结 M3，仅训练一个小证据头与门控，验证集决定是否启用。

### 4.2 KQC

KQC 的规则如下：

1. 删除标签级节点：`Alzheimer disease`、`Dementia`；
2. 删除恒定/通用节点：AIBL 的 11 节点核心，以及通用的 `MAPT`、`APP`、`PSEN1`、`PSEN2`、`TREM2`、`GFAP`、`NEFL`；
3. 仅当 `apoe >= 1` 时加入 `APOE`；
4. 仅当 `MMSE <= 24` 或 `CDR >= 0.5` 时加入 `Cognitive impairment`；
5. 保留原始的患者特异 `Memory impairment`。

这些阈值是临床常用阈值，在 test 评估前固定，不使用测试标签。

### 4.3 GraphRAG/GraphLLM 证据

路径检索从患者 KG 节点出发，检索 2-hop 路径，排除 1-hop 路径，并优先保留基因/蛋白/通路等机制关系；phenotype 路径最多 3 条兜底。每条患者最多保留 top-20 候选路径。LLM 使用本地 Qwen2.5-7B-Instruct-AWQ（vLLM）；输入只包含患者上下文与候选路径，不含诊断标签和文件名；输出 JSON 必须包含合法 `path_id`，否则 fallback。

9 维 evidence 向量包括：是否有证据、覆盖率、选中数量、平均 relevance、平均 conflict、AD/MCI/NC 的最大 support、机制路径比例。AIBL 516 条记录中，281 条无候选路径（fallback），4 条有候选但 LLM 未选，231 条有选中；总 token 204,373，平均约 396 tokens/患者，仲裁延迟约 5 s/条（20 条 smoke 测试估计）。

### 4.4 M8：门控 GraphLLM 证据头

M8 是一个保守的 late-fusion 模块：

$$
\hat{y} = \arg\max \left( f_\theta(x, q_{\text{KQC}}) + g \cdot h_\phi(e) \right),
$$

其中 $f_\theta$ 是冻结的 M3 多模态主干，$q_{\text{KQC}}$ 是 KQC 节点序列，$e$ 是 9 维 LLM evidence，$h_\phi$ 是小 MLP，$g$ 是标量门控。初始化时 $h_\phi(e)=0$，因此 epoch 0 精确等价于 KQC；验证集在每个 seed 上选择是否使用 evidence head。测试集只用于最终评估。

在 AIBL 上 2/5 个 seed 选择 epoch 0；在 NACC 上 3/5 个 seed 使用非零 head；在 ADNI 上 2/5 个 seed 选择 epoch 0。该设计保证 evidence 只有在验证集支持时才被使用。

### 4.5 M9：GraphRAG-Subgraph/R-GCN

作为路线 A，M9 以 KQC 节点为 seed，检索 2-hop 子图；节点特征为 TransE 嵌入，边为 18 类关系；用两层关系感知 R-GCN 编码，再用 seed 节点表示替换 KQC 序列。M9r 额外把 KQC 序列作为残差加回。二者都使用同一多模态分类器、同一划分与 5 seeds。

---

## 5 实验

### 5.1 设置

- 基线：DemRKGL（M2）、PrimeKGL；
- 主方法：KQC（M3）、最终 M8；
- 变体：M4 确定性路径向量、M5 LLM 选路径、M6 9 维 evidence 拼 BIO、M7 LLM 机制节点、M9a/M9r R-GCN 子图；
- 指标：macro-F1、macro one-vs-rest AUC，5-seed mean ± SD；
- 统计：逐记录配对 bootstrap/permutation，10,000 次，报告 95% CI 与 p 值；
- 训练：200 epoch；AIBL 5 seeds；AIBL 另做 10 seeds；M8 的 head 使用验证集选择；测试集不参与选择。

### 5.2 主结果

| 队列 | DemRKGL (M2) | PrimeKGL | KQC (M3) | M8 (ours) |
|---|---:|---:|---:|---:|
| ADNI F1 | 0.760 ± 0.021 | **0.772 ± 0.018** | 0.760 ± 0.025 | 0.750 ± 0.017 |
| ADNI AUC | 0.915 ± 0.009 | **0.916 ± 0.010** | 0.914 ± 0.008 | 0.914 ± 0.009 |
| AIBL F1 | 0.656 ± 0.026 | 0.663 ± 0.029 | **0.761 ± 0.009** | 0.761 ± 0.015 |
| AIBL AUC | 0.895 ± 0.013 | 0.898 ± 0.010 | 0.931 ± 0.005 | **0.933 ± 0.005** |
| NACC F1 | 0.745 ± 0.010 | 0.750 ± 0.012 | 0.747 ± 0.014 | **0.758 ± 0.007** |
| NACC AUC | 0.914 ± 0.004 | **0.918 ± 0.003** | 0.915 ± 0.005 | 0.916 ± 0.004 |

![图 3 最终主结果](../figures/final_main_results.png)

*图 3：最终 5-seed 主结果。M8 在 AIBL AUC 与 NACC F1 上最好；KQC 的 AIBL F1 略高；PrimeKGL 在 ADNI 上最强。*

主要结论：

1. **AIBL**：KQC 是主要增益来源。M3 vs M2 F1 +0.105（p=0.014）；10 seeds +0.099（p=0.015）；AUC +0.035，p=0.081（5 seeds）/0.113（10 seeds），不显著。
2. **NACC**：M8 vs M3 F1 +0.0115（p=0.0017）；M8 vs M2 F1 +0.0138（p=0.0010），AUC +0.0024（p=0.035）。但 M8 vs M3 的 AUC 不显著（p=0.100）。
3. **ADNI**：M8 无显著增益；PrimeKGL 仍最强。
4. **不能声称全面 SOTA**：没有方法在三个队列所有指标上最好。

### 5.3 消融与组件

AIBL 消融如下：

| 方法 | F1 | AUC |
|---|---:|---:|
| DemRKGL (M2) | 0.656 | 0.895 |
| KQC (M3) | **0.761** | 0.931 |
| M4 路径向量 | 0.671 | 0.897 |
| M5 LLM 选路径 | 0.738 | 0.923 |
| M6 LLM evidence | 0.762 | 0.934 |
| M7 LLM 机制节点 | 0.718 | 0.918 |
| M8 KQC + gated GraphLLM | 0.761 | **0.933** |
| M9a 子图 + R-GCN | 0.743 | 0.925 |
| M9r 子图 + R-GCN + KQC residual | 0.739 | 0.926 |

KQC 组件消融：

| AIBL | F1 | AUC |
|---|---:|---:|
| DemRKGL 原始 | 0.656 | 0.895 |
| KQC reduce-only | 0.666 | 0.903 |
| KQC full | **0.761** | **0.931** |

Reduce-only 只删除标签/恒定/通用节点；full 额外加入 APOE 与认知节点。full vs reduce-only 的 F1 +0.095（p=0.018）：**主要收益来自患者特异扩展，而不是单纯去噪**。

![图 4 KQC 组件消融](../figures/component_ablation.png)

*图 4：KQC 组件消融。只删除噪声节点的收益很小，患者特异扩展贡献主要增益。*

### 5.4 为什么 GraphLLM 只在 NACC 上提升

AIBL 只有 45.5% 的患者有 KQC 节点；281 个无节点者中 278 个是 NC。对 NC 而言，疾病知识路径不存在，强行补疾病节点在临床上不合理；对 AD/MCI，KQC 节点已经充分。因此 M8 在 AIBL 上中性。

ADNI 的 evidence 特征没有显著收益，M8 略低（p=0.077 vs KQC），说明 evidence 在该队列上有噪声/过拟合趋势。NACC 样本量最大（3708），evidence 更充分，M8 的 head 被验证集选中并带来 F1 +0.0115。

### 5.5 缺失模态与效率

| 队列 | Full F1 | Drop BIO | Drop KG | Drop MRI | Drop EHR |
|---|---:|---:|---:|---:|---:|
| AIBL | 0.761 | 0.488 | 0.640 | 0.773 | 0.801 |
| ADNI | 0.760 | 0.458 | 0.637 | 0.752 | 0.776 |
| NACC | 0.747 | 0.354 | 0.644 | 0.741 | 0.736 |

BIO 最重要，KG 第二；MRI 贡献很小，原因是当前 MRI 特征是随机初始化、冻结的 3D CNN 输出。EHR 贡献有限，部分队列去掉 EHR 甚至略升，提示当前临床特征存在冗余。

AIBL 的 LLM 仲裁总 token 204,373（约 396/患者），延迟约 5 s/条。M8 的 GraphLLM 只在 NACC 上显著提升 F1，成本-性能并不全面占优；KQC 以 0 token 获得 AIBL 主要增益。

---

## 6 讨论

### 6.1 结果的含义

KQC 的有效性说明：对于这个任务，**“知识查询质量”比“再把证据表示做复杂”更基础**。AIBL 原始查询是恒定先验，KQC 用患者特征把查询变成类别条件化证据，因此 F1 大幅提升。M9 的 R-GCN 子图在表示上更强，却没有超过 KQC，说明在覆盖不足时，换编码器无法弥补缺失证据。

M8 的 NACC 增益说明 GraphLLM 不是完全无效：在 evidence 充分、样本量大的队列上，门控证据头可以贡献额外 F1。但 AIBL 与 ADNI 的结果说明它并非普适。我们因此把最终系统定义为“KQC 主干 + 门控 GraphLLM 证据”，而不是“LLM 取代知识分支”。

### 6.2 与文献的关系

GraphRAG 原始工作与 GNN-RAG、GraphLLM 等工作表明图检索和 LLM 在图推理/KGQA 上有效；但 GraphRAG 综述与近期实证研究指出，其收益依赖图质量、检索与任务类型，且在不少真实任务上不如 vanilla RAG。我们的结果与这一条件性一致：AIBL 的图查询质量差，GraphLLM 无增益；NACC evidence 充分，GraphLLM 有小幅显著增益；ADNI 则没有。

### 6.3 对任务书目标的回应

任务书要求“尝试使用 GraphRAG 等图智能体与图语言模型代替原 Relational GCN 等模块，重构项目，提升其综合性能，进行横向 SOTA 对比和纵向模块消融”。我们的回应是：

- 实现了 2-hop 路径检索、LLM 仲裁、9 维证据、M4–M8 多个 GraphLLM 变体；
- 实现了 M9 R-GCN 子图路线，作为“替代知识分支”的尝试；
- 横向对比了 PrimeKGL、DemRKGL、KQC、M8；
- 纵向消融了 M4–M9、KQC reduce/full、缺失模态；
- 发现 GraphLLM 的增益是队列条件性的：NACC F1 显著，AIBL 中性，ADNI 不显著；
- 因此不声称全面 SOTA；KQC 是主性能来源，M8 是最终系统。

---

## 7 局限

1. KQC 仅在 AIBL 上有显著增益；AIBL 的覆盖率只有 45.5%，281 个无节点患者中 278 个为 NC；
2. AIBL AUC 仅趋势显著；NACC 上 M8 vs M3 的 AUC 不显著；
3. MRI 分支很弱：使用随机、冻结的 3D CNN，未来应换预训练 3D 医学影像模型；
4. 没有跨队列零样本迁移；三个队列特征 schema 不同；
5. 没有做因果推断；EHR 只有病史代理，没有连续血压/血糖/血脂；
6. 任务书中的 “Relational GCN” 在提供的基线代码中实际是 TransE 实体序列 + attention，不是标准 R-GCN；本文称其为“原 DemRKGL 知识分支”；
7. 5 seeds 的统计已做配对 bootstrap，但未做多重比较校正；AIBL 为主队列，其他为探索性。

---

## 8 结论

本文从患者知识查询质量出发，提出 KQC，并在三个痴呆队列上系统评估了 GraphRAG/GraphLLM。KQC 通过删除标签级/恒定节点并引入患者特异 APOE/认知节点，显著提升 AIBL F1；门控 GraphLLM 证据头（M8）在 NACC 上带来额外 F1 增益，但在 AIBL/ADNI 上不显著；R-GCN 子图与多种路径/证据变体没有超过 KQC。最终结论是：**知识质量控制是稳定的基础，GraphLLM 是队列条件增益；不应为了“用 LLM”而牺牲知识质量。**

---

## 参考文献

[1] D. Edge et al., “From Local to Global: A Graph RAG Approach to Query-Focused Summarization,” arXiv:2404.16130, 2024. https://arxiv.org/abs/2404.16130

[2] Z. Chai et al., “GraphLLM: Boosting Graph Reasoning Ability of Large Language Model,” arXiv:2310.05845, 2023. https://arxiv.org/abs/2310.05845

[3] J. Sun et al., “Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph,” ICLR, 2024. https://arxiv.org/abs/2307.07697

[4] A. Mavromatis et al., “GNN-RAG: Graph Neural Retrieval for Efficient Large Language Model Reasoning on Knowledge Graphs,” ACL Findings, 2025. https://aclanthology.org/2025.findings-acl.856/

[5] “Graph Retrieval-Augmented Generation: A Survey,” ACM Transactions on Information Systems, 2025. https://dl.acm.org/doi/10.1145/3777378

[6] “When to use Graphs in RAG: A Comprehensive Analysis for Graph Retrieval-Augmented Generation,” ICLR, 2026. https://proceedings.iclr.cc/paper_files/paper/2026/hash/6c9e01d6cefbbf4cdd265032550e767f-Abstract-Conference.html

[7] “Graph Retrieval-Augmented Generation in Medicine: A Survey,” Information Fusion, 2026. https://www.sciencedirect.com/science/article/pii/S156625352600967X

[8] “Development and evaluation of Retrieval-Augmented Generation (RAG) and GraphRAG for guideline-based clinical decision support in chronic kidney disease,” 2025. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13735396

[9] M. Schlichtkrull et al., “Modeling Relational Data with Graph Convolutional Networks,” ESWC, 2018. https://arxiv.org/abs/1703.06103

[10] Y. Shi et al., “Masked Label Prediction: Unified Message Passing Model for Semi-Supervised Classification,” arXiv:2009.03509, 2020. https://arxiv.org/abs/2009.03509

[11] P. Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,” NeurIPS, 2020. https://arxiv.org/abs/2005.11401

[12] Z. Zitnik et al., “Building a knowledge graph to enable precision medicine,” Scientific Data, 2023. (PrimeKG)

[13] DemRKG-model repository, https://github.com/GoqiTea018/DemRKG-model

---

## 数据与代码可用性

- ADNI、AIBL、NACC 数据需通过各自官网申请，不能随代码分发；
- 代码与聚合结果：https://github.com/________/KQC-GraphRAG；
- 仓库仅包含代码、提示词、聚合统计与图，不包含受试者级原始数据、MRI、映射、路径或逐记录预测；
- 所有实验使用固定划分与 5 个 seed（11、23、37、51、67）；AIBL 另做 10-seed 稳健性。
