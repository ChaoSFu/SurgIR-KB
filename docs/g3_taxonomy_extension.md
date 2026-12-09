# G3 分类体系扩展（L1 / L2）

机器可读的定义在 `configs/kb_extension_g3/g3_type_definitions.yaml`，产品名到 G3 类型的规则在 `configs/kb_extension_g3/taxonomy_g3.yaml`。两者都只新增内容，不改动 KB v1 的 `configs/taxonomy.yaml`、benchmark 的 `bp1_taxonomy_v1` 和 HOSPI 映射 `hospi_label_mapping_v1`。

## 1. 四个层级

| 层级 | 含义 | G3 扩展的来源 |
|---|---|---|
| Benchmark L1 | 评测时的器械大类 | 沿用 HOSPI 评测器 `hospi_eval_v1` 已冻结的 L1 列表：11 个 benchmark L1 加 14 个预先声明的扩展 L1。本阶段没有新增 L1。 |
| KB internal family | 知识库内部的家族，只用于 R13 文本模板里的“from the … family”，从不当作 L1 | KB v1 分类已经给出家族的类型沿用原家族（例如 Morris → `retractors_handheld`，Depth Gauge → `orthopaedic_general`）；其余骨科类型使用 10 个新增家族（`families_g3`）。 |
| Canonical L2 type | 规范类型，检索和评测的单位 | 31 个，与冻结的 HOSPI G3 池的 L2 一一对应。ID 使用独立的 `g3:` 命名空间，不复用 KB v1 的 `type:` ID。 |
| Raw product variant | 尺寸、长度、左右、型号等 | 保存为产品级或变体级知识，不提升为类型。 |

## 2. 类型与 L1

| L1（是否新增） | 规范 L2 类型 |
|---|---|
| Clamps（benchmark） | Ball-and-Socket Towel Clamp、Littlewood Tissue Forceps、Mayo Artery Forceps、Roberts Artery Forceps |
| Retractors（benchmark） | Cobra Retractor、Morris Retractor、Ollier Rake Retractor、St Mark's Retractor |
| Depressors（benchmark） | Watson-Cheyne Probe / Dissector（冻结的 bp1 把 KB 的 probes 家族映射到 Depressors，保持不变） |
| Awls, Probes & Trocars（扩展） | Awl、Pedicle / Feeler Probe、Pick (bent-tip probe)、Trocar (orthopaedic) |
| Depth Gauges（扩展） | Depth Gauge |
| Drill Guides & Sleeves（扩展） | Drill Guide / Drill Sleeve、Pin Guide Block |
| Drilling & Tapping Instruments（扩展） | Bone Tap、Countersink、Drill Bit |
| Electrosurgical Instruments（扩展） | Electrosurgical Pencil |
| Holding & Reduction Forceps（扩展） | Plate Holding Forceps、Rod Holder |
| Impactors & Mallets（扩展） | Impactor |
| Other Orthopaedic Instruments（扩展） | Bone Graft Funnel、Laminoplasty Trial (sizer) |
| Pliers & Benders（扩展） | Plate Bending Iron |
| Screwdrivers & Drivers（扩展） | Screw Extraction Bolt、Screwdriver |
| Spreading & Tensioning Instruments（扩展） | Articulated Tension Device、Spreader Forceps |
| Wrenches & Keys（扩展） | Wrench / Spanner |

扩展 L1 在 HOSPI 阶段 0 就已声明，早于任何 HOSPI 检索结果。G3 类型全部落在这份列表内，因此 L1 的粒度没有因为知识采集而调整。

## 3. 与 KB v1 分类的关系

- KB v1 的 118 型分类中，有 7 个 G3 类型已有定义但没有检索参考图：Ollier、Morris、St Mark's、Littlewood、Watson-Cheyne、Ball-and-Socket Towel Clamp、Depth Gauge。另外，Awl 对应 KB v1 分类中只有规则的 `bone_awl`。
  - G3 扩展为它们新建 `g3:` ID，并在 `kb_v1_taxonomy_type` 字段记录与 KB v1 的对应。
  - KB v1 的分类和类型卡都不改。
- Ollier 和 St Mark's 在 KB v1 中有类型卡和名称词典条目，但没有参考图。冻结的 HOSPI 协议把它们算作 G3。新协议的规则 3 如果按字面理解，它们会被算作 G2。这一差异需要项目负责人决定（决定项 D1），扩展没有自行改动。
- 在 KB v1 分类里，`surgical_probe` 明确排除 pedicle、feeler 和 watson，`towel_clamp_general` 明确排除 ball…socket。所以这三个 G3 类型与对应的 KB v1 类型是并列关系，不是同义。

## 4. 粒度审核

冻结的 HOSPI 映射已把若干文件夹合并成一个 L2。协议要求审核这些合并，但不按名称拆分或合并。所有问题都列在 `reports/g3_kb_conflicts.csv`，每条包含竞争类型、语义关系、形态差异、功能差异、证据、建议处理和是否需要审核。

| 合并后的 L2 | 待审核问题 |
|---|---|
| Drill Guide / Drill Sleeve | Double Drill Guide 和 Double Drill Sleeve 是否同义；Drill Sleeve 和 Threaded Drill Guide 是否不同类型；Universal Drill Guide；TriMed 的 Peg / Quick / Dorsal / Volar Guide |
| Screwdriver | 与 Driver Shaft / Screwdriver Blade 是否为部件关系；TRX Gripper 是否属于本类；Torque Limiting Screwdriver |
| Wrench / Spanner | Socket Wrench 与 Cannulated Socket Wrench；USS Key；Spanner 与 Wrench |
| Impactor | Bone Graft Impactor 与通用、Hook、Volar Impactor |
| Plate Bending Iron | Plate Bender、Bending Iron、Bending Pliers（Bending Pliers 在已批准的映射中仍属 G4） |
| Pedicle / Feeler Probe | 开道用的 pedicle probe 与触探用的 feeler 是否为不同类型 |
| Depth Gauge | Depth Gauge 与 Depth Measure |
| Drill Bit | Drill Bit 与 Twist Drill；带限深的 Drill Bit 作为变体 |
| Plate Holding Forceps | G4 文件夹 Plate_Holding_Forceps_with_Swivel_Foot 是否其实属于本类型（决定项 D2） |
