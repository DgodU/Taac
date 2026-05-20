# TAAC 2026 Baseline 提分迭代路线

本文档记录当前讨论过的后续改进方向，用于后续按优先级迭代、做 ablation、记录收益。目标是在尽量保持 baseline 兼容比赛平台的前提下，提升本地与线上 ROC AUC，并控制推理时延。

## 总体原则

- **最小侵入**：优先在现有 `dataset.py`、`model.py`、`train.py`、`trainer.py` 框架内扩展，避免大规模重写。
- **先特征后模型**：优先修数据处理、tokenization、时间特征、pair 特征，再考虑复杂模型结构。
- **必须 ablation**：每个方向单独开关，记录 local valid AUC、线上 AUC、训练耗时、推理耗时。
- **防止本地虚高**：重点关注验证集切分是否和线上分布一致，避免时间泄漏或随机切分导致过拟合。
- **考虑推理时延**：比赛评价要求满足 track/round-specific inference latency，复杂 attention/Transformer/ensemble 需要谨慎。

## 数据与任务理解

数据包含约 120 个字段，主要分为：

- **ID 与标签列**：`user_id`、`item_id`、`label_type`、`label_time`、`timestamp`
- **用户离散特征**：`user_int_feats_*`，共 46 列，包含 scalar int 和 list<int64>
- **用户稠密特征**：`user_dense_feats_*`，共 10 列，包含用户 embedding 或与部分 int list 对齐的连续值
- **物品离散特征**：`item_int_feats_*`，共 14 列，包含 scalar int 和 list<int64>
- **行为序列特征**：`domain_a_seq_*`、`domain_b_seq_*`、`domain_c_seq_*`、`domain_d_seq_*`，共 45 列，均为 list<int64>

重点结构：

- `user_dense_feats_{62-66, 89-91}` 与 `user_int_feats_{62-66, 89-91}` 长度对齐。
- `62-66` 被其他参赛者多次提到有效，优先级高于 `89-91`。
- 多个参赛者反馈时间特征、user pair、tokenization、序列长度/top-k、训练稳定性是有效方向。

## P0：验证集与 baseline 可靠性

目标：确保本地分数可用于指导线上提交。

### 检查项

- 当前 baseline 的 local valid AUC。
- 当前线上 AUC 或提交结果。
- 当前 split 方式：random split 还是 time-based split。
- `timestamp` / `label_time` 是否可能造成泄漏。
- train/valid/test 在时间、user、item、label_type 上的分布是否一致。
- 是否存在 `user_id` 在训练集中仅一条记录的样本，是否需要筛选或特殊处理。
- 同一配置多 seed 训练是否稳定。

### 建议动作

- 增加实验日志记录：配置、seed、AUC、loss、训练时间、推理时间。
- 优先尝试 time-based validation，和线上未来预测更接近。
- 如果本地和线上差距很大，先修验证集，不急着堆模型。

## P1：时间特征

时间特征是截图中高频提到的有效方向，但要防止维度过高、本地过拟合。

### 基础时间特征

- `timestamp_hour`
- `timestamp_weekday`
- `is_weekend`
- `timestamp_day_bucket`
- `label_time_hour`
- `label_time_weekday`
- `label_time - timestamp` 的差值或 bucket

### 推荐编码方式

- 小基数字段使用 embedding。
- 时间差使用 `log1p` 后分桶。
- 不建议直接喂入过多高维 one-hot。
- 对周期特征可尝试 sin/cos，但需要 ablation。

### 用户侧曝光时间特征

其他参赛者提到“user 侧曝光时间特征”有效，优先考虑：

- 用户历史曝光次数。
- 用户最近一次曝光时间间隔。
- 用户曝光时间均值/方差。
- 用户在不同 hour/weekday 的偏好统计。
- 用户相对于当前样本的历史时间差特征。

### 风险

- 时间特征容易本地涨、线上掉。
- 时间维度过多可能过拟合。
- 有参赛者反馈 12 维时间特征降到 6 维后，本地下降但线上更稳。

## P2：`62-66` User Pair / Int-Dense 对齐特征

这是当前最值得优先实现的结构化特征方向。

### 背景

官方 schema 表示：

- `user_int_feats_62` 与 `user_dense_feats_62` 长度相同。
- `user_int_feats_63` 与 `user_dense_feats_63` 长度相同。
- 以此类推，`62-66`、`89-91` 都存在 int list 和 dense list 对齐关系。

这类特征不应被简单平均为普通 dense，而应作为 `(id, value)` pair 建模。

### 第一版实现建议

对每个 pair field：

```text
ids = user_int_feats_i
vals = user_dense_feats_i
emb = Embedding_i(ids)
w = normalize_or_transform(vals)
repr_i = weighted_pooling(emb, w, mask)
```

然后：

```text
user_pair_repr = concat(repr_62, repr_63, repr_64, repr_65, repr_66)
```

接入原模型 MLP。

### 权重处理候选

- `clip(vals)`
- `log1p(vals)`
- min-max normalize
- z-score normalize
- `sigmoid(linear(vals))`
- `softplus(linear(vals))`
- masked weighted mean

### 实验顺序

1. 只加 `62-66` weighted pooling。
2. 对比 mean pooling vs weighted pooling。
3. 对比 `log1p` / clipping / sigmoid weight。
4. 再加 `89-91`，单独 ablation。
5. 再尝试 gate 或小 MLP 融合。

### 风险

- 有参赛者反馈门控或复杂加权不一定有效。
- 需要严格处理 mask，避免 padding 参与权重。
- dense 值尺度可能不稳定，必须做 normalization / clipping。

## P3：Tokenization / Field-aware 编码修正

多个参赛者提到 tokenization 设计很关键，baseline 可能存在可修复问题。

### 检查项

- 不同 sparse field 是否共享 ID 空间导致冲突。
- 是否每个 field 使用独立 embedding table 或 field offset。
- `0` 是否只作为 padding。
- unknown/missing 是否和真实 ID 冲突。
- scalar int 和 list<int64> 是否混在同一 ID 空间。
- domain sequence 的不同 domain/field 是否区分。
- item/user/domain 特征是否发生语义混淆。

### 推荐方向

- 为每个 sparse field 建立独立 vocab 或独立 offset。
- 对序列特征加入 domain/field 信息。
- 对 list 特征保留 mask。
- 对 padding index 固定为 0，并设置 `padding_idx=0`。
- 区分 unknown token 和 padding token。
- 尽量保证本地和比赛平台 tokenization 一致。

### 可能收益

- 修复 ID 冲突后可能带来明显提升。
- 改善 list/seq 特征表达。
- 降低模型学习错误交互的难度。

## P4：序列特征增强

行为序列来自 4 个 domain，不能简单全部混在一起。优先做轻量增强，再考虑 DIN/attention。

### 轻量序列特征

- 4 个 domain 的序列长度：
  - `len(domain_a_seq_*)`
  - `len(domain_b_seq_*)`
  - `len(domain_c_seq_*)`
  - `len(domain_d_seq_*)`
- 每个 domain 的总行为数。
- 每个 domain 的非空字段数。
- 最近 K 个 token pooling。
- top-K 高频 token pooling。
- mean pooling + max pooling concat。

### Domain-specific 编码

建议每个 domain 单独 encoder：

```text
domain_a_repr = SeqEncoder(domain_a_seq_*)
domain_b_repr = SeqEncoder(domain_b_seq_*)
domain_c_repr = SeqEncoder(domain_c_seq_*)
domain_d_repr = SeqEncoder(domain_d_seq_*)
seq_repr = concat(domain_a_repr, domain_b_repr, domain_c_repr, domain_d_repr)
```

### Target-aware Attention / DIN

后续可尝试：

```text
query = current_item_repr
key/value = user_history_seq_repr
interest = target_aware_attention(query, key, value, mask)
```

优先用于与当前 item 相关的 domain 序列。

### 风险

- Transformer 类结构可能训练慢、推理慢。
- 序列长度/top-k 的选择需要 ablation。
- 有参赛者反馈 domain 长度/top-k 能涨一点，但不是根治方案。

## P5：稀疏特征交互与模型结构

在基础特征处理正确后，再升级模型结构。

### 候选结构

- DeepMLP baseline 增强。
- Wide & Deep。
- DeepFM / FM 二阶交互。
- DCNv2 / CrossNet。
- DIN + MLP。
- Semantic group embedding。
- 轻量 gated fusion。

### 推荐顺序

1. 保持原 MLP，只接入新特征。
2. 加 FM 二阶项。
3. 加 DCNv2/CrossNet。
4. 加 DIN target-aware attention。
5. 最后再考虑更复杂序列模型或 ensemble。

### 注意事项

- 复杂融合要做单点 ablation。
- 有参赛者反馈“乱七八糟融合拿不到收益”。
- 不要同时加多个大改动，否则无法定位收益来源。

## P6：训练策略与超参

训练策略能带来稳定收益，但优先级低于特征修正。

### 推荐尝试

- AMP 混合精度。
- `torch.compile`。
- warmup + cosine decay。
- AdamW。
- embedding/sparse 参数使用独立学习率。
- dropout 搜索。
- weight decay 搜索。
- 多 seed 对比。
- early stopping based on valid AUC。
- 续训 / fine-tune。

### 截图反馈

- warmup 有人说 baseline 没加，值得试。
- focal loss 的 alpha 0.25、0.5 有人反馈掉分，谨慎尝试。
- 找好 seed 可能涨分，但不能依赖 seed。
- 训练稳定性很重要。

### 建议搜索范围

- learning rate：`1e-3`、`5e-4`、`3e-4`
- weight decay：`1e-5`、`3e-5`、`1e-4`
- dropout：`0.0`、`0.05`、`0.1`、`0.2`
- warmup ratio：`0.03`、`0.05`、`0.1`
- embedding dim：`16`、`32`、`64`

## P7：样本筛选与数据统计特征

截图中有人提到 `Uid` 训练集中仅一条记录存在样本筛选。

### 可检查方向

- 训练集中只有一次出现的 `user_id`。
- 训练集中只有一次出现的 `item_id`。
- 高频 user/item 是否主导训练。
- valid/test 中 cold user/item 比例。
- label_type 分布是否不同。

### 可能策略

- 单独标记 singleton user/item。
- 对 singleton 样本降权或特殊 embedding。
- 增加 user/item 频次 bucket 特征。
- 增加 field 非空数量特征。
- 增加 domain 序列长度 bucket。

### 风险

- 直接删除样本可能破坏线上分布。
- 样本筛选必须和 valid/test 分布一起分析。

## P8：Dense 用户特征 / UE

其他参赛者提到 UE 可能有收益。

### 方向

- 检查 baseline 是否使用所有 `user_dense_feats_*`。
- 对固定长度 dense vector 做 LayerNorm。
- 对 dense list 做 pooling 或 pair modeling。
- 对 dense 特征单独过 MLP，再与 sparse/seq 融合。

### 推荐方式

```text
user_dense_repr = MLP(LayerNorm(user_dense_features))
final_repr = concat(sparse_repr, pair_repr, seq_repr, user_dense_repr)
```

### 风险

- dense 值尺度可能不一致。
- 直接 concat 原始 dense 可能训练不稳定。

## P9：本地实验记录模板

每次实验记录以下内容：

```text
Experiment ID:
Date:
Code version / git diff:
Seed:
Data split:
Feature changes:
Model changes:
Training changes:
Valid AUC:
Online AUC:
Train time:
Infer time:
GPU memory:
Conclusion:
Next action:
```

## 推荐迭代顺序

### Stage 1：摸清 baseline

1. 跑通原始 baseline。
2. 记录 local valid AUC 和训练日志。
3. 检查当前实际使用了哪些列。
4. 检查 split 与线上一致性。
5. 检查 tokenization 是否有明显问题。

### Stage 2：高性价比特征

1. 加基础时间特征。
2. 加 user 侧曝光时间统计。
3. 加 `62-66` user pair weighted pooling。
4. 单独试 `89-91` pair。
5. 加 user/item 频次 bucket 和 singleton 标记。

### Stage 3：序列增强

1. 加 4 个 domain 的长度特征。
2. 加 last-K pooling。
3. 加 top-K pooling。
4. 分 domain encoder。
5. 尝试 target-aware attention / DIN。

### Stage 4：模型增强

1. 加 FM 二阶交互。
2. 加 DCNv2/CrossNet。
3. 加 gated fusion。
4. 做 semantic group embedding。

### Stage 5：训练优化

1. AMP。
2. warmup + cosine。
3. sparse/dense 参数组学习率。
4. dropout/weight decay 搜索。
5. 多 seed。
6. 续训。

## 当前最高优先级 TODO

- [x] 确认当前 baseline 使用了哪些字段。
- [ ] 确认当前验证集切分方式。
- [x] 实现基础时间特征：hour、weekday、time-diff bucket。
- [x] 实现 `62-66` int-dense pair weighted pooling。
- [ ] 检查并修复 tokenization 中的 field 冲突、padding、unknown。
- [ ] 记录每个实验的 local/online AUC 与推理时间。

## 已实施改造记录

### 2026-05-19：首批低风险提分改造

本次改造目标是优先实现社区经验中高频有效、且训练/推理一致性风险较低的两个方向。

- **上下文时间特征**
  - `dataset.py` 从 `timestamp` 生成 `context_time_feats`。
  - 当前包含 `hour` 和 `weekday` 两个低基数字段。
  - `model.py` 中通过可选开关 `use_context_time` 启用 embedding + projection。

- **`62-66` int-dense user pair**
  - `train.py` 根据 schema 自动构建 `user_pair_feature_specs`。
  - `model.py` 对 `user_int_feats_62-66` 与 `user_dense_feats_62-66` 做对齐 weighted pooling。
  - 权重当前使用 `log1p(clamp(dense)) + 1`，并使用 int id mask 排除 padding。
  - 该表征融合进已有 user dense token，不额外增加 NS token 数，避免破坏 `rank_mixer_mode=full` 的 `d_model % T` 约束。

- **训练/推理同步**
  - `trainer.py` 和 `infer.py` 均同步传入 `context_time_feats`。
  - `infer.py` 增加新模型配置 fallback，并能根据 checkpoint/schema 重建 pair specs。
  - `train.py` 会把实际 `user_pair_feature_specs` 写入 `train_config.json`。

- **默认训练配置**
  - `run.sh` 默认启用：
    - `--use_context_time`
    - `--use_user_pair_62_66`

- **本地检查结果**
  - `python -m py_compile dataset.py model.py train.py trainer.py infer.py` 通过。
  - demo 数据小批次模型前向通过。
  - 默认 RankMixer 配置等价前向通过：`num_ns=8`，`T=16`，logits finite。

### 2026-05-19：训练 NaN 修复与推理闭环

首轮 smoke train 发现 `Average Loss: nan`，验证阶段全部预测为 NaN。进一步排查确认这不是新增时间/pair 特征独有问题，旧 smoke 配置也存在相同现象。

- **根因**
  - 初始前向 logits/loss 均为 finite。
  - backward 后大量梯度为 NaN。
  - 问题来自 attention 中某些样本的某条序列全 padding，`scaled_dot_product_attention` 接收到全 mask 行后反向梯度污染。

- **修复**
  - 在 `RoPEMultiheadAttention` 中检测 `key_padding_mask.all(dim=1)`。
  - 对全 padding 样本临时放开第一个 key，避免 SDPA 全 mask。
  - SDPA 输出后再将这些全 padding 样本的 attention 输出置零。

- **推理兼容性修复**
  - `infer.py` 仅在 `num_workers > 0` 时传入 `prefetch_factor`。
  - 修复本地 smoke 配置 `num_workers=0` 下 DataLoader 报错。

- **闭环结果**
  - 梯度检查通过：`bad_grads=0`，optimizer step 后 logits 仍 finite。
  - smoke train 通过：`Average Loss: 0.4203658`，`Valid AUC: 0.5721143`，`LogLoss: 0.3749349`。
  - `infer.py` 严格加载 checkpoint 成功。
  - 本地生成 `predictions.json` 成功，共 1000 条预测，全部 finite，分数范围约 `[0.1193, 0.1577]`。

### 2026-05-19：本地四组短训消融

为节省平台训练机会，创建本地脚本 `run_ablation_smoke.sh`，在 `taac_demo_data` 上跑四组短训 proxy，并对每组执行训练 + `infer.py` 闭环。

消融结果保存在：

```text
/root/autodl-tmp/taac_ablation_smoke/summary.csv
```

结果如下：

| Experiment | Avg Loss | Valid AUC | LogLoss | Infer OK | Prediction Range |
|---|---:|---:|---:|---|---|
| `baseline_fixed_nan` | 0.3976416 | 0.7126857 | 0.3739259 | True | 0.1005 - 0.1391 |
| `time_only` | 0.3975239 | 0.7202286 | 0.3756449 | True | 0.1021 - 0.1303 |
| `pair_only` | 0.3978457 | 0.6505143 | 0.3743768 | True | 0.1292 - 0.1584 |
| `time_pair` | 0.4203658 | 0.5721143 | 0.3749349 | True | 0.1193 - 0.1577 |

当前结论：

- `time_only` 在小 demo proxy 上略优于修复后的 baseline。
- `pair_only` 和 `time_pair` 在该 proxy 上下降明显，暂不适合作为默认平台配置。
- `62-66` pair 代码保留，但默认关闭，后续需要在更可靠数据切分上重新验证权重方式。
- `run.sh` 默认策略调整为只启用 `--use_context_time`。

### 2026-05-19：默认平台入口 smoke 验证

为避免平台入口脚本问题，使用当前默认 `run.sh` 策略进行本地小训练与推理闭环验证。

- **默认策略**
  - `run.sh` 默认启用 `--use_context_time`。
  - `run.sh` 默认关闭 `--use_user_pair_62_66`。
  - `run.sh` 增加 `PYTHON_BIN="${PYTHON_BIN:-python3}"`，平台默认仍用 `python3`，本地可指定 conda 环境解释器。

- **入口训练结果**
  - 使用 `bash run.sh` 入口执行成功。
  - 小配置 smoke：`seq_a/b/c/d=8`，`num_hyformer_blocks=1`，`emb_dim=16`。
  - `Average Loss: 0.3953381`
  - `Valid AUC: 0.6409143`
  - `LogLoss: 0.3744030`
  - checkpoint 正常保存到：

```text
/root/autodl-tmp/taac_ckpt_runsh_time_smoke/global_step16.layer=1.head=4.hidden=64.best_model
```

- **入口推理结果**
  - `infer.py` 严格加载该 checkpoint 成功。
  - 生成 1000 条 finite predictions。
  - 预测范围约 `[0.1029, 0.1435]`。

当前建议：若平台训练机会非常少，下一次平台提交优先使用当前默认 `run.sh` 策略，即 **NaN 修复 + context time**，暂不默认启用 pair。

### 2026-05-20：外部经验截图整合

本次从其他参赛者公开经验中提炼出以下可执行信号。整体结论是：多数高分方案并不是靠盲目堆复杂结构，而是先把 baseline、数据、验证集、时间特征、用户特征、训练策略逐项吃透；复杂融合、pair、DIN、时间序列都有人尝试失败，必须单点 ablation。

#### 高频共识

- **用户侧特征加权**
  - 有人明确建议“给 user 的特征做加权”、“把 int 和 dense 重复/对齐的特征看看怎么加权”。
  - 这与当前 `62-66` int-dense pair 方向一致，但当前 demo proxy 中 `pair_only/time_pair` 下降，说明权重函数和融合方式需要继续拆开验证，不能直接默认启用。

- **时间特征有效，但用户侧时间更关键**
  - 多人反馈“单论时间特征有涨点”，也有人提到“只有用户时间涨了不少”。
  - 也有反馈“有序列时间吗？只有用户时间”、“用户侧时间提升后，序列时间/均值类时间失败告终”。
  - 当前 `context_time` 和 `context_time_v2` 属于低风险入口；后续更值得做的是 user-level 时间统计，而不是盲目加序列时间维度。

- **验证集切分是核心风险**
  - 有经验指出 valid 似乎按 `user_id` 切，但 test 更像训练后的未来时间段，因此 time-based valid 会更贴近 test，但本地 valid AUC 可能下降。
  - 另一条经验明确说“本地验证和线上 gap 比想象大，valid 涨不代表 test 涨”。
  - 后续实验必须同时记录 baseline split 和 time split，不能只看单一 demo/local AUC。

- **基础训练策略有收益**
  - 有人反馈 baseline 约 `0.8092`，加 `scale + LR warmup` 到约 `0.812`，改一点特征到 `0.81319`，加时间到 `0.824`。
  - `bf16/amp`、数据读取提速、全量训练、warmup、cosine/调度、scale 都属于低风险工程优化。

- **调参和 epoch/seed 可能影响较大**
  - 有人提到第 4 个 epoch、单论时间特征千分级涨点，以及提交 checkpoint 不一定完全等于 local best AUC。
  - 这提示需要记录每个 epoch 的线上/本地关系，平台提交时可比较 best checkpoint 与最后/指定 epoch checkpoint。

#### 争议或负面信号

- **Focal loss**
  - 外部有人反馈 focal 到 `0.8135` 可能只是随机波动。
  - 我们的平台结果 `0.783613` 已经确认当前 focal 配置强负收益，主线放弃。

- **Pair 特征**
  - 有人最终做出 pair，也有人反馈融合不好做。
  - 当前项目保留 `--use_user_pair_62_66`，但默认关闭。后续优先做 pair 权重/融合 ablation，而不是和 time、DIN 一起提交。

- **复杂融合**
  - 多人反馈“两个上分模块融合容易引入冗余特征”、“乱七八糟融合拿不到收益”、“一个机制隐式覆盖后再显式加一遍只会冗余”。
  - 因此后续新模块必须保持单变量实验，并尽量做可解释、可关闭的显式开关。

- **时间序列/序列时间**
  - 有人反馈用户侧时间有效，但序列时间相关尝试失败。
  - 序列增强仍可做，但优先级低于 user 时间统计、验证集一致性、训练策略。

#### 映射到当前项目的执行优先级

1. **P0 验证集重做**
   - 增加 time-based split 或离线脚本，记录 baseline split vs time split。
   - 对每个候选至少记录 demo split、time split、平台线上三类结果。

2. **P1 用户时间统计**
   - 在 `context_time` 基础上新增 user-level 统计候选：
     - user 历史曝光次数 bucket。
     - user 最近曝光时间差 bucket。
     - user 历史 timestamp 均值/方差或活跃 hour/weekday bucket。
   - 需要避免使用当前样本之后的信息，优先按 timestamp 排序后只用历史。

3. **P2 训练策略**
   - 增加 warmup + cosine。
   - 验证 AMP/bf16 是否兼容平台。
   - 对 sparse reinit 做开关实验：当前外部有人提到“关闭 reinit sparse”值得尝试。

4. **P3 Pair 权重拆解**
   - 不直接提交复杂 pair。
   - 逐个验证：
     - mean pooling。
     - `log1p` weighted pooling。
     - normalized dense weight。
     - pair token 加到 user dense vs concat 后 MLP。

5. **P4 序列/模型结构**
   - 先跑 `seq_encoder_type=swiglu/longer`、domain length、last-K/top-K。
   - DIN/HyFormer mix、交叉层、DCNv2 作为后续，不作为下一轮主线。

#### 当前主线约束

- `run.sh` 默认保持：BCE + `--use_context_time`。
- 不默认启用：`focal`、`rope`、`pair`、`context_time_v2`。
- `context_time_v2` 已作为候选 behind-flag 存在，只有显式 `--use_context_time_v2` 才启用。
- 下一次平台提交是否启用 `time_v2`，必须等待 `nanfix_time_v1` 线上分数后决定。

## 重点结论

目前最值得优先投入的方向是：

1. **验证集一致性**：防止本地虚高。
2. **用户侧时间特征**：多名参赛者验证有效，但要控制维度并避免未来信息泄漏。
3. **训练策略**：warmup/cosine、AMP/bf16、sparse reinit 开关、checkpoint epoch 选择。
4. **`62-66` user pair**：int-dense 对齐信息可能是强特征，但当前必须拆解权重和融合方式。
5. **tokenization 修正**：field-aware 编码可能带来显著收益。
6. **轻量序列增强**：domain length、last-K、top-K 先于复杂 attention。
7. **复杂融合谨慎**：DIN/HyFormer mix、CrossNet、gated fusion 必须单点验证，防止冗余负收益。
