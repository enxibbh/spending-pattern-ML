# PROJECT_STATE (enxi)

新会话先读本文件，不要重新扫描整个项目。

## 项目目标（来自 proposal，可按数据情况调整）
- 任务：在一个 4 位 NAICS 大类内，用 POI 级月度消费行为特征预测 6 位 NAICS 子类（多分类）。
- 当前数据大类：7225 Restaurants and Other Eating Places。可能的子类：722511 / 722513 / 722514 / 722515（以数据中实际出现的为准）。
- 不使用品牌名、店名等身份信息作为特征；交叉购物特征中去掉本品牌。
- 划分：按 brand 分组划分 train/test，调参 CV 也按 brand 分组；同一门店只能出现在同一个子集。
- 模型：Dummy（多数类）、多项 Logistic 回归、Random Forest、XGBoost。
- 特征集（嵌套）：A 门店自身消费模式；B = A + 服务使用占比；C = B + 交叉购物特征。
- 指标：主指标 Macro F1；辅以 per-class precision/recall、混淆矩阵、特征重要性。
- 我的分工（Enxi）：XGBoost、特征集对比、错误分析。组员：Qingyuan 负责数据准备/特征/分组划分，Leyi 负责 baseline/LR/RF/共享评估。

## 目录约定
- 我的代码：`group7/enxi/`
- 原始数据（只读）：`group7/dewey-downloads/7225-2025-full-year/`，12 个月度 parquet（2025-01 至 2025-12），共 4.4 GB
- 清洗后数据：`group7/cleaned-data/`
- GitHub：只上传 `enxi/` 中的代码和文档，`enxi/` 作为仓库根目录；`.gitignore` 屏蔽数据、日志、audit 输出、模型文件和密钥。git 尚未初始化。
- 组员文件（不修改）：`2025-10/`、`2025-11/`、`outputs/brand_splits.parquet`、`si670_october_fold1.sh`、`SI670_Spend_Patterns_Starter.ipynb`、`requirements.txt`（均为 Leyi 的）

## 环境
- Python：`/home/enxi/mamba_envs/si670-dewey/bin/python`（3.13）
- 2026-12-06 经同意安装了 group7/requirements.txt 和 polars：pandas 3.0.6、polars 2.2.0、scikit-learn 1.9.1、xgboost 3.4.1、pyarrow 26.0.0。
- 重计算任务用 Slurm 提交，不在 login node 上跑。

## 已完成
- 2026-12-06：阅读 proposal；创建 `enxi/` 文件夹；确认原始数据位置和文件结构。
- 2026-12-06：安装依赖；读取 parquet 元数据（未读取数据行）。
- 2026-12-06：数据审计 `01_audit.py`（Slurm job 405329，29 秒，1.7 GB 内存）。结果在 `audit/`：`audit_405329.out`、`missing_rates.csv`、`naics_summary.csv`。

- 2026-12-06：写好 `02_build_poi_table.py` 和 `02_build_poi_table.sh`，小样本测试通过（每月 3000 行）。全量运行为 Slurm job 407275（1.5 分钟，11 GB 内存），日志在 `logs/`。输出：`cleaned-data/poi_features_AB.parquet`，内容为 ID 列（PLACEKEY、naics、brand_id、brand_name、has_brand、group_id、n_months）+ `a_*` 特征 110 列（其中支付中介占比 76 列）+ `b_*` 特征 41 列，共 490,117 个 POI。

- 2026-12-06：`03_split.py` 完成（加了每个品牌最多 200 个 POI 的上限），在 login node 上运行，约 1.5 分钟。
- 2026-12-06：`04_features.py` 完成，Slurm job 408643（5 分钟，9 GB 内存）。输出 `cleaned-data/model_table.parquet`：309,265 个 POI；ID 列（PLACEKEY、group_id、naics、split、cv_fold、has_brand、brand_name、n_months）+ A 组 44 列 + B 组 41 列 + C 组 120 列。
- 2026-12-06：创建 `enxi/.gitignore`。
- 2026-12-06：写好 `05_xgboost.py`（XGBoost + Dummy），小样本测试中发现 samecat 泄漏（见下）；去掉 samecat 后重新生成特征表（job 409293），全量运行完成（job 409294），结果见实验 1。
- 2026-12-06：在 `enxi/` 初始化 git 仓库，remote 为 github.com/enxibbh/spending-pattern-ML，首次提交 02635d2 已由 Enxi push。

## 重要发现 / 技术决策
- 数据规模：12 个月共 4,049,398 行（每月 30 万到 35 万行），47 列，各月 schema 完全一致。一行 = 一个 POI 一个月。
- 字段分类（初步，以 schema 为准，含义待审计确认）：
  - 标签：NAICS_CODE（decimal，取 6 位）；TOP_CATEGORY / SUB_CATEGORY 是标签的文字版，**不能当特征**。
  - 身份 / 分组：PLACEKEY、PARENT_PLACEKEY、BRANDS、LOCATION_NAME、STREET_ADDRESS、POSTAL_CODE、CITY、REGION、LATITUDE、LONGITUDE、ISO_COUNTRY_CODE。不作为特征（地理信息是否使用待定）。
  - 特征集 A（门店自身消费）：RAW_TOTAL_SPEND、RAW_NUM_TRANSACTIONS、RAW_NUM_CUSTOMERS、MEDIAN_SPEND_PER_*、ONLINE_SPEND、ONLINE_TRANSACTIONS、SPEND_BY_DAY_OF_WEEK、SPEND_BY_DAY、SPEND_PER_TRANSACTION_*、BUCKETED_CUSTOMER_FREQUENCY/INCOMES、MEAN_SPEND_PER_CUSTOMER_BY_*、SPEND_BY_TRANSACTION_INTERMEDIARY、TRANSACTION_INTERMEDIARY、SPEND_PCT_CHANGE_*、CUSTOMER_HOME_CITY。
  - 特征集 B 增量（服务使用占比）：RELATED_*_SERVICE_PCT、RELATED_PAYMENT_PLATFORM_PCT、RELATED_STREAMING_CABLE_PCT、RELATED_WIRELESS_CARRIER_PCT。
  - 特征集 C 增量（交叉购物）：RELATED_CROSS_SHOPPING_*_PCT（需去掉本品牌）。
  - 很多字段是 JSON 字符串，需要解析。
- 划分：Leyi 的 `outputs/brand_splits.parquet` 只基于 10 月数据，不能直接用于全年数据。我们需要重新做一份按 brand 分组的划分，并和组员共用同一份（为了结果可比，不只是为了防泄漏）。

### 审计发现（2026-12-06，全年数据）
- 共 4,049,398 行 / 约 51.4 万个 POI；每个 POI 每月最多一行；NAICS 全部是 6 位；TOP_CATEGORY 只有一个值。
- 子类分布（POI 数 / 品牌数 / 无品牌 POI 占比）：
  - 722511 Full-Service：220,923 / 1,041 / 79.7%
  - 722513 Limited-Service：192,832 / 626 / 18.8%
  - 722515 Snack & Beverage Bars：100,504 / 250 / 50.6%
  - 722514 Cafeterias & Buffets：78 / 5 / 2.6%，太少，无法按品牌分组划分
- BRANDS 是 JSON 列表，无品牌为 `"[]"`（39% 的行）；每个 POI 最多一个品牌。**是否有品牌与子类强相关**。
- 品牌极度集中：1,916 个品牌，中位数每品牌 11 个 POI，最大的品牌 18,589 个 POI，前 3 大品牌各超过 1.3 万个 POI。按品牌划分时，单个大品牌落在哪一侧会明显影响结果。
- 只有 6 个品牌跨多个 NAICS。12,023 个 POI（2.3%）的 NAICS 在不同月份变化；798 个 POI 的品牌在不同月份变化。
- 每个 POI 的月数：12 个月的有 19.5 万个；1 到 2 个月的约 9.9 万个。
- 缺失：B 组字段缺失较多（STREAMING_CABLE 41%、PAYMENT_PLATFORM 23%、BNPL 18%、RIDESHARE 17%、DELIVERY 14%）；C 组字段缺失 0 到 5%；SPEND_PCT_CHANGE_VS_PREV_YEAR 18%。缺失的含义（没有数据，还是低于阈值）**未知，不要自行假设**。
- 数值字段严重右偏，有极端值（例如 MEDIAN_SPEND_PER_CUSTOMER 最大 75,012）；RAW_NUM_CUSTOMERS 最小为 2。
- DAY_COUNTS 是当月每个星期几出现的天数（日历），不是交易数；SPEND_BY_DAY_OF_WEEK 和 SPEND_BY_DAY 的总和都等于 RAW_TOTAL_SPEND。
- TRANSACTION_INTERMEDIARY 的取值是支付中介或 POS 系统，共约 19 种（No intermediary、Visa、Square、Toast、PayPal、Apple Pay、DoorDash、Olo、Grubhub 等）。B 组：外卖服务 8 种（Uber Eats、Dashpass、Instacart、DoorDash、Grubhub、HelloFresh、Go Puff、Shipt），支付平台 6 种。
- 交叉购物字段只保留前 20 个品牌，格式为 `{"key_value":[{"key": 品牌名, "value": 百分比}]}`；包含其他餐饮品牌。

### POI 表结果（2026-12-06）
- 502,144 个 POI → 去掉 722514（78 个）和 NAICS 变化过的（12,023 个）→ 剩 490,117 个。
- 722511：210,968 个 POI，有品牌的占 20.8%，1,040 个品牌；722513：182,633 个，84.9%，619 个品牌；722515：96,516 个，51.5%，250 个品牌。
- 每个 POI 的月数：中位数 10，25% 分位数 3。
- 支付中介 76 个 key 里，有 66 个出现在不到 0.5% 的 POI 中；常见的有 No intermediary（92%）、Visa（55%）、Square（10%）、Toast（8%）、Apple Pay（8%）、PayPal（5%）、Olo、DoorDash、Venmo、Google Pay。
- B 组：streaming 字段只有 Paramount 和 Philo 两个 key；Postmates、Cash App、Zip 几乎全是 0。

### 划分第一版的问题（2026-12-06，`03_split.py`，seed 42，日志 `logs/03_split.out`）
- 分组正确：没有品牌同时出现在训练集和测试集；train、test 和 5 个 CV 折的类别比例都一致（0.43 / 0.373 / 0.197）。
- **问题**：Starbucks（17,012 个 POI）整个落进了测试集，占测试集 722515 的 88%。StratifiedGroupKFold 按 POI 数做分层，一个超大品牌就填满了这一类在测试集里的名额，测试集的 722515 几乎只剩 Starbucks 加约 2,300 个其他门店，无品牌门店很少。这样 722515 的测试结果基本只反映"能不能认出 Starbucks"。测试集 722513 中前 5 大品牌占 63%。
- 已解决：见下方"最终划分"。

### 最终划分（2026-12-06，Enxi 同意；已覆盖第一版 `splits.parquet`）
- 每个品牌最多随机保留 200 个 POI（seed 42），无品牌 POI 不受影响：490,117 → 309,265 个 POI。超出上限的 POI 不参与建模。
- 然后用 StratifiedGroupKFold 按 group_id 分组：取 1 折作为测试集（20%），训练集内再分 5 折 CV，seed 都是 42。
- 训练集 247,412 个 POI / 194,670 组；测试集 61,853 个 POI / 48,668 组；没有组同时出现在两侧。
- 类别比例（train、test 和每个 CV 折都一样）：722511 63.1%、722513 18.1%、722515 18.8%。
- 有品牌门店的占比在 train 和 test 一致：722511 14.5%、722513 50.7%、722515 19.3%。
- 测试集里最大的单个品牌占比：每类都不超过 1.8%；前 5 大品牌不超过 8.9%。
- 文件：`cleaned-data/splits.parquet`，列为 PLACEKEY、group_id、naics、split、cv_fold（测试集为 null）。组员用 PLACEKEY 关联即可。

### 特征表结果（2026-12-06，`04_features.py`）
- C 组：4 个交叉购物字段（physical、samecat、local、online），每个字段取训练集中出现次数最多的 30 个品牌，共 120 列；有 10,600 个本品牌的值被设为 NaN；C 组缺失率在 0.03% 到 8%，中位数 4.9%；大部分值是 0（稀疏）。
- samecat 的品牌表以全服务连锁（Olive Garden、Texas Roadhouse、Chili's、IHOP 等）和快餐（McDonald's、Chick-fil-A 等）为主，可能对区分 722511 和 722513 有帮助。
- 支付中介保留 9 种（apple_pay、google_pay、no_intermediary、olo、paypal、shopify、square、toast、visa），其余 67 种合并为 `a_inter_other`。DoorDash 和 Venmo 在加了品牌上限之后的训练集中不到 0.5%，所以也被合并了。

### 数据泄漏：SAME_CATEGORY_BRANDS（2026-12-06 发现）
- `05_xgboost.py` 小样本测试（2 万个 POI，30 棵树）：A 0.58，AB 0.59，**ABC 0.96**。提升不合理，于是停下来排查。
- 只用 C 组时 Macro F1 为 0.96；按字段分开：samecat **0.96**，physical 0.33，local 0.28，online 0.31（stratified dummy 约 0.34）。AB + 去掉 samecat 的 C：0.572（AB 为 0.579）。
- 原因：数据字典说 RELATED_CROSS_SHOPPING_SAME_CATEGORY_BRANDS_PCT 是"同一 **4 位** NAICS 下的品牌"，但实际数据表现为只列出**同一 6 位子类**的品牌。例如 722513 的 POI 中 95% 列出了 McDonald's，而 722511 和 722515 都只有 0.2%；Starbucks 只出现在 722515（90%），Raising Cane's 只出现在 722511（48%）。字段里"列出了哪些品牌"本身就暴露了标签。
- 处理（Enxi 同意）：从 `04_features.py` 中去掉 samecat，重新生成并覆盖 `model_table.parquet`（Slurm job 409293）。C 组变为 physical、local、online 三个字段，共 90 列。

## 实验结果

### 实验 1：XGBoost × A/AB/ABC + Dummy（2026-12-06，Slurm job 409294，26 分钟）
- 目的：比较三个嵌套特征集；检查是否明显优于 baseline。
- 设置：见下一步第 2 条（不含 samecat；C 组 90 列）。文件：`results/xgb_cv_results.csv`、`results/xgb_test_metrics.json`、`results/xgb_test_predictions.parquet`、`models/xgb_*.ubj`。
- 三个特征集的最优参数都是 max_depth=8、min_child_weight=1（在网格边界上，但从 4 到 8 只提升约 0.003）；树的数量：A 89，AB 118，ABC 136。

| 模型 | CV Macro F1 | Test Macro F1 | Test Acc | F1 722511 / 722513 / 722515 | 有品牌 / 无品牌 Macro F1 |
|---|---|---|---|---|---|
| Dummy most_frequent | – | 0.258 | 0.631 | 0.774 / 0 / 0 | 0.196 / 0.273 |
| Dummy stratified | – | 0.333 | – | 0.631 / 0.178 / 0.190 | 0.309 / 0.330 |
| XGB A (44) | 0.605 ± 0.011 | 0.598 | 0.678 | 0.792 / 0.401 / 0.601 | 0.599 / 0.543 |
| XGB AB (85) | 0.610 ± 0.009 | 0.603 | 0.683 | 0.797 / 0.405 / 0.606 | 0.597 / 0.549 |
| XGB ABC (175) | 0.620 ± 0.009 | 0.614 | 0.692 | 0.801 / 0.418 / 0.625 | 0.608 / 0.560 |

- 发现：
  - XGBoost 比 Dummy 高很多（Macro F1 0.60 对 0.26 和 0.33）。
  - B、C 组各带来小幅提升（+0.005、+0.012），与 CV 的标准差（约 0.01）同量级；需要逐折做配对比较（CV 每折的分数目前没有保存）。
  - CV 和 test 的分数接近，没有明显过拟合。
  - 722513 最难：recall 只有 0.43，被误判为 722511 的占 34%，被误判为 722515 的占 23%。722511 的 precision 高（0.84），722515 的 recall 高（0.71）但 precision 低（0.56）。
  - 无品牌门店比有品牌门店难（0.56 对 0.61）。

### 实验 2：错误分析和特征重要性（2026-12-06，`06_analysis.py`，Slurm job 410827，8 分钟）
- 目的：检查 B、C 组的提升是否稳定；找出哪些特征重要；理解错误来自哪里。
- 文件：`results/xgb_cv_fold_scores.csv`、`perm_importance_blocks.csv`、`perm_importance_features.csv`、`error_by_brand.csv`、`error_by_months.csv`、`error_by_spend.csv`、`error_feature_profile.csv`；图在 `figures/confusion_matrix_xgb_ABC.png` 和 `figures/permutation_importance_blocks.png`。
- 逐折配对比较（同样的 5 折，各特征集用自己的最优参数）：AB−A 平均 +0.0055（5 折中 5 折为正），ABC−AB 平均 +0.0099（5/5），ABC−A 平均 +0.0154（5/5，标准差 0.0025）。提升小，但稳定。
- Permutation importance（ABC 模型，测试集 Macro F1 0.614，每次重复 5 遍）：
  - 整组：A 组下降 0.257，C 组 0.039，B 组 0.005。
  - 特征块：客单价 **0.227**（远高于其他）；physical cross-shopping 0.029；支付中介 0.014；线上占比 0.013；online cross-shopping 0.007；顾客频次、日内消费模式、星期几分布、本地交叉购物都 ≤0.003；体量、收入和 B 组各项约为 0。
  - 单个特征：p25_spend_per_transaction 0.054、spend_per_transaction 0.029、c_physical_starbucks 0.007、p75 0.006、inter_square、median_spend_per_transaction、online_tx_share 等。
  - 注意：相关的特征之间会互相替代，permutation importance 会低估它们（例如体量和顾客数）；按特征块打乱可以部分缓解这个问题。
- `c_local_subway` 的检查：Subway 在训练集；测试集里这一列的 NaN 比例和取值在三类之间几乎一样，**不是本品牌 NaN 泄漏**。
- 错误来源：
  1. 客单价重叠：被判错的门店，客单价接近被预测成的那一类。例如 722511 被判成 722513 的店，p25 中位数为 $13.1（判对的 722511 为 $23.7，722513 为 $12.1）。
  2. **标签本身可能有问题（品牌层面）**：Raising Cane's（准确率 0.005）、Krystal（0.045）、Moe's Southwest Grill（0.03）、Wienerschnitzel（0.025）在 SafeGraph 中被标为 722511（正餐），但实际上是快餐，模型预测为 722513；Sweet Frog（冻酸奶，标为 722513）被预测成 722515；Krispy Kreme（标为 722515）被预测成 722513；Giordano's 和 Kura Sushi（标为 722513，实际更像正餐）被预测成 722511。也就是说，一部分"错误"是标签不一致，而不是模型错了。
  3. 数据量：只有 1 个月数据的店 Macro F1 为 0.48，有 10 到 12 个月的为 0.68；月消费最低的五分之一为 0.49，最高的五分之一为 0.66。
  4. 无品牌门店 0.56，有品牌门店 0.61。

### 实验 3：LR 和 RF（2026-12-06，已完成；LR 用时 22 分钟，RF 用时 37 分钟，两个任务都通过了 leakage checks）
- 目的：LR 检验分类是否需要非线性；RF 检验结论是否只对 XGBoost 成立。模型选择的依据是它们回答的问题，不看测试结果。
- 脚本 `07_lr_rf.py lr|rf`；Slurm：LR job 412727（4 CPU，16 GB，3 小时），RF job 412728（8 CPU，16 GB，2 小时）。资源按小样本实测推算（RF 每次训练约 50 秒，内存小于 5 GB）。
- 防泄漏（脚本中用 assert 检查）：特征只有 a_/b_/c_ 列，不含 ID、标签、品牌名、has_brand、n_months 或 samecat；train 和 test 之间、各 CV 折之间都没有共享的 group；LR 的中位数填补、缺失指示列和标准化都放在 Pipeline 里，只在训练折上拟合；log1p 是逐值变换，不从数据中学习任何东西；类别权重只用训练折计算；超参数只按 CV 选择；测试集只在最后预测一次。
- LR：对金额和计数类特征做 log1p → SimpleImputer(median, add_indicator) → StandardScaler → LogisticRegression(balanced)，C 取 {0.01, 0.1, 1, 10}。
- RF：300 棵树，max_features=sqrt，class_weight=balanced_subsample，直接处理 NaN，min_samples_leaf 取 {1, 5, 20}。
- 输出：`results/{lr,rf}_cv_results.csv`（包含每折分数）、`{lr,rf}_test_metrics.json`、`{lr,rf}_oof_predictions.parquet`（最优参数的 OOF 概率，供以后基于 CV 做诊断）、`{lr,rf}_test_predictions.parquet`。
- 最优参数：LR 在三个特征集上都选 C=0.01（网格的下边界；在 A 和 AB 上不同 C 之间差 <0.0005，在 ABC 上差 ≤0.004）；RF 都选 min_samples_leaf=5（取 1 时明显更差：A 0.579 对 0.606，说明树长满会过拟合）。
- 汇总脚本 `09_compare.py`：输出 `results/model_comparison.csv` 和 `figures/model_comparison.png`。

| 模型 | 特征集 | CV Macro F1 | Test Macro F1 | Test Acc | F1 511 / 513 / 515 | 有品牌 / 无品牌 |
|---|---|---|---|---|---|---|
| LR | A | 0.573 ± 0.006 | 0.565 | 0.629 | 0.747 / 0.380 / 0.569 | 0.557 / 0.517 |
| LR | AB | 0.576 ± 0.007 | 0.568 | 0.632 | 0.751 / 0.384 / 0.569 | 0.554 / 0.520 |
| LR | ABC | 0.585 ± 0.010 | 0.578 | 0.648 | 0.766 / 0.380 / 0.588 | 0.553 / 0.538 |
| RF | A | 0.606 ± 0.014 | 0.591 | 0.706 | 0.821 / 0.345 / 0.607 | 0.578 / 0.534 |
| RF | AB | 0.609 ± 0.015 | 0.597 | 0.710 | 0.823 / 0.356 / 0.613 | 0.584 / 0.538 |
| RF | ABC | 0.615 ± 0.014 | 0.599 | 0.714 | 0.825 / 0.353 / 0.619 | 0.580 / 0.541 |
| XGB | ABC | 0.620 ± 0.009 | 0.614 | 0.692 | 0.801 / 0.418 / 0.625 | 0.608 / 0.560 |

- 同样 5 折的配对比较：XGB 比 LR 高 +0.031 到 +0.036（5/5 折）；RF 比 LR 高 +0.030 到 +0.033（5/5）；XGB 和 RF 在 A 和 AB 上没有区别（−0.001 / +0.001，3/5），在 ABC 上 XGB 略高（+0.005，4/5）。ABC−A：LR +0.011，RF +0.009，XGB +0.015，三个模型都是 5/5 折为正。
- 结论：(1) "B、C 组带来小而稳定的提升"在三个模型上都成立；(2) 非线性模型比线性模型高约 0.03；(3) XGB 和 RF 的 CV 基本持平，test 上 XGB 更高（RF 的 CV−test 差距约 0.015，XGB 约 0.006）；RF 的 accuracy 最高，但 722513 的 F1 最低，更偏向多数类。
- 已知的微小问题：C 组品牌表和支付中介合并是在整个训练集（包括 CV 验证折）上做的，不涉及标签（只是频率统计），不影响测试集；可能让 CV 分数略微偏乐观，但对比较几个模型没有影响。

### 方法学原则：测试集的使用（2026-12-06，Enxi 指出）
- 实验 1 的测试结果（Macro F1 0.614，722513 recall 0.43）和实验 2 的错误分析（permutation importance、品牌错误分析）**都是在测试集上算的**。
- 之后任何设计决策（阈值调整、新特征、调参方向）都只能依据 **CV / out-of-fold（OOF）诊断**；如果某个决策是看了测试结果之后才做的，即使参数是在 CV 上搜索的，测试集也已经间接参与了设计。
- 处理方式：实验 1 的 0.614 作为主结果（这是看测试集之前就固定好的方案）；之后的改进如果做，必须先在 OOF 上找到依据，报告中标为探索性结果，并如实说明测试集已经被看过。

## 当前问题
已决定（2026-12-06，Enxi）：
- 去掉 722514，任务变为 3 分类：722511 / 722513 / 722515。
- 保留无品牌门店，每个无品牌 POI 单独作为一个分组；评估时分别报告有品牌和无品牌门店的结果。
- 数据字典已确认：SAME_CATEGORY_BRANDS 指同一 4 位 NAICS 下的品牌；LOCAL_BRANDS 指同一邮编内的品牌；ONLINE_SPEND 以外的消费都是线下消费。
- B 组字段缺失表示没有数据，原样保留为 NaN（XGBoost 直接处理；LR 填补缺失值并加缺失指示列）。
- 删除 NAICS 在不同月份变化的 POI（12,023 个）。
- 地理字段（CUSTOMER_HOME_CITY、经纬度等）不作为特征（建议，待确认）。
- 建模单位：一行 = 一家店（POI），把各月聚合起来；不设月数门槛，只有 1 个月的店也保留。n_months 不作为特征。
- 聚合原则（Enxi：偏态严重的取中位数）：月度体量类（消费额、笔数、顾客数）、人均类、中位数和分位数类、B/C 组百分比，都取各月的中位数；比例类（客单价、线上占比）先把各月原始量相加再相除；分布类（星期几、频次分桶、收入分桶、支付中介）先把各桶相加再归一化。顾客数不能跨月相加。
- B/C 组：字段有数据、但列表中没有某个 key 时，该 key 记为 0；整个字段缺失时为 NaN。
- 支付中介（SPEND_BY_TRANSACTION_INTERMEDIARY）的消费占比放进 A 组。
- 代码顺序：02 生成标签、分组和 A/B 特征 → 03 按品牌划分 → 04 交叉购物特征（C 组的品牌表只用训练集来挑，并去掉门店自己的品牌）。

待决定：
- 已决定：每个品牌最多保留 200 个 POI（见"最终划分"）。
- 已决定：出现在不到 0.5% 训练集 POI 中的支付中介合并为 `a_inter_other`。

## 下一步
1. 把 `splits.parquet`、`model_table.parquet` 和 samecat 泄漏的事告诉组员。
2. （已完成，见实验 1）XGBoost 全量运行：Slurm job 409294，16 个 CPU，32 GB 内存，时限 4 小时。方案：A/AB/ABC 三个特征集；按类别平衡加权；用 cv_fold 做 5 折分组 CV；网格 max_depth {4,6,8} × min_child_weight {1,10}；learning_rate 0.1，subsample 和 colsample 都是 0.8；early stopping 50，最多 1000 棵树；用最优参数在整个训练集上重新训练，然后在测试集上评估一次；另加 Dummy（most_frequent、stratified）。结果写入 `results/`，模型写入 `models/`。
3. （已完成，见实验 2）错误分析 `06_analysis.py`
4. （已完成，见实验 3）LR 和 RF `07_lr_rf.py`；汇总 `09_compare.py`：(1) 用各特征集的最优参数重跑 5 折，保存每折分数，做 A/AB/ABC 的配对比较；(2) 在测试集上对 ABC 模型做 permutation importance（按特征块和单个特征，每次重复 5 遍）；(3) 按品牌、数据月数、消费体量五分位分析错误，并比较"真实类别 → 预测类别"各组的特征中位数；(4) 混淆矩阵图和特征块重要性图，存到 `figures/`（png，可以上传 git）。
   - 小样本测试中，`c_local_subway` 和 `c_local_domino_s` 进入了单特征的前 10 名，需要在全量结果中检查是否和本品牌 NaN 有关。
