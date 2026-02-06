# SSVD 多分类训练指南

## 模型结构
- **骨干模型**：`LineVul_SSVD/RobertaModel.py` 中的 `BaseModel` 基于 RoBERTa，加载 `LineVul_SSVD/codebert` 并输出 768 维表示，分类头包含一层全连接和 `tanh` 激活再接 Dropout，最终输出 `num_classes` 个 logits。@LineVul_SSVD/RobertaModel.py#7-80
- **损失函数**：
  - 教师模型默认使用交叉熵；可按配置切换 Focal/Balance Loss。@LineVul_SSVD/train_teacher.py#181-233
  - 学生模型在交叉熵基础上叠加 SSVD Triplet 对比损失，系数由 `coef_student` 控制。@LineVul_SSVD/train_student.py#446-571
- **数据集封装**：`ParquetDataset` 从 parquet 中读取 `CWE` 作为标签、`code` 作为文本，预处理包含伪标签与方差信息，记录 `num_classes` 与 `label_map`。@LineVul_SSVD/dataset.py#206-315

## 训练流程
1. **数据划分**：运行 `split_parquet_data.py` 将 `merged.parquet` 拆分为有标签、无标签、验证、测试集，并更新 `config.yaml` 中路径；处理空值与长尾类别。@split_parquet_data.py#1-201 @LineVul_SSVD/config.yaml#16-33
2. **教师训练**：`build_teacher.py` 读取配置、设置随机种子，加载 `train_labeled/val/test` 数据，通过 `train_teacher.py` 训练并在验证集早停，最佳权重保存为 `teachers/.../best_teacher.pth`。@build_teacher.py#1-58 @LineVul_SSVD/train_teacher.py#1-340
3. **学生训练**：`build_student.py` 加载教师权重，调用 `train_student.py` 对 `train_unlabeled.parquet` 进行伪标签自训练并记录多分类指标；输出位于 `checkpoint/.../best_student.pth` 与 Excel 指标。@build_student.py#1-70 @LineVul_SSVD/train_student.py#90-351

## 运行指南（PowerShell）
在运行命令前请 `conda activate <你的环境>`，以下示例使用 `pytorch-csy` 环境。

### 1. 数据划分
```powershell
C:\Users\14810\.conda\envs\pytorch-csy\python.exe split_parquet_data.py \
  --input F:\dataset\real-vul\漏洞数据\merged.parquet \
  --output_dir F:\dataset\real-vul\漏洞数据\split_merged
```

### 2. 训练教师模型
```powershell
C:\Users\14810\.conda\envs\pytorch-csy\python.exe build_teacher.py \
  --label_rate 1.0 \
  --dataset merged_data \
  --stopper_mode f1acc \
  --base_model LineVul
```
输出：`LineVul_SSVD/teachers/merged_data/slice_0/1.0/best_teacher.pth`

### 3. 训练学生模型
```powershell
C:\Users\14810\.conda\envs\pytorch-csy\python.exe build_student.py \
  --label_rate 1.0 \
  --dataset merged_data \
  --base_model LineVul
```
输出：`LineVul_SSVD/checkpoint/merged_data/slice_0/1.0/<时间戳>/best_student.pth`

## 清理记录
- 已移除 `view_pkl.py` 与 `TQDM_PROGRESS_GUIDE.md`，避免干扰当前多分类流程。

python build_student.py --label_rate 1.0 --dataset merged_data --base_model LineVul