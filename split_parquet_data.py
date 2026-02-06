"""
从训练集划分有标签和无标签数据，用于半监督学习
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
import ast


def normalize_cwe(value) -> str:
    if value is None:
        return 'UNKNOWN_CWE'

    if isinstance(value, (list, tuple, set)):
        for item in value:
            item_str = str(item).strip().strip("'\"")
            if item_str:
                return item_str
        return 'UNKNOWN_CWE'

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return 'UNKNOWN_CWE'

        if stripped.startswith('[') and stripped.endswith(']'):
            try:
                parsed = ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                parsed = None
            if isinstance(parsed, (list, tuple)):
                for item in parsed:
                    item_str = str(item).strip().strip("'\"")
                    if item_str:
                        return item_str
                return 'UNKNOWN_CWE'

        if ',' in stripped:
            for part in stripped.split(','):
                part = part.strip().strip("'\"")
                if part:
                    return part

        stripped = stripped.strip("'\"")
        return stripped if stripped else 'UNKNOWN_CWE'

    return str(value).strip() or 'UNKNOWN_CWE'


# ============= 配置参数 =============
input_file = r"./dataset/train.parquet"  # 输入训练集
output_dir = r"./dataset"                 # 输出目录

labeled_ratio = 0.2      # 有标签数据比例 (20%)
random_seed = 2023
cwe_column_name = 'CWE ID'         # 指定CWE标签列名
vuln_code_column_name = 'func_before'  # 指定漏洞代码列名
# 保存时保留的列名，默认为只保留核心字段，如需全部列可设置为 None
columns_to_keep = [cwe_column_name, vuln_code_column_name]
# ===================================

print("=" * 60)
print("训练集划分脚本 - 有标签/无标签")
print("=" * 60)

# 创建输出目录
os.makedirs(output_dir, exist_ok=True)

# 读取训练数据
print(f"\n读取: {input_file}")
df = pd.read_parquet(input_file)
print(f"总样本数: {len(df)}")

# 校验必要列是否存在
required_columns = {cwe_column_name, vuln_code_column_name}
missing_columns = required_columns.difference(df.columns)
if missing_columns:
    missing = ', '.join(missing_columns)
    raise KeyError(f"数据集中缺少必要列: {missing}")

# 清理数据
print("\n清理数据...")
df[cwe_column_name] = df[cwe_column_name].fillna('UNKNOWN_CWE').astype(str).str.strip()
df[vuln_code_column_name] = df[vuln_code_column_name].fillna('').astype(str)
df = df.reset_index(drop=True)

# 规范化CWE列，确保列表或复合字符串被拆分为单一标签
df[cwe_column_name] = df[cwe_column_name].apply(normalize_cwe)

print(f"CWE类别数: {df[cwe_column_name].nunique()}")

# 显示类别分布
print("\nCWE分布（前10个）:")
print(df[cwe_column_name].value_counts().head(10))

# 检查稀有类别
cwe_counts = df[cwe_column_name].value_counts()
min_samples = 5
rare_cwes = cwe_counts[cwe_counts < min_samples].index.tolist()
print(f"\n样本数<{min_samples}的稀有类别: {len(rare_cwes)}个 (全部进入有标签集)")

# 分离稀有类别和常见类别
df_rare = df[df[cwe_column_name].isin(rare_cwes)]
df_common = df[~df[cwe_column_name].isin(rare_cwes)]

print(f"常见类别样本: {len(df_common)}")
print(f"稀有类别样本: {len(df_rare)}")

# 对常见类别进行分层抽样
if len(df_common) > 0:
    labeled_common, unlabeled_common = train_test_split(
        df_common,
        test_size=(1 - labeled_ratio),
        random_state=random_seed,
        stratify=df_common[cwe_column_name]
    )
else:
    labeled_common = pd.DataFrame(columns=df.columns)
    unlabeled_common = pd.DataFrame(columns=df.columns)

# 稀有类别全部标注
labeled_rare = df_rare.copy()

# 合并
labeled_df = pd.concat([labeled_common, labeled_rare], ignore_index=True).sample(frac=1, random_state=random_seed)
unlabeled_df = unlabeled_common.sample(frac=1, random_state=random_seed).reset_index(drop=True)

print(f"\n有标签数据: {len(labeled_df)} ({len(labeled_df)/len(df)*100:.1f}%)")
print(f"无标签数据: {len(unlabeled_df)} ({len(unlabeled_df)/len(df)*100:.1f}%)")

# 保存数据
print("\n" + "=" * 60)
print("保存数据")
print("=" * 60)

def select_columns(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if columns_to_keep is None:
        return df
    missing = set(columns_to_keep) - set(df.columns)
    if missing:
        missing_str = ', '.join(missing)
        raise KeyError(f"{name} 缺少以下需保留的列: {missing_str}")
    return df[columns_to_keep]

labeled_path = os.path.join(output_dir, 'train_labeled.parquet')
select_columns(labeled_df, '有标签数据集').to_parquet(labeled_path, index=False)
print(f"[OK] 有标签: {labeled_path}")

unlabeled_path = os.path.join(output_dir, 'train_unlabeled.parquet')
select_columns(unlabeled_df, '无标签数据集').to_parquet(unlabeled_path, index=False)
print(f"[OK] 无标签: {unlabeled_path}")

print("\n[SUCCESS] 完成!")
print(f"\n配置文件路径:")
print(f"  parquet_train_path: '{labeled_path}'")
print(f"  parquet_unlabeled_path: '{unlabeled_path}'")
