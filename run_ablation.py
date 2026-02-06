"""
消融实验脚本 (Ablation Study)

测试3个核心组件对模型性能的贡献:
1. 伪标签生成 (Pseudo-Label Generation)
2. 知识蒸馏 (Knowledge Distillation)
3. EMA更新教师 (EMA Teacher Update)

用法:
    python run_ablation.py --list                    # 查看所有实验
    python run_ablation.py --experiment all          # 运行所有消融实验
    python run_ablation.py --experiment no_pseudo    # 运行单个实验
    python run_ablation.py --dry_run                 # 预览命令
"""
import os
import yaml
import copy
import argparse
import pandas as pd
from datetime import datetime


# ============================================================================
# 消融实验配置 (3个核心组件)
# ============================================================================

ABLATION_CONFIGS = {
    # -------------------------------------------------------------------------
    # 完整模型 (Full Model)
    # -------------------------------------------------------------------------
    'full_model': {
        'description': '完整模型 (伪标签 + 知识蒸馏 + EMA)',
        'script': 'build_student.py',
        'config_overrides': {
            'sampling': {'use_pseudo_label': True},
            'distillation': {'enabled': True},
            'loss': {'use_ema': True}
        }
    },
    
    # -------------------------------------------------------------------------
    # 消融1: 无伪标签生成
    # -------------------------------------------------------------------------
    'no_pseudo_label': {
        'description': '无伪标签生成 (w/o Pseudo-Label)',
        'script': 'build_student.py',
        'config_overrides': {
            'sampling': {'use_pseudo_label': False},
            'distillation': {'enabled': True},
            'loss': {'use_ema': True}
        }
    },
    
    # -------------------------------------------------------------------------
    # 消融2: 无知识蒸馏
    # -------------------------------------------------------------------------
    'no_distillation': {
        'description': '无知识蒸馏 (w/o Knowledge Distillation)',
        'script': 'build_student.py',
        'config_overrides': {
            'sampling': {'use_pseudo_label': True},
            'distillation': {'enabled': False},
            'loss': {'use_ema': True}
        }
    },
    
    # -------------------------------------------------------------------------
    # 消融3: 无EMA更新教师
    # -------------------------------------------------------------------------
    'no_ema': {
        'description': '无EMA更新教师 (w/o EMA Teacher Update)',
        'script': 'build_student.py',
        'config_overrides': {
            'sampling': {'use_pseudo_label': True},
            'distillation': {'enabled': True},
            'loss': {'use_ema': False}
        }
    },
    
    # -------------------------------------------------------------------------
    # 基线: 仅教师模型
    # -------------------------------------------------------------------------
    'baseline_teacher': {
        'description': '基线: 仅教师模型 (无自训练)',
        'script': 'build_teacher.py',
        'config_overrides': {}
    },
}

# 实验组
EXPERIMENT_GROUPS = {
    'ablation': ['full_model', 'no_pseudo_label', 'no_distillation', 'no_ema'],
    'all': ['baseline_teacher', 'full_model', 'no_pseudo_label', 'no_distillation', 'no_ema'],
}


def deep_update(base_dict, update_dict):
    """递归更新字典"""
    result = copy.deepcopy(base_dict)
    for key, value in update_dict.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def create_ablation_config(base_config, overrides):
    """创建消融实验配置"""
    return deep_update(base_config, overrides)


def run_single_experiment(exp_name, exp_config, base_config, args):
    """运行单个消融实验"""
    print(f"\n{'='*60}")
    print(f"实验: {exp_name}")
    print(f"描述: {exp_config['description']}")
    print(f"{'='*60}")
    
    # 创建实验配置
    config = create_ablation_config(base_config, exp_config['config_overrides'])
    
    # 保存实验配置
    exp_dir = f'LineVul_SSVD/ablation/{args.dataset}/{exp_name}'
    os.makedirs(exp_dir, exist_ok=True)
    
    config_path = os.path.join(exp_dir, 'config.yaml')
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, allow_unicode=True)
    
    # 生成运行命令
    script = exp_config['script']
    cmd = f"python {script} --dataset {args.dataset} --label_rate {args.label_rate} --base_model {args.base_model} --stopper_mode {args.stopper_mode}"
    
    print(f"命令: {cmd}")
    print(f"配置变更:")
    for section, changes in exp_config['config_overrides'].items():
        for key, value in changes.items():
            print(f"  {section}.{key}: {value}")
    
    if not args.dry_run:
        # 临时替换配置文件
        original_config_path = 'LineVul_SSVD/config.yaml'
        backup_path = 'LineVul_SSVD/config.yaml.backup'
        
        # 备份原配置
        if os.path.exists(original_config_path):
            os.rename(original_config_path, backup_path)
        
        try:
            # 使用实验配置
            with open(original_config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config, f, allow_unicode=True)
            
            # 运行实验
            print(f"\n开始运行实验...")
            ret = os.system(cmd)
            
            if ret != 0:
                print(f"[WARNING] 实验 {exp_name} 返回非零状态: {ret}")
            else:
                print(f"[SUCCESS] 实验 {exp_name} 完成")
                
        finally:
            # 恢复原配置
            if os.path.exists(original_config_path):
                os.remove(original_config_path)
            if os.path.exists(backup_path):
                os.rename(backup_path, original_config_path)
    
    return exp_name, exp_config['description']


def generate_ablation_table():
    """生成消融实验结果表格模板"""
    rows = [
        {'Method': 'Full Model', 'Pseudo-Label': '✓', 'KD': '✓', 'EMA': '✓', 'Acc': '', 'F1': '', 'MCC': ''},
        {'Method': 'w/o Pseudo-Label', 'Pseudo-Label': '✗', 'KD': '✓', 'EMA': '✓', 'Acc': '', 'F1': '', 'MCC': ''},
        {'Method': 'w/o KD', 'Pseudo-Label': '✓', 'KD': '✗', 'EMA': '✓', 'Acc': '', 'F1': '', 'MCC': ''},
        {'Method': 'w/o EMA', 'Pseudo-Label': '✓', 'KD': '✓', 'EMA': '✗', 'Acc': '', 'F1': '', 'MCC': ''},
        {'Method': 'Teacher Only', 'Pseudo-Label': '✗', 'KD': '✗', 'EMA': '✗', 'Acc': '', 'F1': '', 'MCC': ''},
    ]
    df = pd.DataFrame(rows)
    return df


def print_ablation_table():
    """打印消融实验表格"""
    print("\n消融实验设计:")
    print("=" * 70)
    print(f"{'Method':<25} {'Pseudo-Label':<15} {'KD':<10} {'EMA':<10}")
    print("-" * 70)
    print(f"{'Full Model':<25} {'✓':<15} {'✓':<10} {'✓':<10}")
    print(f"{'w/o Pseudo-Label':<25} {'✗':<15} {'✓':<10} {'✓':<10}")
    print(f"{'w/o Knowledge Distill':<25} {'✓':<15} {'✗':<10} {'✓':<10}")
    print(f"{'w/o EMA Update':<25} {'✓':<15} {'✓':<10} {'✗':<10}")
    print(f"{'Teacher Only (Baseline)':<25} {'✗':<15} {'✗':<10} {'✗':<10}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description='Run ablation experiments')
    parser.add_argument('--experiment', type=str, default='ablation',
                        choices=list(EXPERIMENT_GROUPS.keys()) + list(ABLATION_CONFIGS.keys()),
                        help='Experiment group or single experiment name')
    parser.add_argument('--dataset', type=str, default='merged_data')
    parser.add_argument('--label_rate', type=str, default='1.0')
    parser.add_argument('--base_model', type=str, default='LineVul')
    parser.add_argument('--stopper_mode', type=str, default='f1acc')
    parser.add_argument('--dry_run', action='store_true', help='Only print commands without running')
    parser.add_argument('--list', action='store_true', help='List all experiments')
    parser.add_argument('--generate_table', action='store_true', help='Generate result table template')
    args = parser.parse_args()
    
    # 列出所有实验
    if args.list:
        print("\n可用的消融实验:")
        print("-" * 60)
        for name, config in ABLATION_CONFIGS.items():
            print(f"  {name:20s} - {config['description']}")
        print("\n实验组:")
        print("-" * 60)
        for group, exps in EXPERIMENT_GROUPS.items():
            print(f"  {group:15s} - {', '.join(exps)}")
        print_ablation_table()
        return
    
    # 生成结果表格模板
    if args.generate_table:
        df = generate_ablation_table()
        output_path = 'ablation_results.xlsx'
        df.to_excel(output_path, index=False)
        print(f"已生成消融实验表格模板: {output_path}")
        print_ablation_table()
        return
    
    # 加载基础配置
    with open('LineVul_SSVD/config.yaml', 'r', encoding='utf-8') as f:
        base_config = yaml.safe_load(f)
    
    # 确定要运行的实验
    if args.experiment in EXPERIMENT_GROUPS:
        experiments = EXPERIMENT_GROUPS[args.experiment]
    else:
        experiments = [args.experiment]
    
    print(f"\n消融实验计划")
    print(f"=" * 60)
    print(f"数据集: {args.dataset}")
    print(f"标签率: {args.label_rate}")
    print(f"实验数: {len(experiments)}")
    print(f"Dry run: {args.dry_run}")
    print_ablation_table()
    
    # 运行实验
    results = []
    for exp_name in experiments:
        if exp_name not in ABLATION_CONFIGS:
            print(f"[WARNING] 未知实验: {exp_name}")
            continue
        
        exp_config = ABLATION_CONFIGS[exp_name]
        result = run_single_experiment(exp_name, exp_config, base_config, args)
        results.append(result)
    
    # 总结
    print(f"\n{'='*60}")
    print("消融实验完成")
    print(f"{'='*60}")
    for name, desc in results:
        print(f"  ✓ {name}: {desc}")


if __name__ == '__main__':
    main()
