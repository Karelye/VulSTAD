"""
学生模型训练入口 (数据增强版本)
使用经典数据增强方法替代伪标签生成

用法:
    python build_student_aug.py --dataset merged_data --label_rate 1.0 --base_model LineVul --stopper_mode f1acc
"""
import os
import yaml
import argparse
from LineVul_SSVD.train_student_aug import train_student_with_augmentation


def build_student_aug():
    parser = argparse.ArgumentParser(description='Train student model with data augmentation')
    parser.add_argument('--dataset', type=str, default='merged_data', help='Dataset name')
    parser.add_argument('--label_rate', type=str, default='1.0', help='Label rate')
    parser.add_argument('--base_model', type=str, default='LineVul', help='Base model name')
    parser.add_argument('--stopper_mode', type=str, default='f1acc', help='Stopper mode')
    parser.add_argument('--slice', type=int, default=0, help='Data slice')
    args = parser.parse_args()
    
    # 加载配置
    with open('LineVul_SSVD/config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 设置路径
    config['data']['slice'] = args.slice
    config['data']['label_rate'] = args.label_rate
    config['train']['stopper_mode'] = args.stopper_mode
    
    # 教师模型路径
    teacher_dir = f'LineVul_SSVD/teachers/{args.dataset}/slice_{args.slice}/{args.label_rate}'
    teacher_path = os.path.join(teacher_dir, 'best_teacher.pth')
    
    if not os.path.exists(teacher_path):
        print(f'[ERROR] Teacher model not found: {teacher_path}')
        print('Please train teacher model first: python build_teacher.py ...')
        return
    
    # 学生模型保存路径
    ckpt_path = f'LineVul_SSVD/students_aug/{args.dataset}/slice_{args.slice}/{args.label_rate}'
    os.makedirs(ckpt_path, exist_ok=True)
    
    # Excel路径
    excel_path = os.path.join(ckpt_path, 'metrics.xlsx')
    
    # 保存配置
    config_save_path = os.path.join(ckpt_path, 'config.yaml')
    with open(config_save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, allow_unicode=True)
    
    print(f'[INFO] Teacher model: {teacher_path}')
    print(f'[INFO] Output path: {ckpt_path}')
    print(f'[INFO] Augmentation enabled: {config.get("augmentation", {}).get("enabled", False)}')
    
    # 训练
    try:
        scores = train_student_with_augmentation(ckpt_path, excel_path, teacher_path, config)
        print(f'\n[DONE] Final F1: {scores["f1"]:.4f}')
    except Exception as e:
        print(f'[ERROR] Training failed: {e}')
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    build_student_aug()
