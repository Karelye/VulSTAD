import argparse
import os
import pickle
from pathlib import Path
from typing import Optional

import torch
import yaml
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import matthews_corrcoef, f1_score, precision_score, recall_score, accuracy_score

from LineVul_SSVD.dataset import ParquetDataset, TXTDataset
from LineVul_SSVD.models import create_model


def load_config(path: Path) -> dict:
    with path.open('r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_label_map(path: Optional[Path]):
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(f"label_map 文件不存在: {path}")
    with path.open('rb') as f:
        return pickle.load(f)


def build_dataset(config: dict, split: str, label_map=None):
    data_cfg = config['data']
    train_cfg = config['train']
    max_seq_len = data_cfg['max_seq_len']

    path_key = {
        'train': 'parquet_train_path',
        'val': 'parquet_val_path',
        'test': 'parquet_test_path'
    }[split]

    data_path = data_cfg[path_key]

    if data_cfg.get('use_parquet', False):
        dataset = ParquetDataset(
            data_path,
            train_cfg['transformers_model_name'],
            max_seq_len,
            mode=split,
            label_map=label_map,
            cwe_column=data_cfg.get('cwe_column', 'CWE ID'),
            code_column=data_cfg.get('code_column', 'func_before')
        )
    else:
        base_path = f"{data_cfg['ssl_data_path']}/slice_{data_cfg['slice']}/{data_cfg['label_rate']}"
        file_map = {
            'train': f'{base_path}/train.txt',
            'val': f'{base_path}/val.txt',
            'test': f'{base_path}/test.txt'
        }
        dataset = TXTDataset(
            file_map[split],
            train_cfg['transformers_model_name'],
            max_seq_len,
            mode=split,
            label_map=label_map
        )

    return dataset


def load_checkpoint(model: torch.nn.Module, ckpt_path: Path, device: torch.device):
    if not ckpt_path.exists():
        raise FileNotFoundError(f"找不到学生模型权重: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location=device)
    if isinstance(model, torch.nn.DataParallel):
        model.module.load_state_dict(state_dict)
    else:
        model.load_state_dict(state_dict)


def evaluate_mcc(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    preds, targets = [], []
    probs = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs['logits'] if isinstance(outputs, dict) else outputs

            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(batch['label'].cpu().numpy())
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())

    preds_all = np.concatenate(preds)
    targets_all = np.concatenate(targets)
    probs_all = np.concatenate(probs)

    metrics = {
        'mcc': matthews_corrcoef(targets_all, preds_all) if len(np.unique(targets_all)) > 1 else 0.0,
        'accuracy': accuracy_score(targets_all, preds_all),
        'precision': precision_score(targets_all, preds_all, average='macro', zero_division=0),
        'recall': recall_score(targets_all, preds_all, average='macro', zero_division=0),
        'f1': f1_score(targets_all, preds_all, average='macro', zero_division=0),
        'samples': len(targets_all)
    }

    return metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate student model MCC')
    parser.add_argument('--config', default='LineVul_SSVD/config.yaml', help='配置文件路径')
    parser.add_argument('--checkpoint', required=True, help='学生模型checkpoint路径，如 best_student.pth')
    parser.add_argument('--label-map', help='label_map.pkl 路径，用于保持类别映射一致')
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test'], help='评估数据集划分')
    parser.add_argument('--batch-size', type=int, help='评估批次大小，默认使用配置中的 eval_batch_size')
    parser.add_argument('--device', default=None, help="计算设备，例如 'cuda:0' 或 'cpu'")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)

    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))

    label_map = load_label_map(Path(args.label_map)) if args.label_map else None
    dataset = build_dataset(config, args.split, label_map=label_map)
    if label_map is None:
        # 若未提供 label_map，确保后续使用一致的映射
        label_map = dataset.label_map

    batch_size = args.batch_size or config['train']['eval_batch_size']
    num_workers = 0 if os.name == 'nt' else 4
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    num_classes = dataset.num_classes
    model = create_model(
        config['train']['transformers_model_name'],
        num_classes=num_classes,
        model_type=config['train'].get('model_type', 'auto'),
        output_hidden_states=True
    )
    load_checkpoint(model, Path(args.checkpoint), device)
    model = model.to(device)

    metrics = evaluate_mcc(model, loader, device)
    print('=' * 60)
    print(f"评估数据集: {args.split}")
    print(f"样本数量: {metrics['samples']}")
    print(f"MCC: {metrics['mcc']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision(macro): {metrics['precision']:.4f}")
    print(f"Recall(macro): {metrics['recall']:.4f}")
    print(f"F1(macro): {metrics['f1']:.4f}")
    print('=' * 60)


if __name__ == '__main__':
    main()
