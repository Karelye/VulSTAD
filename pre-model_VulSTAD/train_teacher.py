"""
教师模型训练脚本 (精简版)
"""
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from stopper import EarlyStopping
from logger import TrainingLogger, MetricMeters
from .dataset import TXTDataset, ParquetDataset
from .models import create_model, BaseModel
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import precision_score, f1_score, recall_score, matthews_corrcoef, cohen_kappa_score, roc_auc_score, confusion_matrix
from tqdm import tqdm


def train_teacher(ckpt_path, config):
    """训练教师模型"""
    train_config = config['train']
    data_config = config['data']
    loss_config = config['loss']
    
    set_random_seed(train_config['random_seed'])
    
    # 加载数据集
    if data_config.get('use_parquet', False):
        train_dset = ParquetDataset(
            data_config['parquet_train_path'],
            train_config['transformers_model_name'],
            data_config['max_seq_len'],
            mode='train',
            cwe_column=data_config.get('cwe_column', 'CWE ID'),
            code_column=data_config.get('code_column', 'func_before')
        )
        label_map = train_dset.label_map
        val_dset = ParquetDataset(
            data_config['parquet_val_path'],
            train_config['transformers_model_name'],
            data_config['max_seq_len'],
            label_map=label_map,
            cwe_column=data_config.get('cwe_column', 'CWE ID'),
            code_column=data_config.get('code_column', 'func_before')
        )
        test_dset = ParquetDataset(
            data_config['parquet_test_path'],
            train_config['transformers_model_name'],
            data_config['max_seq_len'],
            label_map=label_map,
            cwe_column=data_config.get('cwe_column', 'CWE ID'),
            code_column=data_config.get('code_column', 'func_before')
        )
        
        # 保存label_map供学生模型使用
        import pickle
        label_map_path = os.path.join(ckpt_path, 'label_map.pkl')
        with open(label_map_path, 'wb') as f:
            pickle.dump(label_map, f)
        print(f'[INFO] Saved label_map to {label_map_path}')
    else:
        base_path = f'{data_config["ssl_data_path"]}/slice_{data_config["slice"]}/{data_config["label_rate"]}'
        train_dset = TXTDataset(f'{base_path}/train.txt', train_config['transformers_model_name'], data_config['max_seq_len'], mode='train')
        val_dset = TXTDataset(f'{base_path}/val.txt', train_config['transformers_model_name'], data_config['max_seq_len'])
        test_dset = TXTDataset(f'{base_path}/test.txt', train_config['transformers_model_name'], data_config['max_seq_len'])
    
    num_classes = train_dset.num_classes
    print(f'[INFO] Creating data loaders...')
    
    # Windows上num_workers=0更稳定
    num_workers = 0 if os.name == 'nt' else 4
    train_loader = DataLoader(train_dset, batch_size=train_config['batch_size'], shuffle=True, pin_memory=True, num_workers=num_workers)
    val_loader = DataLoader(val_dset, batch_size=train_config['eval_batch_size'], pin_memory=True, num_workers=num_workers)
    test_loader = DataLoader(test_dset, batch_size=train_config['eval_batch_size'], pin_memory=True, num_workers=num_workers)
    
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f'[INFO] Loading model to {device}...')
    
    # 支持多种模型类型 (CodeBERT, CodeT5, UniXcoder等)
    model_type = train_config.get('model_type', 'auto')
    model = create_model(
        train_config['transformers_model_name'], 
        num_classes=num_classes, 
        model_type=model_type,
        output_hidden_states=True
    )
    
    max_steps = train_config['epoch_stop_patience'] * len(train_loader) * 3
    warmup_steps = len(train_loader) * train_config['epoch_stop_patience'] // 5
    optimizer, scheduler = get_optimizer(model, train_config, max_steps, warmup_steps)
    
    logger = TrainingLogger(dest_path=os.path.join(ckpt_path, 'teacher_log.txt'))
    
    # 简化的初始化日志
    logger.print(f'=== Teacher Training ===')
    logger.print(f'Classes: {num_classes} | Train: {len(train_dset)} | Val: {len(val_dset)} | Test: {len(test_dset)}')
    logger.print(f'Device: {device}')
    
    model = model.to(device)
    metric_meter = MetricMeters()
    all_labels = np.arange(num_classes)
    
    # 简化的最佳模型追踪
    best_f1 = 0.0
    best_model_path = os.path.join(ckpt_path, 'best_teacher.pth')
    no_improve_count = 0
    
    # 训练循环
    pbar = tqdm(range(train_config['epoch_stop_patience'] * 2), desc='Training')
    
    for epoch in pbar:
        # 训练
        train_loss, train_acc = train_epoch(train_loader, model, optimizer, scheduler, device, loss_config)
        
        # 验证 (前5个epoch跳过)
        if epoch >= 5:
            val_scores = evaluate(val_loader, model, metric_meter, device, all_labels)
            
            # 更新进度条
            pbar.set_postfix({'loss': f'{train_loss:.4f}', 'acc': f'{val_scores["accuracy"]*100:.1f}%', 'f1': f'{val_scores["f1"]:.3f}'})
            
            # 保存F1最高的模型
            if val_scores['f1'] > best_f1:
                best_f1 = val_scores['f1']
                no_improve_count = 0
                save_checkpoint(model, best_model_path)
                logger.print(f'Epoch {epoch+1} | Val Acc: {val_scores["accuracy"]*100:.2f}% | F1: {val_scores["f1"]:.4f} | Saved')
            else:
                no_improve_count += 1
            
            # Early stopping
            if no_improve_count >= train_config['epoch_stop_patience']:
                logger.print(f'Early stopped at epoch {epoch+1}')
                break
        else:
            pbar.set_postfix({'loss': f'{train_loss:.4f}', 'acc': f'{train_acc*100:.1f}%'})
    
    pbar.close()
    
    # 如果从未保存过模型，保存当前模型
    if not os.path.exists(best_model_path):
        save_checkpoint(model, best_model_path)
        logger.print('Saved final model (no improvement detected during training).')
    
    # 加载最佳模型并测试
    load_checkpoint(model, best_model_path)
    test_scores = evaluate(test_loader, model, metric_meter, device, all_labels)
    
    # 简化的测试结果日志
    logger.print(f'=== Test Results ===')
    logger.print(f'Acc: {test_scores["accuracy"]*100:.2f}% | F1: {test_scores["f1"]:.4f} | MCC: {test_scores["mcc"]:.4f}')
    
    return test_scores


def train_epoch(loader, model, optimizer, scheduler, device, config):
    """单个epoch训练"""
    model.train()
    total_loss, total_correct, total_samples = 0, 0, 0
    
    for batch in tqdm(loader, desc='Training', leave=False):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        label = batch['label'].to(device).long()
        
        output = model(input_ids, attention_mask=attention_mask)
        logits = output['logits']
        
        loss = F.cross_entropy(logits, label)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        total_correct += (logits.argmax(1) == label).sum().item()
        total_samples += len(label)
    
    return total_loss / len(loader), total_correct / total_samples


def evaluate(loader, model, metric_meter, device, all_labels):
    """评估模型"""
    model.eval()
    metric_meter.reset(mode='eval')
    
    logits_list, targets_list, preds_list = [], [], []
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc='Evaluating', leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            label = batch['label'].to(device).long()
            
            output = model(input_ids, attention_mask=attention_mask)
            logits = output['logits']
            
            loss = F.cross_entropy(logits, label)
            total_loss += loss.item()
            
            logits_list.append(F.softmax(logits, dim=1).cpu().numpy())
            targets_list.append(label.cpu().numpy())
            preds_list.append(logits.argmax(1).cpu().numpy())
    
    # 合并结果
    logits_all = np.concatenate(logits_list)
    targets_all = np.concatenate(targets_list)
    preds_all = np.concatenate(preds_list)
    
    # 计算指标
    scores = {
        'class_loss': total_loss / len(loader),
        'accuracy': (preds_all == targets_all).mean(),
        'precision': precision_score(targets_all, preds_all, average='macro', zero_division=0),
        'recall': recall_score(targets_all, preds_all, average='macro', zero_division=0),
        'f1': f1_score(targets_all, preds_all, average='macro', zero_division=0),
        'mcc': matthews_corrcoef(targets_all, preds_all) if len(np.unique(targets_all)) > 1 else 0,
        'kappa': cohen_kappa_score(targets_all, preds_all),
    }
    
    try:
        scores['auc'] = roc_auc_score(targets_all, logits_all, multi_class='ovr', average='macro')
    except:
        scores['auc'] = 0.0
    
    return scores


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def save_checkpoint(model, path):
    if isinstance(model, nn.DataParallel):
        torch.save(model.module.state_dict(), path)
    else:
        torch.save(model.state_dict(), path)


def load_checkpoint(model, path):
    if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(torch.load(path))
    else:
        model.load_state_dict(torch.load(path))


def get_optimizer(model, config, max_steps, warmup_steps):
    no_decay = ['bias', 'LayerNorm.weight', 'layer_norm.weight']
    
    # 获取所有参数 (兼容不同模型结构)
    if hasattr(model, 'encoder'):
        params = model.encoder.named_parameters()
    else:
        params = model.named_parameters()
    
    optimizer = optim.AdamW([
        {'params': [p for n, p in params if not any(nd in n for nd in no_decay)],
         'weight_decay': config['weight_decay'], 'lr': config['bert_lr']},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         'weight_decay': 0.0, 'lr': config['bert_lr']},
    ], eps=1e-8)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=max_steps)
    return optimizer, scheduler
