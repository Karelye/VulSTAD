"""
学生模型训练脚本 (数据增强版本)
使用经典数据增强方法替代伪标签生成
"""
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import pandas as pd

from .dataset import ParquetDataset, TXTDataset
from .models import create_model
from .augmentation import CodeAugmenter, create_augmenter
from .distillation import KnowledgeDistillationLoss, ProgressiveDistillation
from logger import TrainingLogger
from transformers import get_linear_schedule_with_warmup, AutoTokenizer
from sklearn.metrics import precision_score, f1_score, recall_score, matthews_corrcoef


class AugmentedParquetDataset(Dataset):
    """
    带数据增强的Parquet数据集
    在__getitem__时动态生成增强样本
    """
    def __init__(self, data_path, transformers_model_name, max_seq_len=512,
                 augmenter=None, augment_prob=0.5, label_map=None, mode='train'):
        self.data_path = data_path
        self.max_seq_len = max_seq_len
        self.augmenter = augmenter
        self.augment_prob = augment_prob
        self.mode = mode
        
        # 加载tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(transformers_model_name)
        
        # 加载数据
        self.data, self.num_classes, self.label_map = self._parse_data(data_path, label_map)
        
    def _parse_data(self, data_path, label_map=None):
        """解析parquet数据"""
        df = pd.read_parquet(data_path)
        dataset = df[['CWE ID', 'func_before']].copy()
        dataset.columns = ['cwe', 'text']
        
        # 清理数据
        dataset = dataset.dropna(subset=['cwe', 'text'])
        dataset['cwe'] = dataset['cwe'].astype(str).str.strip()
        dataset['text'] = dataset['text'].astype(str)
        dataset = dataset[(dataset['cwe'] != '') & (dataset['text'].str.strip() != '')]
        
        # 创建标签映射
        if label_map is None:
            unique_cwes = sorted(dataset['cwe'].unique())
            label_map = {cwe: idx for idx, cwe in enumerate(unique_cwes)}
        else:
            dataset = dataset[dataset['cwe'].isin(label_map.keys())].copy()
        
        num_classes = len(label_map)
        dataset['label'] = dataset['cwe'].map(label_map)
        dataset = dataset[dataset['label'].notna()].copy()
        dataset['label'] = dataset['label'].astype(int)
        
        dataset.reset_index(drop=True, inplace=True)
        dataset = dataset[['text', 'label']]
        
        if self.mode == 'train':
            print(f"[AugDataset] Loaded {len(dataset)} samples, {num_classes} classes")
        
        return dataset, num_classes, label_map
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        text = row['text']
        label = row['label']
        
        # 数据增强
        if self.augmenter is not None and self.mode == 'train':
            if random.random() < self.augment_prob:
                text = self.augmenter.augment(text)
        
        # Tokenize
        X = self.tokenizer(
            text, 
            padding='max_length', 
            truncation=True, 
            return_tensors='pt',
            max_length=self.max_seq_len,
            return_attention_mask=True
        )
        
        result = {
            "input_ids": X["input_ids"].squeeze(0),
            "attention_mask": X["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
            "index": idx
        }
        
        if "token_type_ids" in X:
            result["token_type_ids"] = X["token_type_ids"].squeeze(0)
        
        return result


def train_student_with_augmentation(ckpt_path, excel_path, teacher_path, config):
    """使用数据增强训练学生模型"""
    train_config = config['train']
    data_config = config['data']
    loss_config = config['loss']
    aug_config = config.get('augmentation', {})
    distill_config = config.get('distillation', {})
    
    set_random_seed(train_config['random_seed'])
    logger = TrainingLogger(dest_path=os.path.join(ckpt_path, 'student_aug_log.txt'))
    
    # 加载教师模型的label_map
    import pickle
    teacher_dir = os.path.dirname(teacher_path)
    label_map_path = os.path.join(teacher_dir, 'label_map.pkl')
    if os.path.exists(label_map_path):
        with open(label_map_path, 'rb') as f:
            label_map = pickle.load(f)
        logger.print(f'Loaded label_map ({len(label_map)} classes)')
    else:
        label_map = None
    
    # 创建数据增强器
    augmenter = None
    if aug_config.get('enabled', False):
        strategy = aug_config.get('strategy', 'medium')
        augmenter = create_augmenter(
            strategy=strategy,
            token_delete_prob=aug_config.get('token_delete_prob', 0.1),
            token_replace_prob=aug_config.get('token_replace_prob', 0.1),
            identifier_replace_prob=aug_config.get('identifier_replace_prob', 0.15)
        )
        logger.print(f'Data Augmentation: strategy={strategy}')
    
    # 加载数据集 (带增强)
    train_dset = AugmentedParquetDataset(
        data_config['parquet_train_path'],
        train_config['transformers_model_name'],
        data_config['max_seq_len'],
        augmenter=augmenter,
        augment_prob=aug_config.get('augment_prob', 0.5),
        label_map=label_map,
        mode='train',
        cwe_column=data_config.get('cwe_column', 'CWE ID'),
        code_column=data_config.get('code_column', 'func_before')
    )
    label_map = train_dset.label_map
    
    val_dset = AugmentedParquetDataset(
        data_config['parquet_val_path'],
        train_config['transformers_model_name'],
        data_config['max_seq_len'],
        augmenter=None,  # 验证集不增强
        label_map=label_map,
        mode='val',
        cwe_column=data_config.get('cwe_column', 'CWE ID'),
        code_column=data_config.get('code_column', 'func_before')
    )
    
    test_dset = AugmentedParquetDataset(
        data_config['parquet_test_path'],
        train_config['transformers_model_name'],
        data_config['max_seq_len'],
        augmenter=None,
        label_map=label_map,
        mode='test',
        cwe_column=data_config.get('cwe_column', 'CWE ID'),
        code_column=data_config.get('code_column', 'func_before')
    )
    
    num_classes = train_dset.num_classes
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    
    # DataLoader
    num_workers = 0 if os.name == 'nt' else 4
    train_loader = DataLoader(train_dset, batch_size=train_config['batch_size'], 
                              shuffle=True, pin_memory=True, num_workers=num_workers)
    val_loader = DataLoader(val_dset, batch_size=train_config['eval_batch_size'], num_workers=num_workers)
    test_loader = DataLoader(test_dset, batch_size=train_config['eval_batch_size'], num_workers=num_workers)
    
    # 创建学生模型
    model_type = train_config.get('model_type', 'auto')
    student = create_model(
        train_config['transformers_model_name'],
        num_classes=num_classes,
        model_type=model_type,
        output_hidden_states=True
    )
    
    # 从教师模型初始化
    load_checkpoint(student, teacher_path)
    student = student.to(device)
    
    # 创建教师模型 (用于知识蒸馏)
    teacher = None
    kd_loss_fn = None
    progressive = None
    
    if distill_config.get('enabled', False):
        teacher = create_model(
            train_config['transformers_model_name'],
            num_classes=num_classes,
            model_type=model_type,
            output_hidden_states=True
        )
        load_checkpoint(teacher, teacher_path)
        teacher = teacher.to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        
        kd_loss_fn = KnowledgeDistillationLoss(
            temperature=distill_config.get('temperature', 4.0),
            alpha=distill_config.get('alpha', 0.7),
            feature_weight=distill_config.get('feature_weight', 0.5),
            use_feature_distill=distill_config.get('use_feature_distill', True)
        )
        if distill_config.get('use_progressive', True):
            progressive = ProgressiveDistillation(warmup_epochs=distill_config.get('warmup_epochs', 3))
        logger.print(f'Knowledge Distillation enabled')
    
    logger.print(f'=== Student Training (Augmentation) ===')
    logger.print(f'Classes: {num_classes} | Train: {len(train_dset)} | Val: {len(val_dset)}')
    
    # 优化器
    max_steps = train_config['epoch_stop_patience'] * len(train_loader) * 2
    warmup_steps = max_steps // 10
    optimizer, scheduler = get_optimizer(student, train_config, max_steps, warmup_steps)
    
    # 训练
    best_f1 = 0.0
    best_model_path = os.path.join(ckpt_path, 'best_student_aug.pth')
    no_improve_count = 0
    all_labels = np.arange(num_classes)
    
    # 评估初始模型
    init_scores = evaluate(test_loader, student, device, all_labels)
    logger.print(f'Initial | Acc: {init_scores["accuracy"]*100:.2f}% | F1: {init_scores["f1"]:.4f}')
    
    pbar = tqdm(range(train_config['epoch_stop_patience'] * 2), desc='Training')
    
    for epoch in pbar:
        # 训练一个epoch
        train_loss = train_epoch_with_distill(
            train_loader, student, teacher, optimizer, scheduler,
            device, kd_loss_fn, progressive
        )
        
        # 验证
        if epoch >= 3:  # 前3个epoch跳过验证
            val_scores = evaluate(val_loader, student, device, all_labels)
            pbar.set_postfix({
                'loss': f'{train_loss:.4f}',
                'acc': f'{val_scores["accuracy"]*100:.1f}%',
                'f1': f'{val_scores["f1"]:.3f}'
            })
            
            if val_scores['f1'] > best_f1:
                best_f1 = val_scores['f1']
                no_improve_count = 0
                save_checkpoint(student, best_model_path)
                
                test_scores = evaluate(test_loader, student, device, all_labels)
                logger.print(f'Epoch {epoch+1} | Test Acc: {test_scores["accuracy"]*100:.2f}% | F1: {test_scores["f1"]:.4f} | Saved')
            else:
                no_improve_count += 1
            
            if no_improve_count >= train_config['epoch_stop_patience']:
                logger.print(f'Early stopped at epoch {epoch+1}')
                break
        else:
            pbar.set_postfix({'loss': f'{train_loss:.4f}'})
        
        # 更新渐进式蒸馏
        if progressive:
            progressive.step()
    
    pbar.close()
    
    # 最终评估
    if os.path.exists(best_model_path):
        load_checkpoint(student, best_model_path)
    
    final_scores = evaluate(test_loader, student, device, all_labels)
    logger.print(f'=== Final Results ===')
    logger.print(f'Acc: {final_scores["accuracy"]*100:.2f}% | F1: {final_scores["f1"]:.4f} | MCC: {final_scores["mcc"]:.4f}')
    
    return final_scores


def train_epoch_with_distill(loader, student, teacher, optimizer, scheduler, 
                             device, kd_loss_fn, progressive):
    """训练一个epoch"""
    student.train()
    total_loss = 0
    
    for batch in tqdm(loader, desc='Training', leave=False):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device).long()
        
        # 学生前向传播
        student_out = student(input_ids, attention_mask=attention_mask)
        student_logits = student_out['logits']
        student_features = student_out.get('hidden_state')
        
        # 计算损失
        if kd_loss_fn is not None and teacher is not None:
            # 知识蒸馏
            with torch.no_grad():
                teacher_out = teacher(input_ids, attention_mask=attention_mask)
                teacher_logits = teacher_out['logits']
                teacher_features = teacher_out.get('hidden_state')
            
            if progressive:
                kd_loss_fn.alpha = progressive.get_alpha()
            
            loss, _ = kd_loss_fn(student_logits, teacher_logits, labels,
                                 student_features, teacher_features)
        else:
            # 普通交叉熵
            loss = F.cross_entropy(student_logits, labels)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)


def evaluate(loader, model, device, all_labels):
    """评估模型"""
    model.eval()
    logits_list, targets_list = [], []
    
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            label = batch['label'].to(device).long()
            
            output = model(input_ids, attention_mask=attention_mask)
            logits = output['logits']
            
            logits_list.append(logits.cpu())
            targets_list.append(label.cpu())
    
    logits_all = torch.cat(logits_list).numpy()
    targets_all = torch.cat(targets_list).numpy()
    preds_all = logits_all.argmax(1)
    
    return {
        'accuracy': (preds_all == targets_all).mean(),
        'precision': precision_score(targets_all, preds_all, average='macro', zero_division=0),
        'recall': recall_score(targets_all, preds_all, average='macro', zero_division=0),
        'f1': f1_score(targets_all, preds_all, average='macro', zero_division=0),
        'mcc': matthews_corrcoef(targets_all, preds_all) if len(np.unique(targets_all)) > 1 else 0,
    }


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(model, path):
    torch.save(model.state_dict() if not isinstance(model, nn.DataParallel) else model.module.state_dict(), path)


def load_checkpoint(model, path):
    state_dict = torch.load(path, map_location='cpu')
    if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(state_dict)
    else:
        model.load_state_dict(state_dict)


def get_optimizer(model, config, max_steps, warmup_steps):
    no_decay = ['bias', 'LayerNorm.weight', 'layer_norm.weight']
    optimizer = optim.AdamW([
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         'weight_decay': config['weight_decay'], 'lr': config['bert_lr']},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         'weight_decay': 0.0, 'lr': config['bert_lr']},
    ], eps=1e-8)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=max_steps)
    return optimizer, scheduler
