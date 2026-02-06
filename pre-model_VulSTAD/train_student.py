"""
学生模型训练脚本 (精简版 + 知识蒸馏)
"""
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
import itertools

from .dataset import TXTDataset, ParquetDataset
from .models import create_model, BaseModel
from .sampler import AugmentedDataSelector, IndicesSampler
from .distillation import KnowledgeDistillationLoss, ProgressiveDistillation
from stopper import EarlyStopping
from logger import TrainingLogger
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import precision_score, f1_score, recall_score, matthews_corrcoef, confusion_matrix


def train_student(ckpt_path, excel_path, teacher_path, config):
    """训练学生模型 (带知识蒸馏)"""
    train_config = config['train']
    data_config = config['data']
    loss_config = config['loss']
    sample_config = config['sampling']
    distill_config = config.get('distillation', {})
    
    set_random_seed(train_config['random_seed'])
    logger = TrainingLogger(dest_path=os.path.join(ckpt_path, 'student_log.txt'))
    
    # 加载教师模型的label_map (确保类别一致)
    import pickle
    teacher_dir = os.path.dirname(teacher_path)
    label_map_path = os.path.join(teacher_dir, 'label_map.pkl')
    if os.path.exists(label_map_path):
        with open(label_map_path, 'rb') as f:
            label_map = pickle.load(f)
        logger.print(f'Loaded label_map from teacher ({len(label_map)} classes)')
    else:
        label_map = None
        logger.print('Warning: No label_map found, will create new one')
    
    # 加载数据集 (使用教师的label_map)
    if data_config.get('use_parquet', False):
        train_dset = ParquetDataset(
            data_config['parquet_train_path'],
            train_config['transformers_model_name'],
            data_config['max_seq_len'],
            mode='train',
            label_map=label_map,
            cwe_column=data_config.get('cwe_column', 'CWE ID'),
            code_column=data_config.get('code_column', 'func_before')
        )
        label_map = train_dset.label_map  # 更新label_map
        val_dset = ParquetDataset(
            data_config['parquet_val_path'],
            train_config['transformers_model_name'],
            data_config['max_seq_len'],
            label_map=label_map,
            cwe_column=data_config.get('cwe_column', 'CWE ID'),
            code_column=data_config.get('code_column', 'func_before')
        )
        unlabeled_dset = ParquetDataset(
            data_config.get('parquet_unlabeled_path', data_config['parquet_train_path']),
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
    else:
        base_path = f'{data_config["ssl_data_path"]}/slice_{data_config["slice"]}/{data_config["label_rate"]}'
        train_dset = TXTDataset(f'{base_path}/train.txt', train_config['transformers_model_name'], data_config['max_seq_len'], mode='train')
        val_dset = TXTDataset(f'{base_path}/val.txt', train_config['transformers_model_name'], data_config['max_seq_len'])
        unlabeled_dset = TXTDataset(f'{base_path}/unsupervised.txt', train_config['transformers_model_name'], data_config['max_seq_len'])
        test_dset = TXTDataset(f'{base_path}/test.txt', train_config['transformers_model_name'], data_config['max_seq_len'])
    
    num_classes = train_dset.num_classes
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    
    # Windows上num_workers=0更稳定
    num_workers = 0 if os.name == 'nt' else 4
    train_loader = DataLoader(train_dset, batch_size=train_config['label_batch_size'], shuffle=True, pin_memory=True, num_workers=num_workers)
    val_loader = DataLoader(val_dset, batch_size=train_config['eval_batch_size'], num_workers=num_workers)
    test_loader = DataLoader(test_dset, batch_size=train_config['eval_batch_size'], num_workers=num_workers)
    
    # 支持多种模型类型
    model_type = train_config.get('model_type', 'auto')
    
    # 创建学生模型
    student = create_model(train_config['transformers_model_name'], num_classes=num_classes, model_type=model_type, output_hidden_states=True)
    load_checkpoint(student, teacher_path)
    student = student.to(device)
    
    # 创建教师模型 (冻结)
    teacher = create_model(train_config['transformers_model_name'], num_classes=num_classes, model_type=model_type, output_hidden_states=True)
    load_checkpoint(teacher, teacher_path)
    teacher = teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    
    # 知识蒸馏损失
    use_distill = distill_config.get('enabled', True)
    kd_loss_fn = None
    progressive = None
    
    if use_distill:
        kd_loss_fn = KnowledgeDistillationLoss(
            temperature=distill_config.get('temperature', 4.0),
            alpha=distill_config.get('alpha', 0.7),
            feature_weight=distill_config.get('feature_weight', 0.5),
            use_feature_distill=distill_config.get('use_feature_distill', True)
        )
        if distill_config.get('use_progressive', True):
            progressive = ProgressiveDistillation(warmup_epochs=distill_config.get('warmup_epochs', 3))
        logger.print(f'Knowledge Distillation: T={distill_config.get("temperature", 4.0)}, alpha={distill_config.get("alpha", 0.7)}')
    
    # 样本选择器
    sampler = AugmentedDataSelector(
        unlabeled_dset,
        num_augmented_data_rate=sample_config['sampling_rate'],
        eval_pool_size=sample_config['eval_pool_size'],
        eval_batch_size=train_config['eval_batch_size'],
        mc_dropout_iters=sample_config['mc_dropout_iters'],
        sampling_scheme=sample_config['sampling_scheme'],
        majority_votes=True
    )
    
    logger.print(f'=== Student Training ===')
    logger.print(f'Classes: {num_classes} | Labeled: {len(train_dset)} | Unlabeled: {len(unlabeled_dset)}')
    
    # 评估教师模型
    all_labels = np.arange(num_classes)
    teacher_scores = evaluate(test_loader, student, device, all_labels)
    logger.print(f'Teacher | Acc: {teacher_scores["accuracy"]*100:.2f}% | F1: {teacher_scores["f1"]:.4f}')
    
    # 保存教师指标
    save_metrics(excel_path, 'teacher', teacher_scores)
    
    # 自训练循环 - 简化版：只保存最佳学生模型
    best_model_path = os.path.join(ckpt_path, 'best_student.pth')
    best_f1 = 0.0
    best_acc = 0.0
    no_improve_count = 0
    
    ema_decay = loss_config.get('ema_decay', 0.999)
    use_ema = loss_config.get('use_ema', True)
    use_pseudo_label = sample_config.get('use_pseudo_label', True)
    
    for epoch in tqdm(range(1, train_config['self_train_max_epoch'] + 1), desc='Self-Training'):
        logger.print(f'\n--- Epoch {epoch} ---')
        
        # 选择伪标签样本
        if use_pseudo_label:
            result = sampler.select_samples(teacher)
            if result[0] is None or len(result[0]) == 0:
                logger.print('No samples selected, skipping.')
                continue
            
            selected_ids, pseudo_labels, conf_scores, y_var = result[0], result[1], result[2], result[3]
            logger.print(f'Selected: {len(selected_ids)} samples | Conf: {conf_scores.mean():.3f}')
            
            # 检查数据使用率
            if len(sampler.finished_ids) / len(unlabeled_dset) > 0.9:
                logger.print('90% data used, stopping.')
                break
            
            # 更新伪标签
            for idx, label, var in zip(selected_ids, pseudo_labels, y_var):
                unlabeled_dset.update_data(idx, {'pseudo_label': label, 'variance': var[label]})
            
            # 创建数据加载器
            unlabeled_loader = DataLoader(unlabeled_dset, batch_size=train_config['batch_size'], sampler=IndicesSampler(selected_ids, shuffle=True))
        else:
            # 不使用伪标签，直接使用有标签数据训练
            unlabeled_loader = None
            logger.print('Pseudo-label disabled, using labeled data only.')
        
        # 优化器
        max_steps = train_config['epoch_stop_patience'] * len(unlabeled_loader) * 3
        warmup_steps = max_steps // 5
        optimizer, scheduler = get_optimizer(student, train_config, max_steps, warmup_steps)
        
        # 加载当前最佳学生模型继续训练
        if os.path.exists(best_model_path):
            load_checkpoint(student, best_model_path)
        
        train_loader_inf = itertools.cycle(train_loader)
        epoch_best_f1 = 0.0
        no_improve_steps = 0
        
        for step in range(1, train_config['epoch_stop_patience'] * 2):
            # 训练一步
            train_loss = train_step_with_distill(
                unlabeled_loader, train_loader_inf, student, teacher,
                optimizer, scheduler, device, kd_loss_fn if use_distill else None,
                progressive, loss_config
            )
            
            # 验证
            val_scores = evaluate(val_loader, student, device, all_labels)
            
            # 简化保存逻辑：只保存F1最高的模型
            if val_scores['f1'] > epoch_best_f1:
                epoch_best_f1 = val_scores['f1']
                no_improve_steps = 0
                
                if val_scores['f1'] > best_f1:
                    best_f1 = val_scores['f1']
                    best_acc = val_scores['accuracy']
                    save_checkpoint(student, best_model_path)
                    
                    test_scores = evaluate(test_loader, student, device, all_labels)
                    logger.print(f'Step {step} | Acc: {test_scores["accuracy"]*100:.2f}% | F1: {test_scores["f1"]:.4f} | Saved')
                    save_metrics(excel_path, f'student-e{epoch}', test_scores)
            else:
                no_improve_steps += 1
            
            # Early stopping for this epoch
            if no_improve_steps >= train_config['epoch_stop_patience']:
                break
        
        # EMA更新教师
        if use_ema:
            update_ema(teacher, student, ema_decay)
        
        # 渐进式蒸馏更新
        if progressive:
            progressive.step()
        
        # 检查全局是否有提升
        if epoch_best_f1 <= best_f1 * 0.999:  # 无明显提升
            no_improve_count += 1
        else:
            no_improve_count = 0
        
        if no_improve_count >= train_config['self_train_patience']:
            logger.print('Self-training early stopped (no improvement).')
            break
    
    # 保存最终教师模型
    teacher_final_path = os.path.join(ckpt_path, 'final_teacher.pth')
    save_checkpoint(teacher, teacher_final_path)
    logger.print(f'Saved final teacher model.')
    
    # 最终评估
    logger.print(f'\n=== Final Results ===')
    
    # 评估最佳学生
    if os.path.exists(best_model_path):
        load_checkpoint(student, best_model_path)
        student_scores = evaluate(test_loader, student, device, all_labels)
        logger.print(f'Best Student | Acc: {student_scores["accuracy"]*100:.2f}% | F1: {student_scores["f1"]:.4f}')
    else:
        student_scores = teacher_scores
        logger.print(f'No student improvement, using teacher.')
    
    # 评估最终教师
    teacher_final_scores = evaluate(test_loader, teacher, device, all_labels)
    logger.print(f'Final Teacher | Acc: {teacher_final_scores["accuracy"]*100:.2f}% | F1: {teacher_final_scores["f1"]:.4f}')
    
    return {'student': student_scores, 'teacher': teacher_final_scores}


def train_step_with_distill(unlabeled_loader, labeled_loader, student, teacher, optimizer, scheduler, device, kd_loss_fn, progressive, config):
    """带知识蒸馏的训练步骤"""
    student.train()
    total_loss = 0
    
    for batch in tqdm(unlabeled_loader, desc='Training', leave=False):
        # 无标签数据
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        pseudo_labels = batch['pseudo_label'].to(device).long()
        
        # 有标签数据
        labeled_batch = next(labeled_loader)
        l_input_ids = labeled_batch['input_ids'].to(device)
        l_attention_mask = labeled_batch['attention_mask'].to(device)
        l_labels = labeled_batch['label'].to(device).long()
        
        # 学生前向传播
        student_out = student(input_ids, attention_mask=attention_mask)
        student_logits = student_out['logits']
        student_features = student_out.get('hidden_state')
        
        l_student_out = student(l_input_ids, attention_mask=l_attention_mask)
        l_student_logits = l_student_out['logits']
        
        # 教师前向传播 (无梯度)
        with torch.no_grad():
            teacher_out = teacher(input_ids, attention_mask=attention_mask)
            teacher_logits = teacher_out['logits']
            teacher_features = teacher_out.get('hidden_state')
        
        # 计算损失
        if kd_loss_fn is not None:
            # 更新蒸馏权重
            if progressive:
                kd_loss_fn.alpha = progressive.get_alpha()
            
            # 无标签数据: 知识蒸馏损失
            kd_loss, _ = kd_loss_fn(student_logits, teacher_logits, pseudo_labels, student_features, teacher_features)
            
            # 有标签数据: 交叉熵损失
            labeled_loss = F.cross_entropy(l_student_logits, l_labels)
            
            loss = kd_loss + labeled_loss
        else:
            # 无蒸馏: 直接交叉熵
            loss = F.cross_entropy(student_logits, pseudo_labels) + F.cross_entropy(l_student_logits, l_labels)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
    
    return total_loss / len(unlabeled_loader)


def evaluate(loader, model, device, all_labels):
    """评估模型"""
    model.eval()
    logits_list, targets_list = [], []
    total_loss = 0
    
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            label = batch['label'].to(device).long()
            
            output = model(input_ids, attention_mask=attention_mask)
            logits = output['logits']
            
            total_loss += F.cross_entropy(logits, label).item()
            logits_list.append(logits.cpu())
            targets_list.append(label.cpu())
    
    logits_all = torch.cat(logits_list).numpy()
    targets_all = torch.cat(targets_list).numpy()
    preds_all = logits_all.argmax(1)
    
    return {
        'class_loss': total_loss / len(loader),
        'accuracy': (preds_all == targets_all).mean(),
        'precision': precision_score(targets_all, preds_all, average='macro', zero_division=0),
        'recall': recall_score(targets_all, preds_all, average='macro', zero_division=0),
        'f1': f1_score(targets_all, preds_all, average='macro', zero_division=0),
        'mcc': matthews_corrcoef(targets_all, preds_all) if len(np.unique(targets_all)) > 1 else 0,
    }


def update_ema(teacher, student, decay=0.999):
    """EMA更新教师模型"""
    with torch.no_grad():
        for t_param, s_param in zip(teacher.parameters(), student.parameters()):
            t_param.data.mul_(decay).add_(s_param.data, alpha=1 - decay)


def save_metrics(excel_path, name, scores):
    """保存指标到Excel"""
    try:
        df = pd.read_excel(excel_path)
        new_row = pd.DataFrame([[name, scores.get('accuracy', 0), scores.get('precision', 0), scores.get('recall', 0), scores.get('f1', 0), scores.get('mcc', 0), 0, 0, 0, 0, 0, 0]], columns=df.columns)
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_excel(excel_path, index=False)
    except:
        pass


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
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], 'weight_decay': config['weight_decay'], 'lr': config['bert_lr']},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0, 'lr': config['bert_lr']},
    ], eps=1e-8)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=max_steps)
    return optimizer, scheduler
