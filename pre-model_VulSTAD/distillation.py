"""
知识蒸馏模块 (Knowledge Distillation)

实现三种蒸馏方式:
1. 软标签蒸馏 - 学习教师的软化概率分布
2. 特征蒸馏 - 学习教师的中间层特征表示
3. 注意力蒸馏 - 学习教师的注意力分布
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class KnowledgeDistillationLoss(nn.Module):
    """
    知识蒸馏损失函数
    
    L_total = alpha * L_soft + (1-alpha) * L_hard + beta * L_feature
    
    其中:
    - L_soft: 软标签蒸馏损失 (KL散度)
    - L_hard: 硬标签交叉熵损失
    - L_feature: 特征蒸馏损失
    """
    
    def __init__(self, temperature=4.0, alpha=0.7, feature_weight=0.5,
                 feature_loss_type='mse', use_feature_distill=True):
        """
        Args:
            temperature: 蒸馏温度，越大分布越平滑
            alpha: 软标签损失权重
            feature_weight: 特征蒸馏损失权重
            feature_loss_type: 特征损失类型 ('mse', 'cosine')
            use_feature_distill: 是否使用特征蒸馏
        """
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.feature_weight = feature_weight
        self.feature_loss_type = feature_loss_type
        self.use_feature_distill = use_feature_distill
    
    def soft_label_loss(self, student_logits, teacher_logits):
        """
        软标签蒸馏损失
        使用KL散度衡量学生和教师软化分布的差异
        """
        # 软化概率分布
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        
        # KL散度损失 (乘以T^2是为了保持梯度量级)
        loss = F.kl_div(student_soft, teacher_soft, reduction='batchmean')
        loss = loss * (self.temperature ** 2)
        
        return loss
    
    def hard_label_loss(self, student_logits, labels):
        """硬标签交叉熵损失"""
        return F.cross_entropy(student_logits, labels)
    
    def feature_loss(self, student_features, teacher_features):
        """
        特征蒸馏损失
        让学生的中间特征接近教师的特征
        """
        if self.feature_loss_type == 'mse':
            # MSE损失
            loss = F.mse_loss(student_features, teacher_features)
        elif self.feature_loss_type == 'cosine':
            # 余弦相似度损失
            loss = 1 - F.cosine_similarity(student_features, teacher_features, dim=1).mean()
        else:
            loss = F.mse_loss(student_features, teacher_features)
        
        return loss
    
    def forward(self, student_logits, teacher_logits, labels,
                student_features=None, teacher_features=None):
        """
        计算总蒸馏损失
        
        Args:
            student_logits: 学生模型输出logits
            teacher_logits: 教师模型输出logits
            labels: 真实标签 (或伪标签)
            student_features: 学生模型中间特征 (可选)
            teacher_features: 教师模型中间特征 (可选)
        
        Returns:
            total_loss: 总损失
            loss_dict: 各项损失的字典
        """
        # 软标签损失
        soft_loss = self.soft_label_loss(student_logits, teacher_logits)
        
        # 硬标签损失
        hard_loss = self.hard_label_loss(student_logits, labels)
        
        # 组合损失
        total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        
        loss_dict = {
            'soft_loss': soft_loss.item(),
            'hard_loss': hard_loss.item(),
        }
        
        # 特征蒸馏损失
        if self.use_feature_distill and student_features is not None and teacher_features is not None:
            feat_loss = self.feature_loss(student_features, teacher_features)
            total_loss = total_loss + self.feature_weight * feat_loss
            loss_dict['feature_loss'] = feat_loss.item()
        
        loss_dict['total_loss'] = total_loss.item()
        
        return total_loss, loss_dict


class AttentionDistillationLoss(nn.Module):
    """
    注意力蒸馏损失
    让学生学习教师的注意力分布模式
    """
    
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, student_attention, teacher_attention):
        """
        Args:
            student_attention: 学生注意力 (batch, heads, seq, seq)
            teacher_attention: 教师注意力 (batch, heads, seq, seq)
        """
        # 对注意力进行软化
        student_att = student_attention / self.temperature
        teacher_att = teacher_attention / self.temperature
        
        # 计算KL散度
        student_att = F.log_softmax(student_att, dim=-1)
        teacher_att = F.softmax(teacher_att, dim=-1)
        
        loss = F.kl_div(student_att, teacher_att, reduction='batchmean')
        
        return loss


class ProgressiveDistillation:
    """
    渐进式蒸馏
    在训练初期降低蒸馏权重，让学生先学习基础知识
    随着训练进行逐渐增加蒸馏权重
    """
    
    def __init__(self, warmup_epochs=3, initial_alpha=0.3, final_alpha=0.7):
        """
        Args:
            warmup_epochs: 预热epoch数
            initial_alpha: 初始蒸馏权重
            final_alpha: 最终蒸馏权重
        """
        self.warmup_epochs = warmup_epochs
        self.initial_alpha = initial_alpha
        self.final_alpha = final_alpha
        self.current_epoch = 0
    
    def step(self):
        """更新epoch计数"""
        self.current_epoch += 1
    
    def get_alpha(self):
        """获取当前蒸馏权重"""
        if self.current_epoch >= self.warmup_epochs:
            return self.final_alpha
        
        # 线性增加
        progress = self.current_epoch / self.warmup_epochs
        alpha = self.initial_alpha + progress * (self.final_alpha - self.initial_alpha)
        return alpha


class DistillationTrainer:
    """
    蒸馏训练器
    封装完整的知识蒸馏训练流程
    """
    
    def __init__(self, student_model, teacher_model, config, device):
        """
        Args:
            student_model: 学生模型
            teacher_model: 教师模型 (冻结参数)
            config: 蒸馏配置
            device: 设备
        """
        self.student = student_model
        self.teacher = teacher_model
        self.device = device
        
        # 冻结教师模型
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()
        
        # 解析配置
        distill_config = config.get('distillation', {})
        self.temperature = distill_config.get('temperature', 4.0)
        self.alpha = distill_config.get('alpha', 0.7)
        self.feature_weight = distill_config.get('feature_weight', 0.5)
        self.use_feature_distill = distill_config.get('use_feature_distill', True)
        self.use_attention_distill = distill_config.get('use_attention_distill', False)
        self.use_progressive = distill_config.get('use_progressive', True)
        
        # 初始化损失函数
        self.kd_loss = KnowledgeDistillationLoss(
            temperature=self.temperature,
            alpha=self.alpha,
            feature_weight=self.feature_weight,
            use_feature_distill=self.use_feature_distill
        )
        
        if self.use_attention_distill:
            self.att_loss = AttentionDistillationLoss()
            self.attention_weight = distill_config.get('attention_weight', 0.1)
        
        # 渐进式蒸馏
        if self.use_progressive:
            warmup = distill_config.get('warmup_epochs', 3)
            self.progressive = ProgressiveDistillation(
                warmup_epochs=warmup,
                initial_alpha=0.3,
                final_alpha=self.alpha
            )
        else:
            self.progressive = None
    
    def train_step(self, batch, optimizer):
        """
        单步蒸馏训练
        
        Args:
            batch: 数据批次
            optimizer: 优化器
        
        Returns:
            loss_dict: 损失字典
        """
        self.student.train()
        
        # 准备输入
        input_ids = batch['input_ids'].to(self.device)
        attention_mask = batch['attention_mask'].to(self.device)
        labels = batch.get('label', batch.get('pseudo_label')).to(self.device).long()
        
        # 教师前向传播 (不计算梯度)
        with torch.no_grad():
            teacher_output = self.teacher(input_ids, attention_mask=attention_mask)
            teacher_logits = teacher_output['logits']
            teacher_features = teacher_output.get('hidden_state')
            teacher_attention = teacher_output.get('attention')
        
        # 学生前向传播
        student_output = self.student(input_ids, attention_mask=attention_mask)
        student_logits = student_output['logits']
        student_features = student_output.get('hidden_state')
        student_attention = student_output.get('attention')
        
        # 更新蒸馏权重 (渐进式)
        if self.progressive is not None:
            current_alpha = self.progressive.get_alpha()
            self.kd_loss.alpha = current_alpha
        
        # 计算蒸馏损失
        total_loss, loss_dict = self.kd_loss(
            student_logits, teacher_logits, labels,
            student_features, teacher_features
        )
        
        # 注意力蒸馏损失
        if self.use_attention_distill and student_attention is not None and teacher_attention is not None:
            att_loss = self.att_loss(student_attention[-1], teacher_attention[-1])
            total_loss = total_loss + self.attention_weight * att_loss
            loss_dict['attention_loss'] = att_loss.item()
        
        # 反向传播
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), max_norm=1.0)
        optimizer.step()
        
        # 计算准确率
        with torch.no_grad():
            preds = student_logits.argmax(dim=1)
            acc = (preds == labels).float().mean().item()
            loss_dict['accuracy'] = acc
        
        return loss_dict
    
    def epoch_end(self):
        """epoch结束时调用"""
        if self.progressive is not None:
            self.progressive.step()


def create_distillation_loss(config):
    """
    根据配置创建蒸馏损失函数
    
    Args:
        config: 配置字典
    
    Returns:
        KnowledgeDistillationLoss实例
    """
    distill_config = config.get('distillation', {})
    
    if not distill_config.get('enabled', False):
        return None
    
    return KnowledgeDistillationLoss(
        temperature=distill_config.get('temperature', 4.0),
        alpha=distill_config.get('alpha', 0.7),
        feature_weight=distill_config.get('feature_weight', 0.5),
        feature_loss_type=distill_config.get('feature_loss_type', 'mse'),
        use_feature_distill=distill_config.get('use_feature_distill', True)
    )
