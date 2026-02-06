"""
统一模型接口 - 支持 CodeBERT (RoBERTa)、CodeT5 和 CodeT5+

CodeBERT: Encoder-only 模型，使用 [CLS] token 进行分类
CodeT5: Encoder-Decoder 模型，使用 encoder 输出进行分类
CodeT5+: 改进的 Encoder-Decoder 模型，支持多种尺寸 (220M, 770M, 2B, 6B, 16B)
"""
import torch
import torch.nn as nn
from transformers import (
    RobertaConfig, RobertaModel,
    T5Config, T5EncoderModel,
    AutoConfig, AutoModel, AutoTokenizer
)


def create_model(model_name_or_path, num_classes, model_type='auto', **kwargs):
    """
    统一的模型创建接口
    
    Args:
        model_name_or_path: 模型路径或名称
        num_classes: 分类类别数
        model_type: 模型类型 ('auto', 'codebert', 'codet5', 'codet5p', 'unixcoder')
        **kwargs: 其他参数
    
    Returns:
        model: 分类模型
    """
    # 自动检测模型类型
    if model_type == 'auto':
        model_type = detect_model_type(model_name_or_path)
    
    print(f'[INFO] Creating model: {model_type}')
    
    if model_type in ['codebert', 'roberta', 'unixcoder']:
        return CodeBERTClassifier(model_name_or_path, num_classes, **kwargs)
    elif model_type in ['codet5', 't5']:
        return CodeT5Classifier(model_name_or_path, num_classes, **kwargs)
    elif model_type in ['codet5p', 'codet5-plus', 'codet5+']:
        return CodeT5PlusClassifier(model_name_or_path, num_classes, **kwargs)
    else:
        # 默认使用 AutoModel
        return AutoClassifier(model_name_or_path, num_classes, **kwargs)


def detect_model_type(model_name_or_path):
    """根据模型名称/路径自动检测模型类型"""
    name_lower = model_name_or_path.lower()
    
    # CodeT5+ 检测 (必须在 CodeT5 之前，因为名称包含 codet5)
    if 'codet5p' in name_lower or 'codet5-plus' in name_lower or 'codet5+' in name_lower:
        return 'codet5p'
    elif 'codet5' in name_lower or 't5' in name_lower:
        return 'codet5'
    elif 'codebert' in name_lower or 'roberta' in name_lower or 'unixcoder' in name_lower:
        return 'codebert'
    else:
        # 尝试从config检测
        try:
            config = AutoConfig.from_pretrained(model_name_or_path)
            model_type_str = getattr(config, 'model_type', '').lower()
            if 'codet5p' in model_type_str:
                return 'codet5p'
            elif 't5' in model_type_str:
                return 'codet5'
            elif 'roberta' in model_type_str:
                return 'codebert'
        except:
            pass
        return 'codebert'  # 默认


class CodeBERTClassifier(nn.Module):
    """
    CodeBERT/RoBERTa/UniXcoder 分类模型
    使用 [CLS] token 的表示进行分类
    """
    
    def __init__(self, model_name_or_path, num_classes, fc_dropout=0.5, 
                 hidden_dropout_prob=0.3, output_hidden_states=True, **kwargs):
        super().__init__()
        
        self.num_classes = num_classes
        self.output_hidden_states = output_hidden_states
        
        # 加载配置和模型
        self.config = RobertaConfig.from_pretrained(model_name_or_path)
        self.config.hidden_dropout_prob = hidden_dropout_prob
        self.config.num_labels = num_classes
        
        self.encoder = RobertaModel.from_pretrained(model_name_or_path, config=self.config)
        self.hidden_size = self.config.hidden_size  # 768
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Dropout(fc_dropout),
            nn.Linear(self.hidden_size, num_classes)
        )
        
        # 用于提取特征的层
        self.feature_layer = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh()
        )
    
    def forward(self, input_ids, attention_mask=None, token_type_ids=None, **kwargs):
        # Encoder 前向传播
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True
        )
        
        # 取 [CLS] token (第一个 token)
        sequence_output = outputs.last_hidden_state
        cls_output = sequence_output[:, 0, :]  # (batch, hidden_size)
        
        # 特征提取
        hidden_state = self.feature_layer(cls_output)
        
        # 分类
        logits = self.classifier(cls_output)
        
        result = {'logits': logits}
        
        if self.output_hidden_states:
            result['hidden_state'] = hidden_state
        
        if hasattr(outputs, 'attentions') and outputs.attentions is not None:
            result['attention'] = outputs.attentions
        
        return result


class CodeT5Classifier(nn.Module):
    """
    CodeT5 分类模型
    
    CodeT5 是 Encoder-Decoder 架构，这里只使用 Encoder 部分
    使用 encoder 输出的平均池化进行分类
    """
    
    def __init__(self, model_name_or_path, num_classes, fc_dropout=0.5,
                 hidden_dropout_prob=0.3, output_hidden_states=True, 
                 pooling='mean', **kwargs):
        """
        Args:
            pooling: 池化方式 ('mean', 'cls', 'max')
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.output_hidden_states = output_hidden_states
        self.pooling = pooling
        
        # 加载 T5 Encoder
        self.config = T5Config.from_pretrained(model_name_or_path)
        self.config.dropout_rate = hidden_dropout_prob
        
        # 使用 T5EncoderModel (只有 encoder 部分)
        self.encoder = T5EncoderModel.from_pretrained(model_name_or_path, config=self.config)
        self.hidden_size = self.config.d_model  # 768 for codet5-base
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Dropout(fc_dropout),
            nn.Linear(self.hidden_size, num_classes)
        )
        
        # 用于提取特征的层
        self.feature_layer = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh()
        )
    
    def forward(self, input_ids, attention_mask=None, **kwargs):
        # Encoder 前向传播
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True
        )
        
        # 获取 encoder 输出
        sequence_output = outputs.last_hidden_state  # (batch, seq_len, hidden_size)
        
        # 池化
        if self.pooling == 'cls':
            # 使用第一个 token
            pooled_output = sequence_output[:, 0, :]
        elif self.pooling == 'max':
            # 最大池化
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).expand(sequence_output.size()).float()
                sequence_output = sequence_output * mask
                sequence_output[mask == 0] = -1e9
            pooled_output = torch.max(sequence_output, dim=1)[0]
        else:  # mean
            # 平均池化 (考虑 attention_mask)
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).expand(sequence_output.size()).float()
                sum_output = torch.sum(sequence_output * mask, dim=1)
                sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
                pooled_output = sum_output / sum_mask
            else:
                pooled_output = torch.mean(sequence_output, dim=1)
        
        # 特征提取
        hidden_state = self.feature_layer(pooled_output)
        
        # 分类
        logits = self.classifier(pooled_output)
        
        result = {'logits': logits}
        
        if self.output_hidden_states:
            result['hidden_state'] = hidden_state
        
        if hasattr(outputs, 'attentions') and outputs.attentions is not None:
            result['attention'] = outputs.attentions
        
        return result


class CodeT5PlusClassifier(nn.Module):
    """
    CodeT5+ 分类模型
    
    CodeT5+ 是 Salesforce 发布的改进版本，支持多种尺寸:
    - Salesforce/codet5p-220m
    - Salesforce/codet5p-770m
    - Salesforce/codet5p-2b
    - Salesforce/codet5p-6b
    - Salesforce/codet5p-16b
    
    CodeT5+ 使用不同的架构，需要通过 AutoModel 加载
    """
    
    def __init__(self, model_name_or_path, num_classes, fc_dropout=0.5,
                 hidden_dropout_prob=0.3, output_hidden_states=True, 
                 pooling='mean', trust_remote_code=True, **kwargs):
        """
        Args:
            pooling: 池化方式 ('mean', 'cls', 'max')
            trust_remote_code: 是否信任远程代码 (CodeT5+ 需要)
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.output_hidden_states = output_hidden_states
        self.pooling = pooling
        
        # 加载 CodeT5+ 模型配置
        self.config = AutoConfig.from_pretrained(
            model_name_or_path, 
            trust_remote_code=trust_remote_code
        )
        
        # CodeT5+ 使用 AutoModel 加载，获取 encoder 部分
        # 对于分类任务，我们只需要 encoder
        self.encoder = AutoModel.from_pretrained(
            model_name_or_path,
            config=self.config,
            trust_remote_code=trust_remote_code
        )
        
        # 获取 hidden_size
        if hasattr(self.config, 'hidden_size'):
            self.hidden_size = self.config.hidden_size
        elif hasattr(self.config, 'd_model'):
            self.hidden_size = self.config.d_model
        elif hasattr(self.config, 'embed_dim'):
            self.hidden_size = self.config.embed_dim
        else:
            self.hidden_size = 768  # 默认值
        
        print(f'[INFO] CodeT5+ hidden_size: {self.hidden_size}')
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Dropout(fc_dropout),
            nn.Linear(self.hidden_size, num_classes)
        )
        
        # 用于提取特征的层
        self.feature_layer = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh()
        )
    
    def forward(self, input_ids, attention_mask=None, **kwargs):
        # CodeT5+ 前向传播
        # 尝试获取 encoder 输出
        if hasattr(self.encoder, 'encoder'):
            # 如果是完整的 encoder-decoder 模型，只使用 encoder
            outputs = self.encoder.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                return_dict=True
            )
            sequence_output = outputs.last_hidden_state
        else:
            # 直接使用模型
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                return_dict=True
            )
            # 获取输出
            if hasattr(outputs, 'last_hidden_state'):
                sequence_output = outputs.last_hidden_state
            elif hasattr(outputs, 'encoder_last_hidden_state'):
                sequence_output = outputs.encoder_last_hidden_state
            else:
                sequence_output = outputs[0]
        
        # 池化
        if self.pooling == 'cls':
            pooled_output = sequence_output[:, 0, :]
        elif self.pooling == 'max':
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).expand(sequence_output.size()).float()
                sequence_output = sequence_output * mask
                sequence_output[mask == 0] = -1e9
            pooled_output = torch.max(sequence_output, dim=1)[0]
        else:  # mean
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).expand(sequence_output.size()).float()
                sum_output = torch.sum(sequence_output * mask, dim=1)
                sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
                pooled_output = sum_output / sum_mask
            else:
                pooled_output = torch.mean(sequence_output, dim=1)
        
        # 特征提取
        hidden_state = self.feature_layer(pooled_output)
        
        # 分类
        logits = self.classifier(pooled_output)
        
        result = {'logits': logits}
        
        if self.output_hidden_states:
            result['hidden_state'] = hidden_state
        
        if hasattr(outputs, 'attentions') and outputs.attentions is not None:
            result['attention'] = outputs.attentions
        
        return result


class AutoClassifier(nn.Module):
    """
    通用分类模型 - 使用 AutoModel 自动加载
    """
    
    def __init__(self, model_name_or_path, num_classes, fc_dropout=0.5,
                 output_hidden_states=True, **kwargs):
        super().__init__()
        
        self.num_classes = num_classes
        self.output_hidden_states = output_hidden_states
        
        # 自动加载模型
        self.config = AutoConfig.from_pretrained(model_name_or_path)
        self.encoder = AutoModel.from_pretrained(model_name_or_path, config=self.config)
        
        # 获取 hidden_size
        if hasattr(self.config, 'hidden_size'):
            self.hidden_size = self.config.hidden_size
        elif hasattr(self.config, 'd_model'):
            self.hidden_size = self.config.d_model
        else:
            self.hidden_size = 768
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh(),
            nn.Dropout(fc_dropout),
            nn.Linear(self.hidden_size, num_classes)
        )
        
        self.feature_layer = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Tanh()
        )
    
    def forward(self, input_ids, attention_mask=None, **kwargs):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        
        # 获取输出
        if hasattr(outputs, 'last_hidden_state'):
            sequence_output = outputs.last_hidden_state
        else:
            sequence_output = outputs[0]
        
        # 使用第一个 token 或平均池化
        pooled_output = sequence_output[:, 0, :]
        
        hidden_state = self.feature_layer(pooled_output)
        logits = self.classifier(pooled_output)
        
        result = {'logits': logits}
        if self.output_hidden_states:
            result['hidden_state'] = hidden_state
        
        return result


# 保持向后兼容
class BaseModel(nn.Module):
    """向后兼容的 BaseModel 包装器"""
    
    def __init__(self, transformers_model_name, num_classes, fc_dropout=0.5,
                 attention_probs_dropout_prob=0.3, hidden_dropout_prob=0.3,
                 output_hidden_states=True, output_attentions=False, emb_dim=256,
                 model_type='auto', **kwargs):
        super().__init__()
        
        # 创建实际的模型
        self.model = create_model(
            transformers_model_name,
            num_classes,
            model_type=model_type,
            fc_dropout=fc_dropout,
            hidden_dropout_prob=hidden_dropout_prob,
            output_hidden_states=output_hidden_states
        )
        
        # 暴露 encoder 属性以兼容旧代码
        self.encoder = self.model
    
    def forward(self, input_ids, token_type_ids=None, attention_mask=None, **kwargs):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)


if __name__ == '__main__':
    # 测试 CodeBERT
    print("Testing CodeBERT...")
    model = create_model('microsoft/codebert-base', num_classes=10, model_type='codebert')
    print(f"Model type: {type(model)}")
    
    # 测试 CodeT5
    print("\nTesting CodeT5...")
    model = create_model('Salesforce/codet5-base', num_classes=10, model_type='codet5')
    print(f"Model type: {type(model)}")
    
    # 测试 CodeT5+
    print("\nTesting CodeT5+...")
    model = create_model('Salesforce/codet5p-220m', num_classes=10, model_type='codet5p')
    print(f"Model type: {type(model)}")
