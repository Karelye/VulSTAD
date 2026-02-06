"""
代码数据增强模块 (Code Data Augmentation)

实现多种经典的代码数据增强方法:
1. Token级别增强: 随机删除、替换、插入
2. 语句级别增强: 语句交换、删除
3. 标识符增强: 变量名替换
4. 回译增强: 通过同义词替换
"""

import random
import re
import copy
from typing import List, Tuple, Optional


class CodeAugmenter:
    """
    代码数据增强器
    支持多种增强策略的组合使用
    """
    
    def __init__(self, 
                 token_delete_prob: float = 0.1,
                 token_replace_prob: float = 0.1,
                 token_insert_prob: float = 0.05,
                 statement_swap_prob: float = 0.1,
                 statement_delete_prob: float = 0.05,
                 identifier_replace_prob: float = 0.15,
                 random_seed: int = None):
        """
        Args:
            token_delete_prob: Token删除概率
            token_replace_prob: Token替换概率
            token_insert_prob: Token插入概率
            statement_swap_prob: 语句交换概率
            statement_delete_prob: 语句删除概率
            identifier_replace_prob: 标识符替换概率
            random_seed: 随机种子
        """
        self.token_delete_prob = token_delete_prob
        self.token_replace_prob = token_replace_prob
        self.token_insert_prob = token_insert_prob
        self.statement_swap_prob = statement_swap_prob
        self.statement_delete_prob = statement_delete_prob
        self.identifier_replace_prob = identifier_replace_prob
        
        if random_seed is not None:
            random.seed(random_seed)
        
        # C/C++ 关键字 (不应被替换)
        self.keywords = {
            'auto', 'break', 'case', 'char', 'const', 'continue', 'default',
            'do', 'double', 'else', 'enum', 'extern', 'float', 'for', 'goto',
            'if', 'int', 'long', 'register', 'return', 'short', 'signed',
            'sizeof', 'static', 'struct', 'switch', 'typedef', 'union',
            'unsigned', 'void', 'volatile', 'while', 'bool', 'true', 'false',
            'class', 'public', 'private', 'protected', 'virtual', 'override',
            'nullptr', 'new', 'delete', 'this', 'template', 'typename',
            'namespace', 'using', 'try', 'catch', 'throw', 'inline', 'explicit'
        }
        
        # 常见的占位符变量名
        self.placeholder_names = [
            'tmp', 'temp', 'var', 'val', 'data', 'buf', 'ptr', 'idx', 'cnt',
            'len', 'size', 'num', 'res', 'ret', 'result', 'value', 'item',
            'node', 'elem', 'obj', 'str', 'arr', 'list', 'vec', 'map'
        ]
        
        # 常见的噪声token
        self.noise_tokens = ['', ' ', '\t', '/**/']
    
    def augment(self, code: str, methods: List[str] = None) -> str:
        """
        对代码进行数据增强
        
        Args:
            code: 原始代码字符串
            methods: 要使用的增强方法列表，None表示使用所有方法
                    可选: ['token_delete', 'token_replace', 'token_insert',
                           'statement_swap', 'statement_delete', 'identifier_replace']
        
        Returns:
            增强后的代码字符串
        """
        if methods is None:
            methods = ['token_delete', 'token_replace', 'identifier_replace']
        
        augmented = code
        
        for method in methods:
            if method == 'token_delete':
                augmented = self.token_deletion(augmented)
            elif method == 'token_replace':
                augmented = self.token_replacement(augmented)
            elif method == 'token_insert':
                augmented = self.token_insertion(augmented)
            elif method == 'statement_swap':
                augmented = self.statement_swap(augmented)
            elif method == 'statement_delete':
                augmented = self.statement_deletion(augmented)
            elif method == 'identifier_replace':
                augmented = self.identifier_replacement(augmented)
        
        return augmented
    
    def token_deletion(self, code: str) -> str:
        """随机删除Token"""
        tokens = self._tokenize(code)
        if len(tokens) <= 5:  # 太短不删除
            return code
        
        new_tokens = []
        for token in tokens:
            if random.random() > self.token_delete_prob:
                new_tokens.append(token)
            # 保留关键字和重要符号
            elif token.lower() in self.keywords or token in '{}();':
                new_tokens.append(token)
        
        return self._detokenize(new_tokens)
    
    def token_replacement(self, code: str) -> str:
        """随机替换Token为同类型Token"""
        tokens = self._tokenize(code)
        new_tokens = []
        
        for token in tokens:
            if random.random() < self.token_replace_prob:
                replaced = self._get_replacement_token(token)
                new_tokens.append(replaced)
            else:
                new_tokens.append(token)
        
        return self._detokenize(new_tokens)
    
    def token_insertion(self, code: str) -> str:
        """随机插入噪声Token"""
        tokens = self._tokenize(code)
        new_tokens = []
        
        for token in tokens:
            new_tokens.append(token)
            if random.random() < self.token_insert_prob:
                noise = random.choice(self.noise_tokens)
                new_tokens.append(noise)
        
        return self._detokenize(new_tokens)
    
    def statement_swap(self, code: str) -> str:
        """随机交换相邻语句"""
        statements = self._split_statements(code)
        if len(statements) <= 2:
            return code
        
        new_statements = statements.copy()
        
        for i in range(len(new_statements) - 1):
            if random.random() < self.statement_swap_prob:
                # 只交换独立语句，不交换控制结构
                if self._is_swappable(new_statements[i]) and self._is_swappable(new_statements[i+1]):
                    new_statements[i], new_statements[i+1] = new_statements[i+1], new_statements[i]
        
        return '\n'.join(new_statements)
    
    def statement_deletion(self, code: str) -> str:
        """随机删除语句"""
        statements = self._split_statements(code)
        if len(statements) <= 3:  # 太短不删除
            return code
        
        new_statements = []
        for stmt in statements:
            if random.random() > self.statement_delete_prob:
                new_statements.append(stmt)
            # 保留重要语句
            elif any(kw in stmt for kw in ['return', 'if', 'for', 'while', '{', '}']):
                new_statements.append(stmt)
        
        return '\n'.join(new_statements)
    
    def identifier_replacement(self, code: str) -> str:
        """替换标识符名称"""
        # 找出所有标识符
        identifiers = self._extract_identifiers(code)
        if not identifiers:
            return code
        
        # 创建替换映射
        replacement_map = {}
        for ident in identifiers:
            if random.random() < self.identifier_replace_prob:
                new_name = self._generate_new_identifier(ident)
                replacement_map[ident] = new_name
        
        # 应用替换
        result = code
        for old_name, new_name in replacement_map.items():
            # 使用单词边界替换，避免部分匹配
            pattern = r'\b' + re.escape(old_name) + r'\b'
            result = re.sub(pattern, new_name, result)
        
        return result
    
    def _tokenize(self, code: str) -> List[str]:
        """简单的代码分词"""
        # 按空白和特殊字符分割
        pattern = r'(\s+|[{}()\[\];,.<>:=+\-*/&|!?@#$%^~])'
        tokens = re.split(pattern, code)
        return [t for t in tokens if t]
    
    def _detokenize(self, tokens: List[str]) -> str:
        """将token列表合并为代码"""
        return ''.join(tokens)
    
    def _split_statements(self, code: str) -> List[str]:
        """按语句分割代码"""
        # 简单按行分割
        lines = code.split('\n')
        return [line for line in lines if line.strip()]
    
    def _is_swappable(self, statement: str) -> bool:
        """判断语句是否可以交换"""
        stmt = statement.strip()
        # 不交换控制结构、函数定义等
        non_swappable = ['if', 'else', 'for', 'while', 'switch', 'case', 
                         'return', '{', '}', '#', '//']
        return not any(stmt.startswith(kw) for kw in non_swappable)
    
    def _extract_identifiers(self, code: str) -> List[str]:
        """提取代码中的标识符"""
        # 匹配标识符模式
        pattern = r'\b([a-zA-Z_][a-zA-Z0-9_]*)\b'
        matches = re.findall(pattern, code)
        
        # 过滤关键字和常见类型
        identifiers = []
        for m in matches:
            if m.lower() not in self.keywords and len(m) > 1:
                identifiers.append(m)
        
        return list(set(identifiers))
    
    def _get_replacement_token(self, token: str) -> str:
        """获取替换token"""
        # 数字替换为其他数字
        if token.isdigit():
            return str(random.randint(0, 100))
        # 标识符替换
        if re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', token):
            if token.lower() not in self.keywords:
                return random.choice(self.placeholder_names)
        return token
    
    def _generate_new_identifier(self, old_name: str) -> str:
        """生成新的标识符名称"""
        # 保持命名风格
        if old_name.isupper():
            # 全大写 -> 全大写
            base = random.choice(self.placeholder_names).upper()
        elif old_name[0].isupper():
            # 首字母大写 -> 首字母大写
            base = random.choice(self.placeholder_names).capitalize()
        else:
            base = random.choice(self.placeholder_names)
        
        # 添加随机后缀避免冲突
        suffix = random.randint(0, 99)
        return f"{base}_{suffix}"


class AugmentedDataset:
    """
    增强数据集包装器
    在训练时动态生成增强样本
    """
    
    def __init__(self, base_dataset, augmenter: CodeAugmenter = None,
                 augment_prob: float = 0.5, num_augments: int = 1):
        """
        Args:
            base_dataset: 原始数据集
            augmenter: 代码增强器
            augment_prob: 增强概率
            num_augments: 每个样本生成的增强数量
        """
        self.base_dataset = base_dataset
        self.augmenter = augmenter or CodeAugmenter()
        self.augment_prob = augment_prob
        self.num_augments = num_augments
    
    def __len__(self):
        return len(self.base_dataset) * (1 + self.num_augments)
    
    def __getitem__(self, idx):
        base_idx = idx % len(self.base_dataset)
        is_augmented = idx >= len(self.base_dataset)
        
        item = self.base_dataset[base_idx]
        
        if is_augmented and random.random() < self.augment_prob:
            # 需要对原始文本进行增强，但这里已经是tokenized的
            # 所以这个类主要用于预处理阶段
            pass
        
        return item


def augment_code_batch(codes: List[str], labels: List[int], 
                       augmenter: CodeAugmenter = None,
                       num_augments: int = 1) -> Tuple[List[str], List[int]]:
    """
    批量增强代码数据
    
    Args:
        codes: 代码列表
        labels: 标签列表
        augmenter: 增强器
        num_augments: 每个样本的增强数量
    
    Returns:
        augmented_codes: 增强后的代码列表 (包含原始数据)
        augmented_labels: 对应的标签列表
    """
    if augmenter is None:
        augmenter = CodeAugmenter()
    
    augmented_codes = list(codes)  # 保留原始数据
    augmented_labels = list(labels)
    
    for code, label in zip(codes, labels):
        for _ in range(num_augments):
            aug_code = augmenter.augment(code)
            augmented_codes.append(aug_code)
            augmented_labels.append(label)
    
    return augmented_codes, augmented_labels


# 预定义的增强策略
AUGMENTATION_STRATEGIES = {
    'light': {
        'token_delete_prob': 0.05,
        'token_replace_prob': 0.05,
        'identifier_replace_prob': 0.1,
    },
    'medium': {
        'token_delete_prob': 0.1,
        'token_replace_prob': 0.1,
        'identifier_replace_prob': 0.15,
    },
    'heavy': {
        'token_delete_prob': 0.15,
        'token_replace_prob': 0.15,
        'token_insert_prob': 0.05,
        'statement_swap_prob': 0.1,
        'identifier_replace_prob': 0.2,
    }
}


def create_augmenter(strategy: str = 'medium', **kwargs) -> CodeAugmenter:
    """
    根据策略创建增强器
    
    Args:
        strategy: 'light', 'medium', 'heavy'
        **kwargs: 覆盖默认参数
    
    Returns:
        CodeAugmenter实例
    """
    params = AUGMENTATION_STRATEGIES.get(strategy, AUGMENTATION_STRATEGIES['medium']).copy()
    params.update(kwargs)
    return CodeAugmenter(**params)


if __name__ == '__main__':
    # 测试代码
    test_code = '''
int calculate_sum(int* arr, int size) {
    int sum = 0;
    for (int i = 0; i < size; i++) {
        sum += arr[i];
    }
    return sum;
}
'''
    
    augmenter = create_augmenter('medium')
    
    print("Original code:")
    print(test_code)
    print("\n" + "="*50 + "\n")
    
    for i in range(3):
        augmented = augmenter.augment(test_code)
        print(f"Augmented version {i+1}:")
        print(augmented)
        print("\n" + "-"*50 + "\n")
