from typing import Optional
import torch
import torch.nn as nn
import math
from Auto_Config.base import AutoCfgModule
from Auto_Config.global_config_reader import global_cfg
from abc import ABC, abstractmethod
from OrangeLLM_Core.nn_unit.MLP.Linear import Linear
from OrangeLLM_Core.functional.activation.SoftMax import softmax
from OrangeLLM_Core.unit_test import test_correctness, test_efficiency, test_fitting

nn.MultiheadAttention

class SelfAttention_implement_base(ABC, nn.Module):
    @abstractmethod
    def __init__(self, 
                 num_hidden_dim: int, 
                 enable_qkv_proj_bias: bool = True,
                 device = None,
                 dtype = None) -> None:
        """初始化线性层，创建权重参数，并按需创建偏置参数。

        Args:
            num_hidden_dim: 隐藏层维度大小
            enable_qkv_proj_bias: QKV的投影矩阵是否带bias
            device: 参数所在设备。
            dtype: 参数数据类型。
        """
        super().__init__()

    @abstractmethod
    def forward(self, 
                h: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None,
                is_causal: bool = False) -> torch.Tensor:
        """运行SelfAttention运算

        Args:
            h: 输入张量，最后一维的大小应为 num_hidden_dim

        Returns:
            输出张量，最后一维的大小为 num_hidden_dim
        """
        pass


class SelfAttention_by_handcode(SelfAttention_implement_base):
    def __init__(self, 
                 num_hidden_dim: int, 
                 enable_qkv_proj_bias: bool = True,
                 device = None,
                 dtype = None) -> None:
        """初始化SelfAttention, 及各个子模块

        Args:
            num_hidden_dim: 隐藏层维度大小
            enable_qkv_proj_bias: QKV的投影矩阵是否带bias
            device: 参数所在设备。
            dtype: 参数数据类型。
        """
        superargs = locals()
        superargs = {k: v for k, v in superargs.items() if not k.startswith("__") and k != "self"}
        super().__init__(**superargs)

        data_kwargs = {"device": device, "dtype": dtype}
        self.num_hidden_dim = num_hidden_dim
        self.wq = Linear(num_in_features = self.num_hidden_dim, 
                         num_out_features = self.num_hidden_dim, 
                         enable_bias = enable_qkv_proj_bias, 
                         **data_kwargs)
        self.wk = Linear(num_in_features = self.num_hidden_dim, 
                         num_out_features = self.num_hidden_dim, 
                         enable_bias = enable_qkv_proj_bias, 
                         **data_kwargs)
        self.wv = Linear(num_in_features = self.num_hidden_dim, 
                         num_out_features = self.num_hidden_dim, 
                         enable_bias = enable_qkv_proj_bias, 
                         **data_kwargs)

        # self.init_weights()

    def init_weights(self):
        pass

    def forward(self, 
                h: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None,
                is_causal: bool = False) -> torch.Tensor:
        """运行SelfAttention运算

        Args:
            h: 输入张量，最后一维的大小应为 num_hidden_dim

        Returns:
            输出张量，最后一维的大小为 num_hidden_dim
        """
        q = self.wq(h)
        k = self.wk(h)
        v = self.wv(h)

        scores = q @ k.mT
        scores = scores / math.sqrt(self.num_hidden_dim)
        scores = softmax(scores, dim = -1)
        output = scores @ v

        return output

class SelfAttention_by_pytorch(SelfAttention_implement_base):
    def __init__(
        self,
        num_hidden_dim: int,
        enable_qkv_proj_bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        """初始化SelfAttention, 及各个子模块

        Args:
            num_hidden_dim: 隐藏层维度大小
            enable_qkv_proj_bias: QKV的投影矩阵是否带bias
            device: 参数所在设备。
            dtype: 参数数据类型。
        """
        superargs = locals()
        superargs = {k: v for k, v in superargs.items() if not k.startswith("__") and k != "self"}
        super().__init__(**superargs)

        data_kwargs = {"device": device, "dtype": dtype}
        self.actual_client = nn.MultiheadAttention(embed_dim=num_hidden_dim,
                                                   num_heads=1,
                                                   dropout=0.0,
                                                   bias=enable_qkv_proj_bias,
                                                   batch_first=True,
                                                   **data_kwargs)

    def forward(self,
                h: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None,
                is_causal: bool = False) -> torch.Tensor:
        """运行 SelfAttention 运算。

        Args:
            h: 输入张量，形状应为 (batch, seq_len, num_hidden_dim)
            key_padding_mask: 形状为 (batch, seq_len) 的布尔掩码，True 表示该位置为 padding，需要被忽略
            is_causal: 是否使用因果掩码，防止关注未来位置

        Returns:
            输出张量，形状为 (batch, seq_len, num_hidden_dim)
        """
        # self-attention：query、key、value 都来自同一个输入 h
        attn_output, _ = self.mha(query=h,
                                  key=h,
                                  value=h,
                                  key_padding_mask=key_padding_mask,
                                  need_weights=False,
                                  is_causal=False)
        return attn_output

class SelfAttention(AutoCfgModule, SelfAttention_implement_base):
    # 显式绑定：该模块的版本由全局配置控制，或者在特别指定
    current_implement_id = global_cfg["implement_version"]
    
    implement_register = {
        "basic_by_handcode": SelfAttention_by_handcode,
        # "standard_pytorch": Linear_pytorch
    }

if __name__ == "__main__":
    """
    单元测试: 计算正确性验证 及 计算效率对比
    """
    weight_mapping = {"weight": "weight", "bias": "bias"}
    test_models = {"baseline": SelfAttention_by_pytorch,
                   "candidates": [SelfAttention_by_handcode]}
    ########################################################################################
    print("\n计算正确性测试")

    test_hidden_dim = 4
    test_sequence_len = 8 
    test_batch_size = 2
    test_dtype = torch.float32
    test_input_x = torch.randn(test_batch_size, test_sequence_len, test_hidden_dim, dtype=test_dtype)

    model_hyperparams = {"num_hidden_dim": test_hidden_dim, "enable_qkv_proj_bias": True}
    weight_mapping = {"weight": "weight", "bias": "bias"}
    test_input = {'h': test_input_x}
    test_result= test_correctness(test_models["baseline"], 
                     test_models["candidates"],
                     model_hyperparams,
                     weight_mapping,
                     test_input,
                     {})
    
    baseline_name =  test_models["baseline"].__name__
    baseline_out = test_result[baseline_name]
    print(f"基准模型: {baseline_name} 输出形状: {baseline_out.shape}, 数值:\n {baseline_out.data}\n")
    for candidate_model in test_models["candidates"]:
        candidate_name =  candidate_model.__name__
        candidate_out = test_result[candidate_name]
        print(f"测试模型: {candidate_name} 输出形状: {candidate_out.shape}, 数值:\n {candidate_out.data}\n")