from typing import Optional
import torch
import torch.nn as nn
import math
import random
from Auto_Config.base import AutoCfgModule
from Auto_Config.global_config_reader import global_cfg
from abc import ABC, abstractmethod
from OrangeLLM_Core.nn_unit.MLP.Linear import Linear
from OrangeLLM_Core.nn_unit.functional.activation.SoftMax import softmax
from OrangeLLM_Core.unit_test import test_correctness, test_efficiency, test_fitting


class SelfAttention_implement_base(ABC, nn.Module):
    @abstractmethod
    def __init__(self, 
                 num_hidden_dim: int, 
                 enable_qkv_proj_bias: bool = True,
                 device = None,
                 dtype = None) -> None:
        """SelfAttention模块基类。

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

        self.data_kwargs = {"device": device, "dtype": dtype}
        self.num_hidden_dim = num_hidden_dim
        self.wq = Linear(num_in_features = self.num_hidden_dim, 
                         num_out_features = self.num_hidden_dim, 
                         enable_bias = enable_qkv_proj_bias, 
                         **self.data_kwargs)
        self.wk = Linear(num_in_features = self.num_hidden_dim, 
                         num_out_features = self.num_hidden_dim, 
                         enable_bias = enable_qkv_proj_bias, 
                         **self.data_kwargs)
        self.wv = Linear(num_in_features = self.num_hidden_dim, 
                         num_out_features = self.num_hidden_dim, 
                         enable_bias = enable_qkv_proj_bias, 
                         **self.data_kwargs)

        # self.init_weights()

    def init_weights(self):
        pass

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
        batch_size, seq_len, _= h.shape
        
        q = self.wq(h)
        k = self.wk(h)
        v = self.wv(h)

        # if use_kv_cache:
        #     pass

        bool_mask = None
        if is_causal:
            causal_mask = torch.triu(torch.ones(batch_size, k.shape[-2], k.shape[-2], **self.data_kwargs), diagonal=1)
            causal_mask = (causal_mask == 1)
            bool_mask = causal_mask

        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.unsqueeze(1)
            bool_mask = torch.logical_or(causal_mask, key_padding_mask) if bool_mask is not None else key_padding_mask

        scores = q @ k.mT
        scores = scores / math.sqrt(self.num_hidden_dim)
        if bool_mask is not None:
            scores = scores.masked_fill(bool_mask[:, -seq_len:, :], float("-inf"))
        scores = softmax(scores, dim = -1)
        output = scores @ v

        return output

    
class SelfAttention_by_pytorch_kernal(SelfAttention_implement_base):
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

        self.data_kwargs = {"device": device, "dtype": dtype}
        self.num_hidden_dim = num_hidden_dim
        self.wq = Linear(num_in_features = self.num_hidden_dim, 
                         num_out_features = self.num_hidden_dim, 
                         enable_bias = enable_qkv_proj_bias, 
                         **self.data_kwargs)
        self.wk = Linear(num_in_features = self.num_hidden_dim, 
                         num_out_features = self.num_hidden_dim, 
                         enable_bias = enable_qkv_proj_bias, 
                         **self.data_kwargs)
        self.wv = Linear(num_in_features = self.num_hidden_dim, 
                         num_out_features = self.num_hidden_dim, 
                         enable_bias = enable_qkv_proj_bias, 
                         **self.data_kwargs)

        # self.init_weights()

    def init_weights(self):
        pass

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
        batch_size, seq_len, _= h.shape
        
        q = self.wq(h)
        k = self.wk(h)
        v = self.wv(h)

        # if use_kv_cache:
        #     pass

        bool_mask = None
        if is_causal:
            causal_mask = torch.triu(torch.ones(batch_size, k.shape[-2], k.shape[-2], **self.data_kwargs), diagonal=1)
            causal_mask = (causal_mask == 1)
            bool_mask = causal_mask

        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.unsqueeze(1)
            bool_mask = torch.logical_or(causal_mask, key_padding_mask) if bool_mask is not None else key_padding_mask

        bool_mask = torch.logical_not(bool_mask)
        output = torch.nn.functional.scaled_dot_product_attention(q, k, v, bool_mask)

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

        self.data_kwargs = {"device": device, "dtype": dtype}
        self.actual_client = nn.MultiheadAttention(embed_dim=num_hidden_dim,
                                                   num_heads=1,
                                                   dropout=0.0,
                                                   bias=enable_qkv_proj_bias,
                                                   batch_first=True,
                                                   **self.data_kwargs)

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
        attn_mask = None
        if is_causal:
            attn_mask = nn.Transformer.generate_square_subsequent_mask(h.shape[-2], **self.data_kwargs)
        attn_output, _ = self.actual_client(query=h,
                                            key=h,
                                            value=h,
                                            key_padding_mask=key_padding_mask,
                                            need_weights=False,
                                            attn_mask = attn_mask,
                                            is_causal=is_causal)
        return attn_output

class SelfAttention(AutoCfgModule, SelfAttention_implement_base):
    # 统一入口类，显式绑定具体底层实现：该模块的版本由全局配置控制，或者在此处特别指定
    current_implement_id = global_cfg["implement_version"]
    
    implement_register = {
        "basic_by_handcode": SelfAttention_by_handcode,
        "speedup_by_pytorch_kernal": SelfAttention_by_pytorch_kernal,
        "standard_pytorch": SelfAttention_by_pytorch
    }

if __name__ == "__main__":
    """
    单元测试: 计算正确性验证 及 计算效率对比
    """
    def weight_mapping(baseline, candidate):
        with torch.no_grad():
            # 1. 同步 Q/K/V 投影权重
            in_proj_weight = baseline.actual_client.in_proj_weight  # [3 * embed_dim, embed_dim]
            w_q, w_k, w_v = in_proj_weight.chunk(3, dim=0)

            candidate.wq.weight.copy_(w_q)
            candidate.wk.weight.copy_(w_k)
            candidate.wv.weight.copy_(w_v)

            # 2. 同步 Q/K/V 投影 bias
            if baseline.actual_client.in_proj_bias is not None:
                b_q, b_k, b_v = baseline.actual_client.in_proj_bias.chunk(3, dim=0)
                candidate.wq.bias.copy_(b_q)
                candidate.wk.bias.copy_(b_k)
                candidate.wv.bias.copy_(b_v)

            baseline.actual_client.out_proj.weight.copy_(torch.eye(baseline.actual_client.embed_dim, 
                                                                   device=baseline.actual_client.out_proj.weight.device,
                                                                   dtype=baseline.actual_client.out_proj.weight.dtype))
            if baseline.actual_client.out_proj.bias is not None:
                baseline.actual_client.out_proj.bias.zero_()

    
    test_models = {"baseline": SelfAttention_by_pytorch,
                   "candidates": [SelfAttention_by_pytorch_kernal, SelfAttention_by_handcode]}
    ########################################################################################
    print("\n计算正确性测试")

    test_hidden_dim = 4
    test_sequence_len = 8 
    test_batch_size = 2
    test_dtype = torch.float32
    test_input_x = torch.randn(test_batch_size, test_sequence_len, test_hidden_dim, dtype=test_dtype)
    test_padding_mask = torch.tensor([[False, False, False, False, False, False,  True,  True],  
                                      [False, False, False, False, False, False, False, False]])

    model_hyperparams = {"num_hidden_dim": test_hidden_dim, "enable_qkv_proj_bias": True}
    test_input = {'h': test_input_x}
    forward_params = {"is_causal": True, "key_padding_mask": test_padding_mask}
    test_result= test_correctness(test_models["baseline"], 
                                test_models["candidates"],
                                model_hyperparams,
                                weight_mapping,
                                test_input,
                                forward_params)
    
    baseline_name =  test_models["baseline"].__name__
    baseline_out = test_result[baseline_name]
    print(f"基准模型: {baseline_name} 输出形状: {baseline_out.shape}, 数值:\n {baseline_out.data}\n")
    for candidate_model in test_models["candidates"]:
        candidate_name =  candidate_model.__name__
        candidate_out = test_result[candidate_name]
        print(f"测试模型: {candidate_name} 输出形状: {candidate_out.shape}, 数值:\n {candidate_out.data}\n")
    ########################################################################################
    print("\n计算效率测试")

    test_hidden_dim = 1024
    test_sequence_len = 32 
    test_batch_size = 16
    test_dtype = torch.float32
    test_input_x = torch.randn(test_batch_size, test_sequence_len, test_hidden_dim, dtype=test_dtype)
    
    test_padding_mask = torch.zeros(test_batch_size, test_sequence_len, dtype=torch.bool)
    for i in range(test_batch_size):
        pad_len = random.randint(0, 6) 
        if pad_len > 0:
            test_padding_mask[i, -pad_len:] = True
    
    model_hyperparams = {"num_hidden_dim": test_hidden_dim, "enable_qkv_proj_bias": True, "device": "cpu"}
    test_input = {'h': test_input_x}
    forward_params = {"is_causal": True, "key_padding_mask": test_padding_mask}
    test_result = test_efficiency(test_models["baseline"], 
                                test_models["candidates"],
                                model_hyperparams,
                                weight_mapping,
                                test_input,
                                forward_params,
                                device="cpu")
    print("CPU计算:")
    baseline_name =  test_models["baseline"].__name__
    baseline_out = test_result[baseline_name]
    print(f"基准模型: {baseline_name} 耗时:{baseline_out:.8f} \n")
    for candidate_model in test_models["candidates"]:
        candidate_name =  candidate_model.__name__
        candidate_out = test_result[candidate_name]
        print(f"测试模型: {candidate_name} 耗时:{candidate_out:.8f} \n")

    model_hyperparams = {"num_hidden_dim": test_hidden_dim, "enable_qkv_proj_bias": True, "device": "cuda:0"}
    test_padding_mask = test_padding_mask.to(device="cuda")
    forward_params = {"is_causal": True, "key_padding_mask": test_padding_mask}
    test_result = test_efficiency(test_models["baseline"], 
                            test_models["candidates"],
                            model_hyperparams,
                            weight_mapping,
                            test_input,
                            forward_params,
                            device="cuda:0")
    print("GPU计算:")
    baseline_name =  test_models["baseline"].__name__
    baseline_out = test_result[baseline_name]
    print(f"基准模型: {baseline_name} 耗时:{baseline_out:.8f} \n")
    for candidate_model in test_models["candidates"]:
        candidate_name =  candidate_model.__name__
        candidate_out = test_result[candidate_name]
        print(f"测试模型: {candidate_name} 耗时:{candidate_out:.8f} \n")
    ########################################################################################
    # pytorch的MHA的机制和单头的机制不完全一致，计算图需要考虑W_O投影的存在，所以反向传播过程会有相当的差异
    print("\n拟合正确性测试") 

    test_hidden_dim = 1024
    test_sequence_len = 32 
    test_batch_size = 20   
    test_dtype = torch.float32

    # 构造padding mask
    test_padding_mask = torch.zeros(test_batch_size, test_sequence_len, dtype=torch.bool)
    for i in range(test_batch_size):
        pad_len = random.randint(0, 6) 
        if pad_len > 0:
            test_padding_mask[i, -pad_len:] = True

    # 构造并划分，训练数据的索引 和 测试数据的索引
    split = int(test_batch_size * 0.8)
    indices = torch.randperm(test_batch_size)
    train_idx, val_idx = indices[:split], indices[split:]

    # 区分训练用的padding mask和测试用的padding mask
    test_padding_mask_train = test_padding_mask[train_idx]
    test_padding_mask_val = test_padding_mask[val_idx]

    # 构造训练及测试数据
    teacher = SelfAttention_by_pytorch(num_hidden_dim=test_hidden_dim,
                                       enable_qkv_proj_bias=True).eval()
    test_X = torch.randn(test_batch_size, test_sequence_len, test_hidden_dim)
    with torch.no_grad():
        test_Y = teacher(test_X, test_padding_mask, True)

    # 划分训练数据和测试数据                                            
    test_X_train, test_y_train = test_X[train_idx], test_Y[train_idx]
    test_X_val, test_y_val = test_X[val_idx], test_Y[val_idx]

    model_hyperparams = {"num_hidden_dim": test_hidden_dim, "enable_qkv_proj_bias": True}
    test_X_train_input = {"h": test_X_train}
    test_y_train_input = {"target": test_y_train}
    test_X_val_input = {"h": test_X_val}
    train_forward_params = {"is_causal": True, "key_padding_mask": test_padding_mask_train}
    val_forward_params = {"is_causal": True, "key_padding_mask": test_padding_mask_val}
    test_result = test_fitting(test_models["baseline"], 
                            test_models["candidates"] ,
                            model_hyperparams,
                            test_X_train_input, test_y_train_input, test_X_val_input,
                            train_forward_params, val_forward_params,
                            nn.MSELoss(),
                            epochs = 10, lr = 1)

    print("\n验证集真实label:\n", test_y_val.T)
    baseline_name =  test_models["baseline"].__name__
    baseline_out = test_result[baseline_name]
    print("基准模型: {} 预测结果:\n {}\n评价指标:{}\n".format(baseline_name, baseline_out["predictions"].T, nn.MSELoss()(test_y_val, baseline_out["predictions"]).item()))
    for candidate_model in test_models["candidates"]:
        candidate_name =  candidate_model.__name__
        candidate_out = test_result[candidate_name]
        print("测试模型: {} 预测结果:\n {}\n评价指标:{}\n".format(candidate_name, candidate_out["predictions"].T, nn.MSELoss()(test_y_val, candidate_out["predictions"]).item()))   