from typing import Optional
import torch
import torch.nn as nn
import random  
from Auto_Config.base import AutoCfgModule
from Auto_Config.global_config_reader import global_cfg
from abc import ABC, abstractmethod
from OrangeLLM_Core.nn_unit.MLP.Linear import Linear
from OrangeLLM_Core.nn_unit.functional.activation.ReLU import relu
from OrangeLLM_Core.unit_test import test_correctness, test_efficiency, test_fitting

torch.var

class LayerNorm_implement_base(ABC, nn.Module):
    @abstractmethod
    def __init__(self,
                 num_hidden_dim: int, 
                 enable_elementwise_affine: bool = True, 
                 enable_affine_bias: bool = True,
                 eps: float = 1e-5,
                 device=None,
                 dtype=None):
        """LayerNorm模块基类。

        Args:
            num_hidden_dim: 隐藏层维度大小
            elementwise_affine: 是否通过可学习的参数进行逐元素的仿射变换
            enable_affine_bias: 通过可学习的参数进行逐元素的仿射变换是是否添加bias
            eps: 归一化除以标准差时，在开平方内部的方差上加上一个eps避免除以0的情况存在
            device: 参数所在设备。
            dtype: 参数数据类型。
        """
        super().__init__()

    @abstractmethod
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """运行LayerNorm运算

        Args:
            h: 输入张量，最后一维的大小应为 num_hidden_dim

        Returns:
            输出张量，最后一维的大小为 num_hidden_dim
        """
        pass


class LayerNorm_by_handcode(LayerNorm_implement_base):
    def __init__(self,
                 num_hidden_dim: int, 
                 enable_elementwise_affine: bool = True, 
                 enable_affine_bias: bool = True,
                 eps: float = 1e-5,
                 device=None,
                 dtype=None):
        """LayerNorm模块基类。

        Args:
            num_hidden_dim: 隐藏层维度大小
            elementwise_affine: 是否通过可学习的参数进行逐元素的仿射变换
            enable_affine_bias: 通过可学习的参数进行逐元素的仿射变换是是否添加bias
            eps: 归一化除以标准差时，在开平方内部的方差上加上一个eps避免除以0的情况存在
            device: 参数所在设备。
            dtype: 参数数据类型。
        """
        superargs = locals()
        superargs = {k: v for k, v in superargs.items() if not k.startswith("__") and k != "self"}
        super().__init__(**superargs)

        self.data_kwargs = {"device": device, "dtype": dtype}
        self.eps = eps
        self.enable_elementwise_affine = enable_elementwise_affine
        self.enable_affine_bias = enable_affine_bias
        if enable_elementwise_affine:
            self.elementwise_affine_weight = nn.Parameter(torch.empty(num_hidden_dim, **self.data_kwargs) )
            if enable_affine_bias:
                self.elementwise_affine_bias = nn.Parameter(torch.empty(num_hidden_dim, **self.data_kwargs) )

        self.init_weights()

    def init_weights(self):
        if self.enable_elementwise_affine:
            nn.init.ones_(self.elementwise_affine_weight)
            if self.enable_affine_bias:
                 nn.init.zeros_(self.elementwise_affine_bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """运行LayerNorm运算

        Args:
            h: 输入张量，最后一维的大小应为 num_hidden_dim

        Returns:
            输出张量，最后一维的大小为 num_hidden_dim
        """
        output = h - h.mean(dim=-1, keepdim = True)
        output = output / torch.sqrt(h.var(dim=-1, correction = 0, keepdim = True) + self.eps)
        if self.enable_elementwise_affine:
            output = output * self.elementwise_affine_weight
            if self.enable_affine_bias:
                output = output + self.elementwise_affine_bias

        return output


class LayerNorm_by_pytorch(LayerNorm_implement_base):
    def __init__(self,
                 num_hidden_dim: int, 
                 enable_elementwise_affine: bool = True, 
                 enable_affine_bias: bool = True,
                 eps: float = 1e-5,
                 device=None,
                 dtype=None):
        """LayerNorm模块基类。

        Args:
            num_hidden_dim: 隐藏层维度大小
            elementwise_affine: 是否通过可学习的参数进行逐元素的仿射变换
            enable_affine_bias: 通过可学习的参数进行逐元素的仿射变换是是否添加bias
            eps: 归一化除以标准差时，在开平方内部的方差上加上一个eps避免除以0的情况存在
            device: 参数所在设备。
            dtype: 参数数据类型。
        """
        superargs = locals()
        superargs = {k: v for k, v in superargs.items() if not k.startswith("__") and k != "self"}
        super().__init__(**superargs)

        self.data_kwargs = {"device": device, "dtype": dtype}
        self.actual_client = nn.LayerNorm(normalized_shape=[num_hidden_dim],
                                          eps=eps,
                                          elementwise_affine=enable_elementwise_affine,
                                          bias=enable_affine_bias,
                                          **self.data_kwargs)


    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """运行LayerNorm运算

        Args:
            h: 输入张量，最后一维的大小应为 num_hidden_dim

        Returns:
            输出张量，最后一维的大小为 num_hidden_dim
        """

        return self.actual_client(h)


class LayerNorm(AutoCfgModule, LayerNorm_implement_base):
    # 统一入口类，显式绑定具体底层实现：该模块的版本由全局配置控制，或者在此处特别指定
    current_implement_id = global_cfg["implement_version"]
    
    implement_register = {
        "basic_by_handcode": LayerNorm_by_handcode,
        "standard_pytorch": LayerNorm_by_pytorch
    }

if __name__ == "__main__":
    """
    单元测试: 计算正确性验证 及 计算效率对比
    """
    def weight_mapping(baseline, candidate):
        pass

    
    test_models = {"baseline": LayerNorm_by_pytorch,
                   "candidates": [LayerNorm_by_handcode]}
    ########################################################################################
    print("\n计算正确性测试")

    test_hidden_dim = 4
    test_sequence_len = 8 
    test_batch_size = 2
    test_dtype = torch.float32
    test_input_x = torch.randn(test_batch_size, test_sequence_len, test_hidden_dim, dtype=test_dtype)

    model_hyperparams = {"num_hidden_dim": test_hidden_dim, "eps": 1e-5, "enable_elementwise_affine": True, "enable_affine_bias": True}
    test_input = {'h': test_input_x}
    forward_params = {}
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

    model_hyperparams = {"num_hidden_dim": test_hidden_dim, "eps": 1e-5, "enable_elementwise_affine": True, "enable_affine_bias": True}
    test_input = {'h': test_input_x}
    forward_params = {}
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
    print("\n拟合正确性测试") 

    test_hidden_dim = 128
    test_sequence_len = 32 
    test_batch_size = 20   
    test_dtype = torch.float32


    # 构造并划分，训练数据的索引 和 测试数据的索引
    split = int(test_batch_size * 0.8)
    indices = torch.randperm(test_batch_size)
    train_idx, val_idx = indices[:split], indices[split:]

    test_X = torch.randn(test_batch_size, test_sequence_len, test_hidden_dim, dtype=test_dtype)

    # 构造训练及测试数据
    teacher = nn.LayerNorm(normalized_shape=test_hidden_dim, elementwise_affine=True, bias=True, dtype=test_dtype)
    with torch.no_grad():
        teacher.weight.uniform_(0.9, 1.1)
        teacher.bias.uniform_(-0.1, 0.1)
        test_Y = teacher(test_X)

    # 划分训练数据和测试数据                                            
    test_X_train, test_y_train = test_X[train_idx], test_Y[train_idx]
    test_X_val, test_y_val = test_X[val_idx], test_Y[val_idx]

    model_hyperparams = {"num_hidden_dim": test_hidden_dim, "eps": 1e-5, "enable_elementwise_affine": True, "enable_affine_bias": True}
    test_X_train_input = {"h": test_X_train}
    test_y_train_input = {"target": test_y_train}
    test_X_val_input = {"h": test_X_val}
    train_forward_params = {}
    val_forward_params = {}
    test_result = test_fitting(test_models["baseline"], 
                            test_models["candidates"] ,
                            model_hyperparams,
                            test_X_train_input, test_y_train_input, test_X_val_input,
                            train_forward_params, val_forward_params,
                            nn.MSELoss(),
                            epochs = 50, lr = 1)

    print("\n验证集真实label:\n", test_y_val.T)
    baseline_name =  test_models["baseline"].__name__
    baseline_out = test_result[baseline_name]
    print("基准模型: {} 预测结果:\n {}\n评价指标:{}\n".format(baseline_name, baseline_out["predictions"].T, nn.MSELoss()(test_y_val, baseline_out["predictions"]).item()))
    for candidate_model in test_models["candidates"]:
        candidate_name =  candidate_model.__name__
        candidate_out = test_result[candidate_name]
        print("测试模型: {} 预测结果:\n {}\n评价指标:{}\n".format(candidate_name, candidate_out["predictions"].T, nn.MSELoss()(test_y_val, candidate_out["predictions"]).item()))   