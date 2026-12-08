from typing import Optional
import torch
import torch.nn as nn
import math
import random
from Auto_Config.base import AutoCfgModule
from Auto_Config.global_config_reader import global_cfg
from abc import ABC, abstractmethod
from OrangeLLM_Core.nn_unit.MLP.Linear import Linear
from OrangeLLM_Core.nn_unit.functional.activation.ReLU import relu
from OrangeLLM_Core.unit_test import test_correctness, test_efficiency, test_fitting


class FFN_implement_base(ABC, nn.Module):
    @abstractmethod
    def __init__(self, 
                 num_hidden_dim: int, 
                 num_intermediate_dim: int,
                 enable_bias: False,
                 device = None,
                 dtype = None) -> None:
        """FFN模块基类。

        Args:
            num_hidden_dim: 隐藏层维度大小
            num_intermediate_dim: 上投影升维后的维度大小，也就是下投影的输入维度大小
            device: 参数所在设备。
            dtype: 参数数据类型。
        """
        super().__init__()

    @abstractmethod
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """运行FFN运算

        Args:
            h: 输入张量，最后一维的大小应为 num_hidden_dim

        Returns:
            输出张量，最后一维的大小为 num_hidden_dim
        """
        pass


class FFN_ReLU_by_handcode(FFN_implement_base):
    def __init__(self, 
                 num_hidden_dim: int, 
                 num_intermediate_dim: int,
                 enable_bias: False,
                 device = None,
                 dtype = None) -> None:
        """初始化FFN_ReLU

        Args:
            num_hidden_dim: 隐藏层维度大小
            num_intermediate_dim: 上投影升维后的维度大小，也就是下投影的输入维度大小
            device: 参数所在设备。
            dtype: 参数数据类型。
        """
        superargs = locals()
        superargs = {k: v for k, v in superargs.items() if not k.startswith("__") and k != "self"}
        super().__init__(**superargs)

        self.data_kwargs = {"device": device, "dtype": dtype}
        self.up_projection = Linear(num_in_features = num_hidden_dim, 
                                    num_out_features = num_intermediate_dim, 
                                    enable_bias = enable_bias, 
                                    **self.data_kwargs)
        self.down_projection = Linear(num_in_features = num_intermediate_dim, 
                                      num_out_features = num_hidden_dim, 
                                      enable_bias = enable_bias, 
                                      **self.data_kwargs)

        # self.init_weights()

    def init_weights(self):
        pass

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """运行FFN运算

        Args:
            h: 输入张量，最后一维的大小应为 num_hidden_dim

        Returns:
            输出张量，最后一维的大小为 num_hidden_dim
        """
        output = self.up_projection(h)
        output = relu(output)
        output = self.down_projection(output)

        return output


class FFN_ReLU_by_GPT(FFN_implement_base):
    def __init__(self, 
                 num_hidden_dim: int, 
                 num_intermediate_dim: int,
                 enable_bias: False,
                 device = None,
                 dtype = None) -> None:
        """初始化FFN_ReLU

        Args:
            num_hidden_dim: 隐藏层维度大小
            num_intermediate_dim: 上投影升维后的维度大小，也就是下投影的输入维度大小
            device: 参数所在设备。
            dtype: 参数数据类型。
        """
        superargs = locals()
        superargs = {k: v for k, v in superargs.items() if not k.startswith("__") and k != "self"}
        super().__init__(**superargs)

        self.data_kwargs = {"device": device, "dtype": dtype}
        self.actual_client = torch.nn.Sequential(torch.nn.Linear(num_hidden_dim, num_intermediate_dim, enable_bias, **self.data_kwargs),
                                                 torch.nn.ReLU(),
                                                 torch.nn.Linear(num_intermediate_dim, num_hidden_dim, enable_bias, **self.data_kwargs))


    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """运行FFN运算

        Args:
            h: 输入张量，最后一维的大小应为 num_hidden_dim

        Returns:
            输出张量，最后一维的大小为 num_hidden_dim
        """

        return self.actual_client(h)

class FFN(AutoCfgModule, FFN_implement_base):
    # 统一入口类，显式绑定具体底层实现：该模块的版本由全局配置控制，或者在此处特别指定
    current_implement_id = global_cfg["implement_version"]
    
    implement_register = {
        "basic_by_handcode": FFN_ReLU_by_handcode,
        "speedup_by_pytorch_kernal": FFN_ReLU_by_GPT,
        "standard_pytorch": FFN_ReLU_by_GPT
    }

if __name__ == "__main__":
    """
    单元测试: 计算正确性验证 及 计算效率对比
    """
    def weight_mapping(baseline, candidate):
        with torch.no_grad():

            # 同步 up/down 投影 weight
            candidate.up_projection.weight.copy_(baseline.actual_client[0].weight)
            candidate.down_projection.weight.copy_(baseline.actual_client[2].weight)

            # 同步 up/down 投影 bias
            if baseline.actual_client[0].bias is not None:
                candidate.up_projection.bias.copy_(baseline.actual_client[0].bias)
            if baseline.actual_client[2].bias is not None:
                candidate.down_projection.bias.copy_(baseline.actual_client[2].bias)

    
    test_models = {"baseline": FFN_ReLU_by_GPT,
                   "candidates": [FFN_ReLU_by_handcode]}
    ########################################################################################
    print("\n计算正确性测试")

    test_hidden_dim = 4
    test_sequence_len = 8 
    test_batch_size = 2
    test_dtype = torch.float32
    test_input_x = torch.randn(test_batch_size, test_sequence_len, test_hidden_dim, dtype=test_dtype)

    model_hyperparams = {"num_hidden_dim": test_hidden_dim, "num_intermediate_dim": 2 * test_hidden_dim, "enable_bias": True}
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

    model_hyperparams = {"num_hidden_dim": test_hidden_dim, "num_intermediate_dim": 2 * test_hidden_dim, "enable_bias": True}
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

    test_hidden_dim = 1024
    test_sequence_len = 32 
    test_batch_size = 20   
    test_dtype = torch.float32

    model_hyperparams = {"num_hidden_dim": test_hidden_dim, "num_intermediate_dim": 2 * test_hidden_dim, "enable_bias": True}

    # 构造并划分，训练数据的索引 和 测试数据的索引
    split = int(test_batch_size * 0.8)
    indices = torch.randperm(test_batch_size)
    train_idx, val_idx = indices[:split], indices[split:]

    # 构造训练及测试数据
    teacher = test_models["baseline"](**model_hyperparams).eval()
    test_X = torch.randn(test_batch_size, test_sequence_len, test_hidden_dim)
    with torch.no_grad():
        test_Y = teacher(test_X)

    # 划分训练数据和测试数据                                            
    test_X_train, test_y_train = test_X[train_idx], test_Y[train_idx]
    test_X_val, test_y_val = test_X[val_idx], test_Y[val_idx]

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
                            epochs = 10, lr = 0.1)

    print("\n验证集真实label:\n", test_y_val.T)
    baseline_name =  test_models["baseline"].__name__
    baseline_out = test_result[baseline_name]
    print("基准模型: {} 预测结果:\n {}\n评价指标:{}\n".format(baseline_name, baseline_out["predictions"].T, nn.MSELoss()(test_y_val, baseline_out["predictions"]).item()))
    for candidate_model in test_models["candidates"]:
        candidate_name =  candidate_model.__name__
        candidate_out = test_result[candidate_name]
        print("测试模型: {} 预测结果:\n {}\n评价指标:{}\n".format(candidate_name, candidate_out["predictions"].T, nn.MSELoss()(test_y_val, candidate_out["predictions"]).item()))  