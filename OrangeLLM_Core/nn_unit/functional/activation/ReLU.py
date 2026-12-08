import torch
from Auto_Config.base import AutoCfgFunctional
from Auto_Config.global_config_reader import global_cfg

from OrangeLLM_Core.unit_test import test_correctness_F, test_efficiency_F

torch.nn.functional.relu

def relu_by_handcode(input: torch.Tensor) -> torch.Tensor:
    output = torch.maximum(input, torch.tensor(0.0))

    return output


def relu_by_pytorch(input: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.relu(input=input)




implement_register = {"basic_by_handcode": relu_by_handcode,
                      "standard_pytorch": relu_by_pytorch}

def relu(input: torch.Tensor):
    return AutoCfgFunctional(global_cfg["implement_version"], implement_register, input)

if __name__ == "__main__":
    """
    计算正确性验证 及 计算效率对比
    """
    test_functions = {"baseline": relu_by_pytorch,
                       "candidates": [relu_by_handcode]}
    ########################################################################################
    print("\n计算正确性测试")

    test_in_dim = 8
    test_batch_size = 2
    test_dtype = torch.float32
    test_input = torch.randn(test_batch_size, test_in_dim, dtype=test_dtype)

    test_result= test_correctness_F(test_functions["baseline"], 
                                    test_functions["candidates"],
                                    test_input)

    baseline_name =  test_functions["baseline"].__name__
    baseline_out = test_result[baseline_name]
    print(f"基准函数: {baseline_name} 输出形状: {baseline_out.shape}, 数值:\n {baseline_out.data}\n")
    for candidate_model in test_functions["candidates"]:
        candidate_name =  candidate_model.__name__
        candidate_out = test_result[candidate_name]
        print(f"测试函数: {candidate_name} 输出形状: {candidate_out.shape}, 数值:\n {candidate_out.data}\n")

    ########################################################################################
    print("\n计算效率测试")

    test_in_dim = 1024
    test_batch_size = 8
    test_input = torch.randn(test_batch_size, test_in_dim, dtype=test_dtype)
    
    test_result= test_efficiency_F(test_functions["baseline"], 
                                    test_functions["candidates"],
                                    test_input)
    print("CPU计算:")
    baseline_name =  test_functions["baseline"].__name__
    baseline_out = test_result[baseline_name]
    print(f"基准模型: {baseline_name} 耗时:{baseline_out:.8f} \n")
    for candidate_model in test_functions["candidates"]:
        candidate_name =  candidate_model.__name__
        candidate_out = test_result[candidate_name]
        print(f"测试模型: {candidate_name} 耗时:{candidate_out:.8f} \n")
  
    test_result= test_efficiency_F(test_functions["baseline"], 
                                    test_functions["candidates"],
                                    test_input,
                                    device="cuda:0")
    print("GPU计算:")
    baseline_name =  test_functions["baseline"].__name__
    baseline_out = test_result[baseline_name]
    print(f"基准模型: {baseline_name} 耗时:{baseline_out:.8f} \n")
    for candidate_model in test_functions["candidates"]:
        candidate_name =  candidate_model.__name__
        candidate_out = test_result[candidate_name]
        print(f"测试模型: {candidate_name} 耗时:{candidate_out:.8f} \n")