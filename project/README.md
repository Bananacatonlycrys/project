# 代码说明

本文件夹为论文项目的最终代码，包含正式运行所需的主入口、声学分支代码、语义分支相关代码及必要的辅助脚本。

## 目录内容

- `joint_detect_nlp.py`：声学分支、语义分支与联合决策的主入口脚本
- `SiFSafer-main/SiFSafer-main/main_lora_end.py`：声学分支训练与推理主脚本
- `SiFSafer-main/SiFSafer-main/models/`：声学模型结构代码
- `SiFSafer-main/SiFSafer-main/data_utils.py`：声学分支数据读取与划分逻辑
- `SiFSafer-main/SiFSafer-main/evaluation.py`：声学评测相关代码
- `SiFSafer-main/SiFSafer-main/eer_itw.py`：声学指标计算代码
- `SiFSafer-main/SiFSafer-main/eval_itw.py`：声学测试评估脚本
- `SiFSafer-main/SiFSafer-main/eval_for.py`：声学结果分析脚本
- `SiFSafer-main/SiFSafer-main/eval_2021df.py`：声学评测补充脚本
- `SiFSafer-main/SiFSafer-main/utils.py`：公共工具函数
- `SiFSafer-main/SiFSafer-main/semantic_text_eval.py`：语义分支评估脚本
- `SiFSafer-main/SiFSafer-main/run_tele_zh_experiments.py`：联合实验调用脚本
- `SiFSafer-main/SiFSafer-main/train_acoustic_manifest.py`：声学训练清单生成脚本
- `SiFSafer-main/SiFSafer-main/build_manifest.py`：通用清单生成脚本
- `SiFSafer-main/SiFSafer-main/build_acoustic_train_manifest.py`：声学训练清单生成脚本
- `SiFSafer-main/SiFSafer-main/build_tele_binary_manifest.py`：二分类清单生成脚本
- `SiFSafer-main/SiFSafer-main/tune_fusion_params.py`：融合参数调节脚本

## 使用说明

### 1. 联合检测主程序

在项目根目录运行 `joint_detect_nlp.py`，配置声学模型、语音转写模型、大语言模型、协议文件、音频目录和输出路径即可完成联合检测。

### 2. 声学分支

若只需要声学分支结果，可使用 `main_lora_end.py` 及其依赖文件完成训练或评估。

### 3. 语义分支

语义分支主要依赖 `semantic_text_eval.py` 与 `joint_detect_nlp.py` 中的语义推理部分，用于完成语音转写后的文本分类与风险分析。

### 4. 清单生成

若需要重新组织训练集、验证集或测试集，可使用各类 `build_*` 与 `train_acoustic_manifest.py` 脚本生成对应清单文件。