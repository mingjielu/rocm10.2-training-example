# MiniMax-H3 RoPE 跨平台性能复现与优化建议


感谢贵团队提供复现代码和详细分析。我们在 AMD 和 NVIDIA 两个平台上复现了相同的性能问题。**将 RoPE 写成海量小矩阵批量乘法（BMM），在两个平台上都明显慢于直接逐元素旋转。** 贵团队采用 FP32 逐元素计算，再用 Triton 融合并原地写回的方案效果非常好，建议保留为当前推理基线。

## 两个平台上的实测加速比

测试对象为单次 Q 或 K 的 RoPE 前向计算，输入为 BF16，形状为 `[1, 73635, 56, 128]`。每行均以该环境的原始 BMM 实现为 1×，加速比为原始耗时除以优化后耗时(注：平台算力不同，加速比之间不可比)。

| 数据来源 | 原始 BMM | FP32 逐元素旋转 | 贵团队的 Triton 原地版 |
|---|---:|---:|---:|
| 贵团队报告 · AMD | 1× | 133.2× | **1,001.7×** |
| 我们复测 · AMD | 1× | 93.1× | **635.5×** |
| 我们复测 · NVIDIA | 1× | 14.1× | **225.5×** |

在 NVIDIA 上，我们使用贵团队最小复现中的三种实现，独立运行三轮，取各轮加速比的中位数。三轮测试中，Triton 版与 FP32 逐元素参考输出均逐元素一致。贵团队的 AMD 测试也验证了这一点。

**NVIDIA 上仅将 BMM 改为 FP32 逐元素旋转就获得了 14.1× 加速。** 这说明即使没有涉及 hipBLASLt，仍值得优化这段计算。表中倍数只反映同一环境内更换 RoPE 实现的收益，不能据此比较不同 GPU 的绝对性能，也不能直接推算视频生成加速比。

## 主流 RoPE 实现

- **逐元素乘加。** 对每对特征 `(a, b)`，直接计算 `(a·cos − b·sin, a·sin + b·cos)`。[MiniMax-H3 官方依赖](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/requirements.txt#L12-L15)指定的 [Diffusers 实现](https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/models/transformers/transformer_minimax_h3.py#L48-L70)使用 `rotate_half` 配合逐元素乘加。贵团队的 `fp32_eager` 使用相同的数学公式，中间计算采用 FP32，输出转回 BF16。
- **复数乘法。** 将一对特征视为复数，乘以对应的旋转因子。[Meta Llama 3](https://github.com/meta-llama/llama3/blob/main/llama/model.py#L59-L70) 采用这种写法。移植时需要保留 H3 的特征配对顺序。
- **融合算子。** 将配对、旋转和写回合并到一个 GPU 内核中，减少中间张量读写。还可进一步融合 Q/K 归一化，例如 [SGLang 的 MiniMax-H3 实现](https://github.com/sgl-project/sglang/blob/main/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py#L729-L818)。

## 为什么 BMM 在两个平台上都效率偏低

[本次复现的 Musubi-Tuner 版本](https://github.com/kohya-ss/musubi-tuner/blob/f8a1b03794a49239a3539015075f5123d6c07d66/src/musubi_tuner/minimax_h3/model.py#L389-L394)用 `torch.matmul` 实现二维旋转。每个头的前 96 维组成 48 对特征，单次 Q 或 K 旋转因此展开为 **73,635 × 56 × 48 = 197,930,880** 个独立的 `2×2` 矩阵乘 `2×1` 向量。我们在 NVIDIA 上通过 PyTorch Profiler 确认了相同的 `aten::bmm` 输入形状。

每对特征只需 4 次乘法、2 次加减，输出两个数。这样的小矩阵很难充分利用通用矩阵乘内核的大分块。构造配对张量、分批调度和重新拼接输出还会增加额外开销。

贵团队在 AMD 环境中观察到的 hipBLASLt 回退会带来额外开销。我们在 AMD 上直接切换 BLAS 后端后，原始路径仍显著慢于逐元素旋转。结合 NVIDIA 的实测结果，**直接展开二维旋转公式能同时解决两个平台上的主要效率问题。** 这也解释了为什么 `fp32_eager` 提高了中间计算精度，仍然能大幅提速。

## 建议的后续优化

下表为我们在 AMD 环境的进一步实验，基线改为**贵团队现有的 Triton 原地版**。每行对比相同计算范围内的两种实现，各行加速比不能相乘。

| 优化项 | 对比范围 | 相对现有方案的加速比 |
|---|---|---:|
| 保留 `BLOCK_H=8`，只将 `num_warps` 从 4 改为 1 | 单次 Q 或 K 旋转 | **2.34×** |
| 在上述调整基础上改变线程块排列，预打包并复用 cos/sin | 单次 Q 或 K 旋转 | **2.71×** |
| 从 QKV 投影直接读取 Q/K，融合 RMSNorm 和 RoPE | 同一层 Q 和 K 的归一化及旋转合计 | **4.02×** |
| 将上述融合方案接入注意力层 | 完整单层注意力，含投影与 SDPA | **1.007×** |

建议先在目标环境复测 `num_warps`，改动最小。若希望进一步降低视频生成延迟，建议优先分析长序列 SDPA 的耗时与后端选择。贵团队已经大幅压缩 RoPE 的计算开销，我们在完整注意力层上观察到的进一步收益较小。

新增优化使用合成输入和随机权重验证了前向计算，融合后的单层输出与参考路径逐元素一致。完整视频生成和训练反向仍需单独验证。


