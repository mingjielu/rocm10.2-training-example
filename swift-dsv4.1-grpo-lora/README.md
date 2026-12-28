# DeepSeek-V4.1-Flash 4 层代理模型：ms-swift Megatron 训练镜像（ROCm）

镜像内只有环境和脚本，不含模型、数据集和运行记录，首次使用需先下载。

## 使用

```bash
docker run -it --device /dev/kfd --device /dev/dri --group-add video --privileged --network=host \
    --cap-add=SYS_PTRACE --security-opt seccomp=unconfined --shm-size=2048g \
    --ulimit memlock=-1 --ulimit stack=67108864 amdagi/training-example:swift_grpo_rocm10.3_torch2.16_1202_py312
bash /workspace/dsv41_proxy/download_model_and_data.sh   # 约 127GB，下载到 /workspace/dsv41_proxy
bash /workspace/dsv41_proxy/run_proxy_lora.sh            # LoRA；全参 SFT 用 run_proxy_sft.sh
bash /workspace/dsv41_proxy/run_proxy_grpo.sh            # 全参 GRPO（Megatron + vLLM colocate），见下文「GRPO」
```

- 默认从 HuggingFace 下载。`HUB=modelscope` 改用 ModelScope（文件完全相同），`HF_ENDPOINT=https://hf-mirror.com` 使用 HF 镜像站。
- 重复执行会跳过已下载的文件。
- 训练输出写到 `/workspace/dsv41_proxy/output/`。
- 下载的数据在容器的可写层里。不要对这样的容器做 `docker commit`，否则新镜像会带上这约 127GB 数据。
- 系统盘空间不足时，把数据盘挂进容器，再把 `/workspace/dsv41_proxy` 下的 `DeepSeek-V4.1-Flash-shards`、`DeepSeek-V4.1-Flash-4L`、`data`、`output` 软链到数据盘，脚本不用改。前两个目录要放在同一个文件系统上，4 层模型是用硬链接组装的。

## `run_proxy_lora.sh` 相对 `megatron_sft.sh` 的改动

以 `/workspace/ms-swift/examples/models/deepseek_v41/megatron_sft.sh`（原版全参 SFT 脚本）为基准，`run_proxy_lora.sh` 只改了下面几处。其余参数完全相同，包括 TP=1、CP=1、EP=8、`--max_length 8192`、100 步、full recompute、`--attention_backend flash`、MoE 融合、precision-aware optimizer 和 safetensors 保存。

- **运行环境：** 去掉了 `cd "$(git rev-parse --show-toplevel)"` 和 `LD_LIBRARY_PATH=${CONDA_PREFIX}/lib`，因为镜像用的是 `/opt/venv` 而不是 conda。新增 `unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN`：基础镜像预设的 `NVTE_FLASH_ATTN=0` / `NVTE_FUSED_ATTN=1` 与 `--attention_backend flash` 冲突，不 unset 会直接报错。
- **模型和数据：** `MODEL` 由 `deepseek-ai/DeepSeek-V4.1-Flash` 改为本地 4 层代理 `/workspace/dsv41_proxy/DeepSeek-V4.1-Flash-4L`。`DATASET` 由 ModelScope ID 改为同一份数据的本地文件 `/workspace/dsv41_proxy/data/distill_r1_110k_sft.jsonl`。
- **并行度：** `PP_SIZE` 由 4 改为 1。原脚本的 PP=4×EP=8 需要 4 机 32 卡；4 层模型在单机 8 卡上用 PP=1，DP 和 global batch 仍为 8，每卡 48 个专家，与原配置相同。
- **训练方式：** `--tuner_type full` 改为 `lora`，rank 8、alpha 32，并加 `--merge_lora false`，只保存 adapter。`--target_modules` 覆盖注意力、CSA2 compressor / indexer 和 MoE 的线性层。没有用 all-linear，因为 mHC、Engram 投影等模块的 LoRA 无法导出到 HF adapter。
- **学习率：** 由 `1e-5 → 1e-6` 改为 LoRA 常用的 `1e-4 → 1e-5`。
- **优化器：** 去掉 `--optimizer_cpu_offload true`。LoRA 的可训练参数很少，优化器状态直接放在显存里即可。
- **输出：** `--output_dir` 改为 `/workspace/dsv41_proxy/output/dsv41-proxy-lora`，并在末尾加 `"$@"` 透传额外参数，例如 `bash run_proxy_lora.sh --max_length 4096`。

## GRPO（`run_proxy_grpo.sh`）

以 `/workspace/ms-swift/examples/models/deepseek_v41/megatron_grpo.sh` 为基准的全参 GRPO。原脚本按 NVIDIA 的 vLLM 官方镜像编写，这里的 rollout 用的是 vLLM main 的 AMD 实现。脚本相对原版的每一处改动和原因写在脚本开头的注释里。

**当前状态：在 8×MI350X（288GB，gfx950）上默认参数可以运行；**

4 层截断模型的输出是乱码，reward 基本为 0，这个脚本只能验证流程和性能，不能看收敛。reward 全为 0 时 advantage 也全为 0，所以日志里 loss 和 grad_norm 都是 0；前向/反向和 `optimizer.step` 仍然每步执行。

8×MI350X 上的实测（默认参数）：

- **每步约 265 秒**（第 1 步 323 秒），默认 100 步约需 7.4 小时。一步里权重同步约 7 秒，rollout 约 234 秒，reward 加训练（8 个 microbatch 前向/反向和 `optimizer.step`）约 21 秒。
- **rollout 占约 89%。** 代理模型的回答几乎都生成到 `MAX_COMPLETION_LENGTH` 上限，每步约 51 万 token，约 2200 token/s。只验证流程时用下面的短序列配置。
- **显存：** torch 峰值 223.7 GiB/卡，设备显存占用约 242–257 GiB/卡。

日志里常见的两类提示，都不是错误：

- `[aiter] ... not found tuned config ..., will use default config!`**、**`[fused_moe] no tuned FlyDSL config ..., using heuristic FlyDSL fallback`**、**`... is untuned on gfx950`**。** aiter 在自带的调优表里没查到当前形状，改用默认 kernel，并没有在调优（在线调优要设置 `AITER_ONLINE_TUNE=1` 才会触发）。每个新形状每个进程打印一次，8 个 rank 各打一遍；形状随 batch 内的序列数和 token 数变化，所以训练过程中还会零星出现。结果正确，这些形状的速度不一定最优。
- `All completions are truncated in this batch. Loss and grad_norm will be 0.` 代理模型的回答都生成到了长度上限，见上。

已知问题：

- `--offload_bridge true` **很慢。** 它把权重导出（含 MXFP4 重新量化）放到 CPU 上做，实测一次权重同步约 17 分钟，期间主机内存占用约 1.3 TB；默认在 GPU 上导出快得多（没有单独计时）。
- `--optimizer_cpu_offload` **不可用。** Megatron fork 缺少上游已有的修复（NVIDIA/Megatron-LM#6212），带这个参数会在创建优化器时报 `can't optimize a non-leaf Tensor`，所以优化器状态留在显存里。
- **出错后任务不会自己退出。** 某个 rank 报错后其余 rank 会一直等集合通信，需要手动杀掉进程。

常用开关（环境变量）：`VLLM_GPU_UTIL`、`OFFLOAD_MODEL`、`OFFLOAD_OPTIMIZER`、`EXPANDABLE_SEGMENTS`、`VLLM_ENGINE_KWARGS`、`MAX_LENGTH`、`MAX_COMPLETION_LENGTH`、`VLLM_MAX_MODEL_LEN`、`TRAIN_ITERS`；遇到上面说的卡死时加 `AMD_SERIALIZE_KERNEL=3`；`MEMPROBE=1` 会改用 `vllm_build/memprobe_rlhf.py` 启动，按阶段打印显存。短序列冒烟：

```bash
TRAIN_ITERS=2 MAX_LENGTH=2048 MAX_COMPLETION_LENGTH=512 VLLM_MAX_MODEL_LEN=4096 \
    bash /workspace/dsv41_proxy/run_proxy_grpo.sh
```

vLLM 官方 recipe 对 MI355X 还有一组性能选项（MXFP4 indexer、`block_size` 128、monokernel 等，见 `/workspace/vllm/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`），这里没有启用，也没有测试。

## 镜像如何构建（相对 `rocm/primus:v26.10` 的改动）

全部步骤在 `vllm_build/build_env.sh` 里，在一个新的 `rocm/primus:v26.10` 容器中执行一遍即可复现。

- **基础环境保持不变：** ROCm 10.3、PyTorch 2.16、TransformerEngine 2.21、flash_attn、apex、triton 均为基础镜像原版。安装时用 `constraints.txt` 锁定 torch、torchvision、triton、TE、flash_attn、apex 和 numpy，避免被替换。
- **为 GRPO 新增或替换的包：**
  - vLLM main（`1a71c50`，2026-12-01）源码构建，editable 安装在 `/workspace/vllm`，按 `gfx942;gfx950` 编译。官方 ROCm wheel 自带另一套 torch，不能装进训练环境。
  - aiter 由基础镜像的 0.1.29 换成 vLLM 固定的 v0.1.29.post1，flydsl 0.3.4.1 → 0.5.0。wheel 留在 `vllm_build/wheels/`。副作用：`primus-turbo` 的元数据要求 flydsl==0.3.4.1（`pip check` 会报这一条）；TransformerEngine 的 FlyDSL GEMM 后端（仅 gfx950，且要显式设置 `NVTE_GEMM_BACKEND=FLYDSL`）只接受 flydsl 0.3.x，按代码会告警并退回默认后端。这两处都没有实际运行验证。
  - transformers 5.10.0 → 5.23.0、tokenizers 0.22.2 → 0.23.3（vLLM main 要求）；fastapi 降到 0.136.x（vLLM 要求 <0.137）；trl 0.21.0 → 0.29.1（旧版在 transformers 5 下会误判 `vllm_ascend` 已安装）；新增 `math_verify`、`amdsmi` 和 vLLM 的其余依赖。
  - huggingface_hub 保持 1.33.0：ms-swift 要求的 datasets 4.8.4 不支持 2.x，vLLM 实际用到的接口在 1.33.0 上都有。
- **以 editable 方式安装三个仓库：**
  | 包 | 仓库 / commit | 位置 |
  | --- | --- | --- |
  | megatron-core 0.19.0 | `tastelikefeet/Megatron-LM`，分支 `dsv41-pr7224-engram-local`，`827e940` | `/workspace/Megatron-LM-dsv41` |
  | ms-swift 4.7.0.dev0 | `modelscope/ms-swift` main，`e42be49` | `/workspace/ms-swift` |
  | mcore-bridge 1.8.0.dev0 | `modelscope/mcore-bridge` main，`9e11d36` | `/workspace/ms-swift/mcore-bridge` |
- **本地补丁**（可在对应目录用 `git diff` 查看）：
  - Megatron `csa.py`：原生（未融合）稀疏注意力改为直接索引取 KV，避免反向物化 O(S²·D) 的梯度（8k 序列单次申请约 100GB 显存会导致 OOM）。ROCm 上没有 cuDNN/TileLang 融合 kernel，只能走这条原生路径。
  - Megatron `finalize_model_grads.py`：路由专家偏置更新按专家数分组，兼容 DSpark（128 专家）与主干（384 专家）共存的情况。
  - mcore-bridge `deepseek_v41.py`：导出时跨 EP 收集 Engram 表（否则只会写出当前 rank 的分片，EP=8 时只有 1/8 的行），加载 LoRA adapter 时跳过 Engram 表。
  - peft `import_utils.py`（site-packages 内，补丁在 `vllm_build/patches/`）：基础镜像的 torchao 是 0.15，而 peft 0.20.0 遇到 <0.16 的 torchao 会直接报错，导致 LoRA 无法注入；改成告警并忽略 torchao。rocm10.2 版镜像里也有这处改动。
  - ms-swift `rollout_mixin.py`：ROCm 上 colocate 权重同步改走 vLLM 的 `worker.reload_weights(is_checkpoint_format=True)`。vLLM 在 ROCm 上会把 MoE expert 权重转成 kernel 布局，原来直接调 `model.load_weights` 会形状不匹配。
  - vLLM `deepseek_v41/{attention.py, amd/model.py, nvidia/model.py}`：`candidate_source_layer_id` 为 null 时按 -1 处理（原版 `megatron_grpo.sh` 注释第 3 条）。

## 模型处理方式（`download_model_and_data.sh` + `make_proxy_from_shards.py`）

1. **只下载需要的分片：** 从 `deepseek-ai/DeepSeek-V4.1-Flash` 只下载 48 个分片中的 8 个（1–6、43、47 号，约 126GB，完整模型为 510GB）。这些分片包含前 4 层、embed、norm/head、视觉塔，以及第 1 层的 Engram 表（单表约 101GB）。
2. **组装 4 层模型：** 用硬链接把这些分片组装成 `DeepSeek-V4.1-Flash-4L`，不复制数据。权重索引只保留前 4 层。`config.json` 中 `text_config` 的改动如下：
   - **层数：** `num_hidden_layers=4`。
   - **注意力布局：** `compress_ratios=[0,0,2,2]`。第 0、1 层为滑动窗口注意力，第 2 层为 CSA2 ratio-2 的 KV/indexer source 层，第 3 层复用第 2 层的结果。对应 `kv_source_layer_ids=index_source_layer_ids=[2]`。
   - **关闭 candidate：** `candidate_source_layer_id=null`，`candidate_topk_blocks=candidate_block_size=0`。
   - **Engram：** `engram_layer_ids=[1]`，`engram_num_embeddings=[384006168]`。Engram 表大小是按层依次分配的素数，截断后第 1 层的行数不变。
   - **去掉 DSpark/MTP：** `num_nextn_predict_layers=0`，并删除所有 `dspark_`* 字段。
   - **保持原样：** hidden size 5120、384 个专家、FP8/FP4 量化格式、tokenizer 和视觉塔。
3. **加载时的处理：** mcore-bridge 把 FP8/FP4 权重反量化为 BF16 用于训练。Engram 表以 FP8 常驻显存（EP 切分），不参与训练。
4. **生成 tokenizer map：** 用 `tools/engram/generate_tokenizer_map.py` 生成 `engram_tokenizer_map.json`，参数为 `--layer-ids 1 --max-ngram-order 4 --pad-token-id 2 --padded-vocab-size 129280`。生成的压缩词表大小为 99092，与配置一致。

另一种做法是镜像中原有的 `make_proxy_config.py` + `run_bootstrap.sh` + `proxy_init_sft.py`。它不下载权重，而是构造随机初始化的代理模型：层布局为 0/2/1/1，保留 DSpark，Engram 词表缩小到 16 万，去掉 FP8/FP4 量化。它的输出目录同样是 `DeepSeek-V4.1-Flash-4L`，与下载脚本二选一。`run_bootstrap.sh` 需要自备 `data/distill_subset.jsonl`。

## 数据集处理方式

- **来源：** HF `Congliu/Chinese-DeepSeek-R1-Distill-data-110k-SFT`（ModelScope 上为 `liucong/Chinese-DeepSeek-R1-Distill-data-110k-SFT`，即原版 `megatron_sft.sh` 的默认数据集）中的 `distill_r1_110k_sft.jsonl`。
- **内容：** 共 11 万条中文 R1 蒸馏样本，格式为 Alpaca 风格的 `instruction` / `input` / `output`，`output` 中包含 `<think>` 推理过程。
- **处理：** 不做离线预处理，原样使用。训练时 ms-swift 自动将其转为 messages，套用 `deepseek_v41` 对话模板，按 `--max_length 8192` 截断，并用 `--split_dataset_ratio 0.01` 留出 1% 作为验证集。tokenize 在训练时逐样本懒加载进行。
