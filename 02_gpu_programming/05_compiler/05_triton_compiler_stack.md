# num_stages 到底调了什么：Triton 编译流水线源码拆解（3.6 口径）

> **元信息**：核对日期 2026-12-18。源码基线：Triton 3.6.0 pip 包安装树（与本仓 A100 实测环境同源，同步至本地逐文件核对）。所有断言带 `file:line`；涉及 C++ pass 实现的部分（`libtriton` 二进制）在本文口径下只引用 Python 侧的 pass 名称与调用点。实测环境：sm80 数据中心 GPU（torch 2.11.0+cu130 + Triton 3.6.0，jit 正常路径）。

## 结论先行

`num_stages` 不是「循环展开几次」，它是 Triton 软件水线（software pipelining）的段数参数：只进入 TTIR→TTGIR 这一个编译阶段，决定 global→shared 搬运与 `tl.dot` 计算重叠成几级流水。本文按 3.6.0 源码把一条 kernel 从 `@triton.jit` 到 cubin 的完整链路拆开：五个阶段、`make_ttgir` 里的三十余个 pass、两处按 GPU 代际分叉的水线策略（Hopper warp-specialization 与 Blackwell tensor memory），以及 specialization、缓存键、发射路径里三个与常见认知不一致的事实：`==1` 触发重编译的说法在 Python 层已无证据、发射 API 是 `cuLaunchKernelEx`、缓存键连 `.so` 二进制都哈希。

## 一、@triton.jit 什么都还没做

装饰器本身就是个包装。`jit` 的实现返回一个 `JITFunction` 对象，构造过程只有签名检查与参数元信息构建，没有任何编译动作（`runtime/jit.py:923-932`）：

```python
return JITFunction(
    fn,
    version=version,
    do_not_specialize=do_not_specialize,
    ...
)
```

真正的编译发生在首次调用：`JITFunction.run`（`runtime/jit.py:695`）先查 `kernel_cache`（`jit.py:713`），未命中才走 `_do_compile`（`jit.py:720`，实现于 `jit.py:826`）。想提前编译可以用 `warmup`（`jit.py:358`）。所以「import 一个 Triton 模块的代价」与「第一次执行的代价」要分开算，后者包含整条编译流水线。

## 二、编译总入口与五阶段

![Triton 五阶段流水线：@triton.jit 只包装不编译，首次调用 run 经 binder specialize 与缓存查询，未命中依次走 make_ttir、make_ttgir（30+ pass，num_stages 水线在此）、make_llir、make_ptx（NVPTX 后端）、make_cubin（ptxas），产物文件名与阶段一一对应；发射经现场编译的 launcher 走 cuLaunchKernelEx](img/triton-01-five-stages.png)

编译总入口是 `compiler/compiler.py:226` 的 `compile(src, target=None, options=None, _env_vars=None)`。`src` 是 `ASTSource`（`compiler/compiler.py:52`），携带函数对象、签名、constexpr 常量与 specialization 属性；constexpr 的字符串键在这里被换成参数下标元组（`compiler/compiler.py:61-65`）。options 经 `backend.parse_options` 变成后端选项对象（`compiler/compiler.py:243`）。

NVIDIA 后端在 `backends/nvidia/compiler.py` 的 `add_stages`（`:537-546`）里注册五个阶段，函数名与职责：

| 阶段函数 | 位置 | 职责 |
| --- | --- | --- |
| `make_ttir`（`:230`） | TTIR 生成 | AST → TTIR（注意：这个阶段不叫 `make_ir`，`make_ir` 是 `ASTSource` 侧的入口 `compiler/compiler.py:78`） |
| `make_ttgir`（`:247`） | TTGIR 生成与优化 | 全文的主角，见第四节 |
| `make_llir`（`:339`） | LLVM IR 生成 | MLIR→LLVM（`add_to_llvmir`、`add_nvvm_to_llvm`），再做 `llvm.optimize_module` O3（`:417`） |
| `make_ptx`（`:435`） | PTX 生成 | LLVM NVPTX 后端 `translate_to_asm`（triple `nvptx64-nvidia-cuda`），随后正则改写 `.version`/`.target`（`:449-450`） |
| `make_cubin`（`:461`） | cubin 生成 | `subprocess` 调 ptxas，命令行带 `--gpu-name={arch}`（`:490-494`） |

产物文件名即 `add_stages` 的键：`mm_kernel.ttir`、`.ttgir`、`.llir`、`.ptx`、`.cubin`（`ir_filename = f"{file_name}.{ext}"`，`compiler/compiler.py:325`），另有 `.json` 元数据（`:261`）与 `.source` 源码存档（`:313`）。Gluon 语言走单独路径、跳过 ttir 阶段（`compiler.py:539-543`）。

## 三、AST→TTIR：visit_Call 的三分发

Python 函数变成 TTIR 靠 `compiler/code_generator.py` 的 `CodeGenerator`（`:290`）。调用表达式的分发逻辑在 `visit_Call`（`:1388`）→ `call_Function`（`:1334`），三条路：

1. 被调函数是 `JITFunction` → 内联展开（`code_generator.py:1338-1340`），即「kernel 里调 kernel」；
2. 函数带 `__triton_builtin__` 标记（`language/core.py:21`，`tl.dot`、`tl.sum` 都在内）→ 直接在 Python 里执行，并把 `_semantic`/`_generator` 注入 kwargs（`:1341-1354`）：内建的语义实现在 `language/semantic.py`，比如 `tl.dot` 的最小 shape 约束来自后端（`backends/nvidia/compiler.py:12-27`）；
3. 其余调用退化为 constexpr 编译期求值（`:1370-1381`）。

这意味着 `tl` 内建根本不是「生成的 GPU 代码调用了什么库」，而是 Python 侧在编译期就把语义展开进 IR。

## 四、make_ttgir：三十余个 pass 与两处分叉

`make_ttgir` 是整条流水线里最重的一段（`backends/nvidia/compiler.py:252-316`）。开头的公共序列：`add_convert_to_ttgpuir`（`:255`，这里传入 `num_warps`）→ `add_coalesce` → `add_f32_dot_tc` → `add_plan_cta` → `add_remove_layout_conversions` → `add_optimize_thread_locality` → `add_accelerate_matmul` → `add_remove_layout_conversions`（第二次）→ `add_optimize_dot_operands` → `add_optimize_descriptor_encoding` → `add_loop_aware_cse`。之后按 GPU 代际分叉：

**sm80/sm89 分支**（`compiler.py:268-277`）：`add_fuse_nested_loops` → canonicalizer → `add_triton_licm` → canonicalizer → `add_combine_tensor_select_and_if` → `add_hopper_warpspec(pm, opt.num_stages, ...)`（`:274`）→ `add_assign_latencies(pm, opt.num_stages)` → `add_schedule_loops` → **`add_pipeline(pm, opt.num_stages, ...)`**（`:277`）。

**sm100+ 分支**（`:278-293`）：多了 tensor memory 一族（`add_optimize_accumulator_init`、`add_hoist_tmem_alloc`、`add_promote_lhs_to_tmem`），水线由 `add_warp_specialize(pm, opt.num_stages)` 加 `add_pipeline` 组合完成，再 `add_optimize_partition_warps` 收尾，这就是 Blackwell 的 warp-specialization 路线。

**更早的架构**只剩一个 `add_triton_licm`（`:295`）：不水线。

尾段公共序列再过一遍 canonicalizer、`add_prefetch`、`add_optimize_dot_operands`、`add_coalesce_async_copy`、`add_tma_lowering`（仅 sm90+，`:303`）、`add_fence_insertion`、`add_lower_mma`、sccp/cse 等（`:296-314`）。

所以 `num_stages` 的作用点被精确框定：它作为参数进入 `add_hopper_warpspec`/`add_warp_specialize`/`add_assign_latencies`/`add_pipeline` 四个 pass（`compiler.py:274-277`、`:285-288`），对 TTIR、对 `make_llir` 之后的一切都没有影响。参数的传递路径也干净：`CUDAOptions` 的字段默认 `num_warps: int = 4`、`num_stages: int = 3`（`compiler.py:107-109`），用户 kwargs 由 `create_function_from_signature` 生成的 binder 收集（`runtime/jit.py:391`、`:426`），`run` 里经 `_pack_args` 进 `parse_options`（`jit.py:673`、`710`）。

顺带回答一个常见误解：`num_stages` 默认值 3 是 **选项对象的默认**（`compiler.py:109`），不是所有 kernel 的实际行为：不在水线分叉里的架构（pre-Ampere）给它也无用。

## 五、LLVM→PTX→cubin：两条工具链

`make_llir` 之后 MLIR 已经降到 LLVM dialect，`make_ptx` 用 LLVM 的 NVPTX 后端出汇编（`translate_to_asm`，flags 里有 `nvptx-mad-wide-opt`，`compiler.py:441-442`），目标三元组 `nvptx64-nvidia-cuda`。ptxas 的选择有代际分支：`get_ptxas(arch)` 对 `arch >= 100` 返回 `knobs.nvidia.ptxas_blackwell`，其余返回 `knobs.nvidia.ptxas`（`compiler.py:34-35`；env 名见 `knobs.py:491-492`）。Blackwell 用独立的 ptxas，两者可以并存。capability 相关的行为差异集中在 `parse_options`（`:188-199`：sm89+ 支持 `fp8e4nv`、sm90 的 `max_num_imprecise_acc` 默认 `2**30`、`num_ctas > 1` 需要 sm90+）与上述水线分叉，sm90 的目标三元组还带 `a` 后缀（`sm_90a`，`compiler.py:101`）。

## 六、specialization 与缓存键：两个超出直觉的事实

**第一，参数 specialization 已沉到 C++。**Python 侧只剩 `from triton._C.libtriton import native_specialize_impl`（`runtime/jit.py:22`、`:439`），float/bool 参数不做运行期 specialize（`jit.py:412-414`），`do_not_specialize` 的白名单仍在 Python（`jit.py:753-754`）。属性解析 `parse_attr` 只识别 `"D"` 标记并转成 `[["tt.divisibility", 16]]`（`backends/compiler.py:75-80`）。**整个 Python 树里没有 `equal_to_1`**。广为流传的「参数等于 1 会触发重编译」在 3.6 的 Python 层找不到证据；它的判定逻辑（如果还在）在 `libtriton` 二进制里，本文口径下无法证实或证伪，引用时建议改说「除 16 对齐以外的特化规则在 C++ 侧」。

**第二，缓存键连自己都哈希。**编译缓存键五段拼接（`compiler/compiler.py:246-247`）：

```python
key = f"{triton_key()}-{src.hash()}-{backend.hash()}-{backend_options.hash()}-{str(sorted(env_vars.items()))}"
```

其中 `triton_key()`（`runtime/cache.py:271-304`）对 `__version__`、`compiler/` 与 `backends/` 与 `language/` 下的**每一个 .py 文件**、以及 `_C/libtriton` 二进制逐一 sha256。换句话说，改包里任意一个 py 文件（或重装了小版本）会让全部 kernel 缓存失效。这不是 bug，是刻意的正确性设计。缓存目录默认 `~/.triton/cache`（`knobs.py:343`、`:347`、`:352-353`，可用 `TRITON_CACHE_DIR` 覆盖），键做 base32 后当子目录名（`runtime/cache.py:248`），命中时直接从 `.json` 元数据恢复 `CompiledKernel`（`compiler/compiler.py:262-276`）。

## 七、发射：kernel[grid] 到 cuLaunchKernelEx

调用链四跳：

1. `kernel[grid](args)` 是语法糖：`KernelInterface.__getitem__` 返回 `lambda: self.run(grid=grid, ...)`（`runtime/jit.py:364-367`）；
2. `JITFunction.run` 完成 binder、specialization、缓存查询与（必要时）编译后，调用 `kernel.run(grid_0, grid_1, grid_2, stream, kernel.function, kernel.packed_metadata, ...)`（`jit.py:744-745`）；
3. `CompiledKernel` 首次发射时 `_init_handles` 加载二进制并构建 launcher（`compiler/compiler.py:436-466`）；
4. launcher 是**现场生成的 C 代码**：`make_launcher`（`backends/nvidia/driver.py:682`，模板在 `:127`）按签名拼出 C 文件、编译成模块，里面通过 `dlsym` 取 `cuLaunchKernelEx` 并调用（`driver.py:306`、`:376`）。

注意最后一跳是 `cuLaunchKernelEx` 而不是 `cuLaunchKernel`：cluster（`num_ctas > 1`）、PDL、cooperative grid 这些属性全靠 `CUlaunchAttribute` 数组传进去（`driver.py:338-364`），老 API 装不下。源码里还留着一句工程师注释：`// num_ctas == 16 is non-portable. Does work for H100 and B200 tho`（`driver.py:366`）。

## 八、实测：五阶段产物与 num_stages 三档对照

![num_stages 的物理含义：K 维循环的流水重叠。ns=1 搬运与计算串行；ns=3 搬运提前 2 拍与计算重叠（async_copy=6、cp.async=32、shared 96KB）；ns=5 在途更深（async_copy=10、cp.async=52、shared 160KB）；段数 = 用 shared 内存换流水](img/triton-02-num-stages.png)

实测环境：sm80 数据中心 GPU（torch 2.11.0+cu130 + Triton 3.6.0，kernel 走 jit 正常路径），对照对象是 128×128×64 的教程形态 matmul（K=1024，fp16，`num_warps=8`），`num_stages` 三档各编译一次。

**五阶段产物全套**（`TRITON_CACHE_DIR` 下，与第二节一一对应）：

| 文件 | 阶段 |
| --- | --- |
| `mm_tut.source` | AST 源码存档（`compiler.py:313`） |
| `mm_tut.ttir` / `.ttgir` / `.llir` / `.ptx` | 四个 IR 阶段产物 |
| `mm_tut.cubin` | ptxas 产物 |
| `mm_tut.json` + `__grp__mm_tut.json` | 元数据 |
| `__triton_launcher.cpython-312-x86_64-linux-gnu.so`、`cuda_utils.so` | 首次发射时现场编译的 launcher（第七节的 `make_launcher` 产物） |

**`num_stages` 三档对照**（核心数据）：

| `num_stages` | ttgir 行数 | ttgir `async_copy` | PTX `cp.async` |
| --- | --- | --- | --- |
| 1 | 191 | 0 | 0 |
| 3 | 252 | 6 | 32 |
| 5 | 295 | 10 | 52 |

`ns=1` 的循环体是朴素的 `tt.load → ttg.local_alloc → ttg.local_load → tt.dot`；从 `ns=3` 起，两处 global load 被替换为 `ttg.async_copy_global_to_local` 且按段数复制：2 个 load × 段数 = async_copy 数（3 档 6 个、5 档 10 个），落到 PTX 就是 32 与 52 条 `cp.async`。这就是 `num_stages` 的物理含义：把 K 维循环的 global→shared 搬运提前发射、与 `tl.dot` 重叠成 `num_stages` 级流水，段数越多、在途数据越多、shared memory 占用也越大。对拍：与 `torch.matmul`（fp16，允许 fp16 归约）最大绝对误差 153，量级与 fp16 归约精度一致。

**一个直编注意事项**：本文的对照走 jit 正常路径；若改用 `ASTSource` + `compile()` 裸编译同一个 kernel，`num_stages` 三档产物字节级一致、水线完全不动：MLIR dump 显示 `add_assign_latencies` 标注数为 0，水线器直接放弃。specialize 上下文（divisibility 等 attrs）由 jit 的 binder 在真实调用时生成（`runtime/jit.py:391`、`:710`），裸编译不补全这些信息就得不到真实产物。做编译器实验请走 jit 路径。

## 参考与链接

- OpenAI Triton 仓库：[openai/triton](https://github.com/openai/triton)（本文源码基线 3.6.0）
- Triton 入门与写法对比（本仓）：[27 篇 Triton 入门](../02_cuda/27_triton_intro_vs_cuda.md)
- AI 生成 kernel 视角（本仓）：[03 篇 AI 生成 GPU kernel 现状](03_ai-kernel-generation.md)
- GEMM 优化阶梯（手写参照系，本仓）：[25 篇 GEMM 优化阶梯](../02_cuda/25_gemm_optimization_ladder.md)

## 源文件索引

| 文件 | 关键内容 | 引用点 |
| --- | --- | --- |
| `triton/__init__.py` | 版本串 3.6.0 | `:2` |
| `triton/runtime/jit.py` | `jit` 装饰器、`JITFunction`、binder、specialization、缓存键合成 | `:599`、`:886`、`:923-932`、`:364-367`、`:695-745`、`:391-426`、`:563-584`、`:753-754` |
| `triton/compiler/compiler.py` | `compile` 总入口、`ASTSource`、五阶段产物落盘、缓存命中、`CompiledKernel` | `:52-81`、`:226`、`:243-276`、`:313-325`、`:436-477` |
| `triton/compiler/code_generator.py` | `CodeGenerator` 与 `visit_Call` 三分发 | `:290`、`:1334-1388` |
| `triton/backends/nvidia/compiler.py` | `CUDAOptions`、`add_stages`、`make_ttir/make_ttgir/make_llir/make_ptx/make_cubin`、capability 分叉 | `:106-109`、`:188-199`、`:230-316`、`:339-461`、`:537-546` |
| `triton/backends/nvidia/driver.py` | `CudaLauncher`、`make_launcher`、`cuLaunchKernelEx` | `:127`、`:306`、`:338-376`、`:674-714` |
| `triton/backends/compiler.py` | `parse_attr`（divisibility 16） | `:75-80` |
| `triton/runtime/cache.py` | 缓存目录、`triton_key` 逐文件哈希 | `:51`、`:246-248`、`:271-304` |
| `triton/runtime/autotuner.py` | `Autotuner.run`、逐 config benchmark、best config 落盘 | `:212-245`、`:128-168`、`:170-210` |
| `triton/knobs.py` | env 开关的描述符组织（`TRITON_HOME`/`TRITON_CACHE_DIR`/ptxas 选择） | `:343-353`、`:488-492` |
| `triton/testing.py` | `do_bench`（CUDA event 计时） | `:127-167` |
| `triton/language/core.py` | `__triton_builtin__` 标记 | `:21` |
