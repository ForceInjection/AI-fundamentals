# torch.compile 深拆：一行装饰器到 Triton kernel 的完整链路

> **元信息**：核对日期 2026-12-18。源码基线：PyTorch 2.12.0（git `7661cd9c6b841b62b7f411aa52ec51f05457263b`，本机安装树逐文件核对，所有断言带 `file:line`）。实测两套口径：本机 CPU（torch 2.12.0 同源）与 sm80 数据中心 GPU（torch 2.11.0+cu130 + Triton 3.6.0，与源码基线差一个小版本，GPU 数字仅用于三档 mode 的行为对照）。C++ 实现细节（`libtorch_cuda` 内部）不在本文口径内。

## 结论先行

`torch.compile` 是两段式：Dynamo 负责「把 Python 执行 traces 成 FX 图」，Inductor 负责「把 FX 图变成融合后的 Triton/C++ kernel 与一个调用它们的 wrapper」。本文按 2.12.0 源码拆完整链路，顺带核对出四个常见说法的错误：`torch.compile` 的真身不在 `torch/_compile.py`（那里只有 60 行）；`mode="default"` 不设置任何配置项（选项表里就是空 dict）；`triton.cudagraphs` 默认是 False，只有 `reduce-overhead`/`max-autotune` 才打开；Inductor 生成的 pointwise kernel 默认 `num_stages=1`；3 只是 GEMM 模板的后端默认。实测给了一组同样反直觉的数字：GPU 上 default 只比 eager 快 13.5%，reduce-overhead 再快一点（−16.7%），而 max-autotune 花了 22 秒子进程调参之后与 default 持平。三档的收益结构，比开关列表复杂。

## 一、eager 的三重开销

一段普通的 PyTorch 前向，每个算子都要：Python 层分发一次（autograd 引擎记账）、单独发射一次 kernel（launch 开销）、数据在算子边界上落地（中间张量写回显存）。GPU 算得快，喂不满；融合与减发射是两条经典的提速路，`torch.compile` 把这两件事交给编译器自动做，用户只加一行装饰器。

它解决不了第三件事：计算本身的天花板。roofline 的两个天花板（算力与带宽）不由编译器移动，这也是第七节 CPU 实测「三档打平」的伏笔。

## 二、两段式架构：Dynamo 与 Inductor 的接线

![torch.compile 两段式链路：用户 Module 经 torch.compile 进入 Dynamo 捕图（break 处切子图回 eager），FX 子图交 compile_fx，经 GraphLowering、Scheduler 融合、codegen 生成 wrapper 与 Triton kernel，async_compile 子进程编译执行；三档 mode 的差异只是开关（default 空、reduce-overhead 开 cudagraphs、max-autotune 加调参）](img/inductor-01-two-stage.png)

用户入口在 `torch/__init__.py:2600`（两个 overload 在 `:2573`、`:2587`），签名：

```python
def compile(
    model: _Callable[_InputT, _RetT] | None = None,
    *,
    fullgraph=False, dynamic=None, backend="inductor", mode=None, options=None, name=None, disable=False, ...
)
```

`backend` 默认值逐字是 `"inductor"`（`torch/__init__.py:2605`）。常见文章写「入口在 `torch/_compile.py`」；该文件全文 60 行、只有 `_disable_dynamo`，与 `compile` 无关。

字符串到实现的接线分三步：`compile` 委托 `torch._dynamo.optimize`（`_dynamo/eval_frame.py:1523`，backend 默认值在这里再次出现）→ backend 字符串经 `_dynamo/backends/registry.py:119` 的 `lookup_backend` 从注册表解析 → `_dynamo/backends/inductor.py:19` 的 `@register_backend def inductor(...)` 内部 `from torch._inductor.compile_fx import compile_fx`（`:33`），完成交接。

Inductor 侧的总入口是 `_inductor/compile_fx.py:2637` 的 `compile_fx(model_, example_inputs_, ...)`，docstring 逐字：`Main entry point for compiling given FX graph.`。真正的 codegen 与编译落在 `compile_fx_inner`（`compile_fx.py:787`）。

## 三、从 FX 图到 kernel：GraphLowering、Scheduler 与三引号里的 Triton

`_inductor/graph.py:356` 定义 `class GraphLowering(torch.fx.Interpreter)`：逐节点解释 FX 图，把每个算子降为 Inductor IR 的 operation；随后 `graph.py:2545` 把 operations 交给调度器：

```python
self.scheduler = Scheduler(self.operations)
```

融合与切 kernel 的核心在 `_inductor/scheduler.py:3070` 的 `Scheduler` 类，docstring 逐字：

```python
A Scheduler is a graph of BaseSchedulerNodes. It is responsible for
optimizations such as fusion, reorder, and graph partition.
```

节点体系：`BaseSchedulerNode`（`:539`）、`SchedulerNode`（`:1536`）、`FusedSchedulerNode`（`:1924`）等，可融合的算子被并成 `FusedSchedulerNode`，一个融合组生成一个 kernel。

codegen 最终产物是一个 Python 文件。`_inductor/codegen/wrapper.py:1223` 起生成外层 wrapper（注释逐字：`Generate outer wrapper in Python that calls the kernels.`），开头是固定绑定（`wrapper.py:1382-1399`）：`assert_size_stride`、`empty_strided_cuda`、`AsyncCompile()`、`extern_kernels`；Triton kernel 的源码以三引号字符串内嵌进 wrapper，由 `async_compile.triton(...)` 异步编译（`wrapper.py:2953` 逐字：`compile_wrapper.writeline(f"async_compile.triton({name!r}, '''")`）。序列化到 FX 缓存的载体是 `_inductor/output_code.py:461` 的 `CompiledFxGraph`，持有 `source_code` 字段。

两条后端路径在 2.12 并存：GPU 走 Triton，CPU 生成 C++/OpenMP（`_inductor/codegen/cpp.py:5717` 起，逐字含 `#pragma omp parallel`）；把 Python wrapper 也换成 C++ 的 `cpp_wrapper` 默认关闭（`config.py:196`，env `TORCHINDUCTOR_CPP_WRAPPER`）。还有一层更早的改写：`_inductor/fx_passes/post_grad.py:114` 的 `post_grad_passes` 做 pattern matching，比如 `mm_plus_mm`（`:884-892`）把两个相邻 matmul 融成一次 `bmm`，同目录还有 `pad_mm.py`、`b2b_gemm.py` 等。

生成 kernel 的默认超参有个易错点：pointwise/reduction 的启发式默认 `num_stages=1`（`_inductor/runtime/triton_heuristics.py:2660-2666`），`num_warps` 按元素数动态计算且在大张量上抬到至少 4（`:2729-2740`）；「3」是 GEMM 模板的后端默认（`_inductor/utils.py:2882-2884`：CUDA 3、HIP 2），不能一概而论。

## 四、三种 mode 的真实差异

![三档 mode 对照：default 空 options 纯融合（0.923 ms）、reduce-overhead 开 cudagraphs 包执行（0.889 ms）、max-autotune 子进程逐候选调参 22.4 秒（0.918 ms），基线 eager 1.067 ms；三档的差别是拿什么换什么](img/inductor-02-modes.png)

mode 的选项表在 `_inductor/__init__.py:337` 的 `list_mode_options`，应用点在 `torch/__init__.py:2444-2447`。逐项（逐字）：

| mode | 实际选项 |
| --- | --- |
| `default` | `{}`（什么都不设置） |
| `reduce-overhead` | `{"triton.cudagraphs": True}` |
| `max-autotune-no-cudagraphs` | `{"max_autotune": True, "coordinate_descent_tuning": True}` |
| `max-autotune` | `{"max_autotune": True, "triton.cudagraphs": True, "coordinate_descent_tuning": True}` |

三个事实：`default` 在应用处被直接跳过（`if mode and mode != "default"`）；`triton.cudagraphs` 的 config 默认是 False（`config.py:1663`，env `TORCHINDUCTOR_CUDAGRAPHS`），只有 mode 或显式 options 打开；`coordinate_descent_tuning` 同样默认 False（`config.py:732`）。

**reduce-overhead 的实现**是 `_inductor/cudagraph_trees.py` 的 `CUDAGraphTreeManager`（`:2016`，配套 `CUDAGraphNode` `:858`、`TreeManagerContainer` `:222`）：用「树」管理多组 CUDA Graph，处理 warmup、重捕获与输入拷贝。**max-autotune 的实现**是真刀真枪的子进程基准：`_inductor/autotune_process.py:79` 的 `TuningProcess`（docstring：`Class to launch and interact with a benchmarking subprocess.`，`Popen` 在 `:165`），候选 kernel 在隔离进程里计时；选择逻辑在 `_inductor/select_algorithm.py:3671` 的 `AlgorithmSelectorCache`，`benchmark_choices`（`:4813`）逐候选计时取最优，最优配置另落盘（`runtime/autotune_cache.py:190`）。这就是 max-autotune 首次编译慢的原因：它在编译期替你跑了一个小型调参任务。

## 五、缓存与并行编译

Inductor 的缓存分三层，键的构成决定了「什么变了要重编译」：

1. **FX 图缓存**：`fx_graph_cache` 默认 True（`config.py:109`），键由 `FxGraphHashDetails(gm, example_inputs, fx_kwargs, inputs_to_check)` 哈希而来（`codecache.py:868`、`:1121`）；远程缓存默认关（`config.py:122`）。
2. **autotune 缓存**：`autotune_local_cache` 默认 True（`config.py:139`），键 = `torch_key + backend_hash + configs_hash + salt` 的 sha256（`runtime/autotune_cache.py:216-217`）。经典的 `TritonCodeCache` 类在 2.12 的 `_inductor` 里已不存在，Triton 产物缓存并入 `CachingAutotuner`（`runtime/triton_heuristics.py:322`）与 `AutotuneCache` 体系。
3. **并行编译**：`compile_threads` 默认 `min(32, cpu_count)`（`config.py:1262`，env 可覆盖），由 `async_compile.py:234` 的 `AsyncCompile` 用线程池（C++）与子进程池（Triton）执行（`:276-277`）。

## 六、动态 shape 与 graph break

Dynamo 遇到无法静态化的语句（print、数据相关分支）就断图：每个断点产出独立 FX 子图，各自走 `compile_fx`（`_dynamo/output_graph.py:1824` 的 `compile_subgraph`），子图之间由 Dynamo 生成的 resume 函数在 eager 衔接（`_dynamo/resume_execution.py:299` 的 `ContinueExecutionCache`，注释：`If is_resume - this codegen is for a resume function`）。

动态 shape 的代价体现在生成的 kernel 里：size 不再是常量而是运行时参数，`_inductor/codegen/triton.py:6015` 附近有一段开发者注释（逐字）：`# TODO(jansel): if there are constants, we shouldn't bother passing them as args`。符号 size 表达式由 `sizevars.py:89` 的 `SizeVarAllocator` 管理，还可能引入间接索引（`triton.py:342` 的 `has_indirect`）；dynamic 专属的 heuristic 分支注释直说代价（`runtime/triton_heuristics.py:3487-3488`）：`# Dynamic shapes introduce a lot register pressure for indexing`。wrapper 里则插入 `assert_size_stride`（`wrapper.py:1212`）守卫布局。

## 七、实测：CPU 三档打平，GPU 三档分层

本机（8 核 CPU，torch 2.12.0 同源）跑一个三层 GELU-MLP（batch 64、d 512，`eval` 态，200 次前向均值）：

| 口径 | 延迟 |
| --- | --- |
| eager | 2.075 ms |
| `torch.compile`（default） | 2.137 ms |
| `mode="max-autotune-no-cudagraphs"` | 2.176 ms |

两个结论。其一，**小模型 CPU 上三档打平甚至略慢**：编译收益来自融合与减发射，这个 workload 的 kernel 已经足够少，收益盖不过 wrapper 开销，「加了 compile 就快」是有适用域的。其二，运行时读出的 config 默认值与源码逐一互证：`fx_graph_cache=True`、`compile_threads=8`（正是 `min(32, 8)`）、`cpp_wrapper=False`、`triton.cudagraphs=False`。graph break 演示正常：函数里夹一个 `print`，编译照常完成、副作用照常执行，缓存里留下 6 个生成的 `.py`（wrapper 头部含 `AOT ID` 与 `AsyncCompile` 绑定）。

**GPU 三档对照**（sm80 数据中心 GPU，torch 2.11.0+cu130 + Triton 3.6.0；同款 MLP 放大到 batch 256、d 1024，`no_grad`，300 次前向均值）：

| 口径 | 延迟 | 相对 eager |
| --- | --- | --- |
| eager | 1.067 ms | — |
| `default` | 0.923 ms | −13.5% |
| `reduce-overhead` | 0.889 ms | −16.7% |
| `max-autotune-no-cudagraphs` | 0.918 ms | −14.0% |

三点观察。其一，default 的收益全部来自融合：这个 workload 只生成了 3 个 Triton kernel（缓存里 `async_compile.triton` 调用数 3），把 6 个算子并成 3 组。其二，reduce-overhead 靠 cudagraphs 再省一点 launch 开销，kernel 数越少的 workload 这部分越薄。其三，max-autotune 的日志值得原样一看：它花了 22.4 秒对 22 个 GEMM 候选做子进程基准：

```text
SingleProcess AUTOTUNE benchmarking takes 22.4438 seconds and 0.0002 seconds
precompiling for 22 choices
  triton_mm_46 0.6963 ms 28.5% ACC_TYPE='tl.float32', ALLOW_TF32=False,
    BLOCK_K=32, BLOCK_M=64, BLOCK_N=64, EVEN_K=True, GROUP_M=8,
    USE_FAST_ACCUM=False, num_stages=2, num_warps=4
```

最优配置（`BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, num_stages=2`）确实比默认表快，但折算到整个 workload，收益被小 GEMM 摊薄，最终与 default 持平。缓存盘点：`TORCHINDUCTOR_CACHE_DIR` 下共 120 个生成的 `.py`。

## 八、什么时候别用

按第六节的机制反推失效清单：函数里 Python 副作用密集（逐条断图，eager 反而省心）；shape 每步都变（动态 shape 让 kernel 带符号索引、寄存器压力上升，还可能反复重编译）；依赖大量不可融合的自定义 op（各自 fallback，融合机会趋零）；首次编译延迟敏感（max-autotune 的子进程调参是一次性大成本，服务冷启动要算进去）。

反过来，静态 shape、算子链条长、算力喂不满的训练前向，是它的主场。

## 参考与链接

- PyTorch 仓库：[pytorch/pytorch](https://github.com/pytorch/pytorch)（本文源码基线 2.12.0）
- torch.compile 教程：[torch_compile_tutorial](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)
- Triton 编译器栈深拆（本仓姊妹篇）：[05 篇 num_stages 到底调了什么](05_triton_compiler_stack.md)
- 手写 vs 编译器决策轴（本仓）：[01 篇 launch、occupancy、overlap](01_kernel-compiler-megakernel.md)
- kernel 间边界的链接器路线（本仓）：[02 篇 PipeLink 调研](02_pipelink.md)

## 源文件索引

| 文件 | 关键内容 | 引用点 |
| --- | --- | --- |
| `torch/__init__.py` | `compile` 入口与签名、mode 应用 | `:2573-2605`、`:2600`、`:2444-2447` |
| `torch/_dynamo/eval_frame.py` | `optimize` 与 backend 默认值 | `:1523` |
| `torch/_dynamo/backends/registry.py` | backend 字符串注册表与查找 | `:86`、`:119` |
| `torch/_dynamo/backends/inductor.py` | inductor backend 接线 | `:19-33` |
| `torch/_inductor/compile_fx.py` | `compile_fx` / `compile_fx_inner` | `:2637`、`:787` |
| `torch/_inductor/graph.py` | `GraphLowering`、调度器衔接 | `:356`、`:2545` |
| `torch/_inductor/scheduler.py` | `Scheduler` 融合/重排/切分 | `:3070-3074`、`:539`、`:1536`、`:1924` |
| `torch/_inductor/codegen/wrapper.py` | Python wrapper 生成、kernel 三引号内嵌 | `:1223-1224`、`:1382-1399`、`:2953`、`:1212` |
| `torch/_inductor/output_code.py` | `CompiledFxGraph` | `:461` |
| `torch/_inductor/fx_passes/post_grad.py` | post-grad pattern matching（`mm_plus_mm`） | `:114`、`:884-892` |
| `torch/_inductor/cudagraph_trees.py` | `CUDAGraphTreeManager` | `:2016`、`:858`、`:222` |
| `torch/_inductor/autotune_process.py` | `TuningProcess` 子进程基准 | `:79-81`、`:165`、`:262` |
| `torch/_inductor/select_algorithm.py` | `AlgorithmSelectorCache.benchmark_choices` | `:3671`、`:4813` |
| `torch/_inductor/config.py` | 关键开关默认值 | `:109`、`:122`、`:139`、`:196`、`:732`、`:1262`、`:1663` |
| `torch/_inductor/codecache.py` | `FxGraphHashDetails`、PCH | `:868`、`:1121` |
| `torch/_inductor/runtime/autotune_cache.py` | autotune 缓存键与落盘 | `:190`、`:216-217` |
| `torch/_inductor/async_compile.py` | `AsyncCompile` 线程池/子进程池 | `:234-235`、`:276-277` |
| `torch/_dynamo/output_graph.py` | `compile_subgraph` | `:1824-1831` |
| `torch/_dynamo/resume_execution.py` | resume 函数 | `:58`、`:299` |
| `torch/_inductor/codegen/triton.py` | 动态 shape 参数化、间接索引 | `:342`、`:6015-6018` |
| `torch/_inductor/sizevars.py` | `SizeVarAllocator` | `:89` |
| `torch/_inductor/runtime/triton_heuristics.py` | 启发式默认值、dynamic 分支、`CachingAutotuner` | `:2660-2666`、`:2729-2740`、`:3485-3488`、`:322` |
| `torch/_inductor/utils.py` | GEMM 模板 num_stages 后端默认 | `:2882-2884` |
| `torch/_inductor/template_heuristics/triton.py` | GEMM 默认配置表 | `:263` |
| `torch/_inductor/codegen/cpp.py` | CPU OpenMP 路径 | `:5717-5719` |
