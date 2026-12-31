# 课程目录

收录 `02_gpu_programming` 体系内值得单独建档的外部课程。建档标准：有一条完整主线（系统视频课或成规模的题库/项目），值得逐章导读并配手绘图。整体路径规划见 [CUDA 学习课程体系](cuda-learning-path.md)，本目录的每一篇档案都标注自己在路径中的位置。

## 已建档

| 课程                                                                                              | 形式                    | 路径位置       | 档案                                                       |
| ------------------------------------------------------------------------------------------------- | ----------------------- | -------------- | ---------------------------------------------------------- |
| [FreeCodeCamp CUDA 课](https://github.com/Infatoshi/cuda-course)（Infatoshi/cuda-course，4,192★） | 约 12h 视频 + 11 章代码 | Stage 0–1 主线 | [freecodecamp-cuda-course.md](freecodecamp-cuda-course.md) |

## 待建档候选

按学习路径中的重要度排序，节奏视需要推进：

- [gpu-mode/lectures](https://github.com/gpu-mode/lectures)（7.1k★，59 讲 + reference-kernels 排行榜）：Stage 3 主力；量大，宜按专题分篇而非单篇全吞
- [xlite-dev/LeetCUDA](https://github.com/xlite-dev/LeetCUDA)（12.2k★，200+ kernel 梯度题库）：Stage 3 题库主力
- freeCodeCamp [H100 CUDA 课](https://www.freecodecamp.org/news/cuda-programming-for-nvidia-h100s)（约 24h，10 lesson）：Stage 4 架构收尾
- [siboehm/SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA)（11 级打穿）：单专题，适合以「复跑打穿记录」形式建档
- [srush/GPU-Puzzles](https://github.com/srush/GPU-Puzzles)（14 题入门谜题）：体量小，倾向并入其他档案而非单独建档

## 与本仓自研内容的关系

课程档案教的是「外部资源怎么学」；[02_cuda 的 21 篇系列](../02_cuda/README.md)与 [03_tilelang](../03_tilelang/README.md)、[06_quant_gemm](../06_quant_gemm/README.md) 是本仓自研的中文深读线，两者在学习路径的每个阶段互为对照，分工见 [路径文档第一节](cuda-learning-path.md)。
