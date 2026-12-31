# 2026 足迹

本仓 2026 年度创作足迹的可视化：752 篇新增文章、813 次提交、六条主题线（推理与 KV / 课程讲义 / Agent 系统 / GPU 与 NPU 编程 / 集群与存储 / 理论与其他）。

| 产物                                             | 说明                                                                                                                                                    |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [footprint-2026.html](footprint-2026.html)       | 交互版：逐月生长动画 + 里程碑字幕（5 月昇腾 CANN 量化 75 篇、10 月 KV Cache 八讲、11 月 SOSP 精读季、12 月 OSDI '26 与深拆月），可播放/暂停、点月份跳转 |
| [img/footprint-2026.gif](img/footprint-2026.gif) | 960 宽循环 GIF，README 嵌入用                                                                                                                           |

## 数据口径

统计自 `git log --since=2026-01-01 --diff-filter=A --name-only -- '*.md'`（当月新增的 Markdown 文件，含各目录 README 与 references 精读笔记），按顶级目录归入六条主题线；提交数为同期 `git log --oneline` 计数。2 月为春节淡月（9 篇）。统计截至 2026-12-30（6dc7a47），12 月含 OSDI 精读补完、KDA 与 WrenAI/SQLBot 深拆、机制线六系统精读、MPS 深拆。

## 重新生成

```bash
# GIF：逐帧截图后合成（依赖 headless Chrome + ffmpeg）
for f in $(seq 0 14); do
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless \
    --screenshot=frame-$f.png --window-size=2160,1680 --virtual-time-budget=15000 \
    "file://$PWD/footprint-2026.html#f=$f"
done
# GIF：逐帧时长与播放节奏一致（重要月长、淡月短），用 ffconcat 清单控制
cat > list.txt <<'LIST'
ffconcat version 1.0
file 'frame-0.png'
duration 0.5
file 'frame-1.png'
duration 0.9
file 'frame-4.png'
duration 0.9
file 'frame-5.png'
duration 1.5
file 'frame-10.png'
duration 1.4
file 'frame-11.png'
duration 1.5
file 'frame-12.png'
duration 1.3
file 'frame-13.png'
duration 0.6
file 'frame-14.png'
duration 2.0
file 'frame-14.png'
duration 0.1
LIST
# （完整清单含全部 15 帧，时长对应 durations 数组；此处节选关键帧）
ffmpeg -f concat -safe 0 -i list.txt -vf "scale=960:-1" -loop 0 raw.gif
ffmpeg -i raw.gif -filter_complex "[0:v]split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=2" img/footprint-2026.gif
```
