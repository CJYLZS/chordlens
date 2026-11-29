# ChordLens — 本地 GPU 音乐旋律·节奏·和弦分析与多声部五线谱学习工具

基于 GPU 加速的 MIR（音乐信息检索）分析管线 + React + OpenSheetMusicDisplay（OSMD）五线谱交互式学习界面，支持人声歌曲与纯音乐/交响乐的自动分析、多声部旋律转谱与和弦/转位识别。

## 核心能力

- **两阶段高精度声部分离**：
  - **Stage 1**：`BS-RoFormer`（`audio-separator` CUDA）高保真分离人声与纯伴奏，辅以帧级静音门控，彻底消除前奏/间奏乐器串扰。
  - **Stage 2**：`HTDemucs-6s` 对纯伴奏进一步拆分 **弦乐（Strings）**、**钢琴（Piano）** 与 **低音（Bass）** 声部。
- **弹性节拍与小节规整**：
  - 基于 `beat_this`（CPJKU）提取精确的 Beat / Downbeat，结合节拍去抖补全、拍号推断与 **1D Viterbi 相位追踪**，消除异常碎小节并适配交响乐变速（Rubato）。
- **和弦、转位与调性级数分析**：
  - `BTC-Transformer`（170 类大词表，含 CQT-HMM 兜底）+ 基于分离低音轨的 **Bass-Aware 转位/斜杠和弦检测**（识别如 `B/D#`、`F#7/E`、`Dm/F` 等一转/二转/三转/斜杠和弦）+ Krumhansl-Schmuckler 调性估计与 `music21` 罗马数字级数。
- **专精多声部转谱与规范五线谱生成**：
  - **人声 / 弦乐**：`FCPE`（`torchfcpe`）10ms 高精度 F0 追踪 + 颤音中值平滑 + 八度跳变抑制 + 乐句连音桥接。
  - **钢琴双手大谱表**：`Transkun V2` 钢琴转谱 + 和弦约束右手柱式织体（高音谱表）与左手根音/五度/八度低音骨架（低音谱表）。
  - **规范 MusicXML 制谱**：按 4/4 中线与和弦落点自动切分时值、显式规范连杠（Beaming），导出单声部谱与多声部合谱 Lead Sheet MusicXML。
- **Web 交互式学习界面**：
  - **五线谱视图**：OSMD SVG 渲染，固定 4 小节/行对齐、和弦基线对齐防重叠，支持 **合谱 / 人声 / 弦乐 / 钢琴** 声部切换、缩放、MusicXML 导出与播放光标同步。
  - **和弦网格视图**：4 小节/行和弦网格，高亮显示转位低音与转位徽标，支持单击跳转、Shift+单击设置 A-B 区间循环。
  - **多轨学习播放器**：支持 **原曲 / 人声 / 弦乐 / 钢琴 / 纯伴奏** 无缝切换与 `0.5x–1.0x` 变速不变调播放。

## 环境要求

- Python 3.11+（推荐使用 `uv` 管理虚拟环境）
- NVIDIA GPU + CUDA（推荐 8GB+ 显存，已在 RTX 4070 Ti SUPER 16GB 验证）
- Node.js 20+ & `ffmpeg`（需在系统 PATH 中）

## 启动方式

### 1. 安装依赖

```powershell
# 后端
cd backend
uv sync

# 前端
cd ../frontend
npm install
```

### 2. 启动后端（FastAPI，端口 8010）

```powershell
cd backend
uv run uvicorn app.main:app --host 127.0.0.1 --port 8010 --reload
```

### 3. 启动前端（Vite React，端口 5173）

```powershell
cd frontend
npm run dev
```

打开浏览器访问 `http://127.0.0.1:5173`。可将本地测试音频放入 `data/` 目录，或在页面直接上传音频文件。

### 4. 命令行直接分析音频（可选）

```powershell
cd backend
uv run python scripts/run_cli.py ../data/your_song.flac
```
