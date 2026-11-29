<div align="center">

# ChordLens

**本地 GPU 加速的音乐旋律·节奏·和弦分析与多声部五线谱学习工具**

[English](./README.md) | 简体中文

</div>

---

ChordLens 是一款基于 **FastAPI + PyTorch CUDA** 与 **React + OpenSheetMusicDisplay (OSMD)** 构建的本地 GPU 音乐信息检索（MIR）与乐谱学习 Web 应用。支持流行人声歌曲、纯音乐与交响乐的自动分析，可完成高精度声部分离、弹性节拍规整、转位/斜杠和弦识别、多声部旋律及钢琴双手大谱表转谱，并以整齐的每行 4 小节 Lead Sheet 五线谱配合多轨播放器辅助扒谱与学习。

## 核心能力

- **两阶段高精度声部分离**
  - **Stage 1**：`BS-RoFormer`（`audio-separator` CUDA）高保真分离人声与纯伴奏，辅以帧级静音门控，彻底消除前奏/间奏乐器串扰。
  - **Stage 2**：`BS-RoFormer-SW`（6 轨，MVSEP 钢琴 SDR ~7.8 dB，含 `HTDemucs-6s` 兜底）对纯伴奏进一步拆分 **弦乐（Strings）**、**钢琴（Piano）** 与 **低音（Bass）** 声部，支持独立转谱与分轨试听。
- **弹性节拍与小节规整**
  - 基于 `beat_this`（CPJKU）提取精确的 Beat / Downbeat，结合节拍去抖补全、拍号推断与 **1D Viterbi 相位追踪**，消除异常碎小节并自然适配交响乐变速（Rubato）。
- **和弦、转位与调性级数分析**
  - `BTC-Transformer`（170 类大词表，含 CQT-HMM 兜底）+ 基于分离低音轨的 **Bass-Aware 转位/斜杠和弦检测**（识别如 `B/D#`、`F#7/E`、`Dm/F` 等一转/二转/三转/斜杠和弦）+ Krumhansl-Schmuckler 调性估计与 `music21` 罗马数字级数。
- **专精多声部转谱与规范五线谱生成**
  - **人声 / 弦乐**：`FCPE`（`torchfcpe`）10ms 高精度 F0 追踪 + 静音掩码 + 颤音中值平滑 + 八度跳变抑制 + 乐句连音桥接。
  - **钢琴双手大谱表**：`Transkun V2` 钢琴转谱 + 和弦约束右手柱式织体（高音谱表）与左手根音/五度/八度低音骨架（低音谱表）。
  - **规范 MusicXML 制谱**：按 4/4 中线与和弦落点自动切分时值、显式规范连杠（Beaming），导出单声部谱与多声部合谱 Lead Sheet MusicXML。
- **Web 交互式学习界面（支持中 / 英文双语切换）**
  - **五线谱视图**：OSMD SVG 渲染，固定 **4 小节/行** 对齐、和弦水平基线对齐防重叠，支持 **合谱 / 人声 / 弦乐 / 钢琴** 声部切换、播放光标同步、缩放与 MusicXML 导出。
  - **和弦网格视图**：4 小节/行和弦网格，高亮显示转位低音与转位徽标，支持单击跳转、`Shift + 单击` 设置 A-B 区间循环。
  - **多轨学习播放器**：支持 **原曲 / 人声 / 弦乐 / 钢琴 / 纯伴奏** 无缝切换与 `0.5x–1.0x` 变速不变调播放。

## 分析管线架构

```text
音频输入 (FLAC / MP3 / WAV / M4A)
   │
   ├─► Stage 1: BS-RoFormer (CUDA) + 静音门控   ──► 人声轨 & 纯伴奏轨
   ├─► Stage 2: BS-RoFormer-SW 6轨 (CUDA)       ──► 弦乐 / 钢琴 / 低音分轨
   ├─► 节奏追踪: Beat This! + 1D Viterbi 相位    ──► 拍点、强拍、小节网格与 BPM
   ├─► 和弦识别: BTC-Transformer + Bass CQT     ──► 和弦、转位/斜杠、调号与罗马级数
   ├─► 旋律转谱: FCPE (人声/弦乐) + Transkun V2 (钢琴双手大谱表)
   └─► 规范制谱: music21 (中线切分 + 规范连杠)   ──► MusicXML ──► OSMD 五线谱界面
```

## 环境要求

- **Python 3.11+**（推荐使用 [`uv`](https://docs.astral.sh/uv/) 管理虚拟环境）
- **NVIDIA GPU + CUDA**（推荐 8GB+ 显存，已在 RTX 4070 Ti SUPER 16GB 验证）
- **Node.js 20+** 与系统 PATH 中的 **FFmpeg**

## 快速开始

### 1. 安装依赖

```powershell
# 后端
cd backend
uv sync

# 前端
cd ../frontend
npm install
```

### 2. 启动后端服务（FastAPI，端口 `8010`）

```powershell
cd backend
uv run uvicorn app.main:app --host 127.0.0.1 --port 8010 --reload
```

### 3. 启动前端服务（Vite React，端口 `5173`）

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

## 技术栈

- **后端**：FastAPI、PyTorch (CUDA)、`audio-separator` (`BS-RoFormer`)、`demucs` (`htdemucs_6s`)、`beat_this`、`transformers` (`puar-playground/btc-chord`)、`torchfcpe`、`transkun`、`music21`、`librosa`
- **前端**：React 18、TypeScript、Vite 5、`opensheetmusicdisplay` (OSMD)、`lucide-react`

## 开源协议

本项目采用 **GNU Affero General Public License v3.0 (AGPL-3.0)** 协议开源，详见 [LICENSE](./LICENSE) 文件。
