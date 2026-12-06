# Python 接入声音克隆

两个文件夹分别提供 macOS 与 Windows 平台的语音克隆（voice clone）Python 示例脚本。原理相同：给定一段参考音频（`ref_audio`）与其对应文本（`ref_text`），克隆音色后朗读新文本，输出合成音频。

## 目录结构

```
.
├── mac/
│   ├── voice_clone_mac.py   # macOS 脚本（Apple Silicon，MLX）
│   └── 1.mp3                # 参考音频
└── win/
    ├── voice_clone_win.py   # Windows 脚本（PyTorch，Qwen3-TTS）
    ├── requirements.txt     # 依赖清单（CPU 版）
    └── 1.wav                # 参考音频
```

## mac/ — macOS 版

基于 Apple Silicon 的 MLX 框架，使用 `mlx-community/Breeze-TTS-2-mlx-4bit` 模型（4-bit 量化，本地推理）。

- **依赖**：`mlx-audio`（脚本中导入 `mlx_audio`）。
- **模型**：`Breeze-TTS-2`（mlx 4bit），模型路径硬编码在脚本第 13 行，需按本机实际缓存路径修改：
  ```python
  model_dir = '/Users/<你的用户名>/.cache/huggingface/hub/models--mlx-community--Breeze-TTS-2-mlx-4bit/snapshots/<snapshot_id>'
  ```
- **参考音频**：`1.mp3`，参考文本为「变量这个词，劝退了多少想学编程的人。」
- **输出**：`测试-2.mp3`

运行：

```bash
cd mac
python voice_clone_mac.py
```

## win/ — Windows 版

基于 PyTorch 的 `qwen-tts`，使用 `Qwen/Qwen3-TTS-12Hz-0.6B-Base` 模型。脚本会自动选择设备（有 CUDA 用 GPU，否则用 CPU）。

- **依赖**：见 `win/requirements.txt`（CPU 版）。
- **模型**：需先本地下载，脚本使用 `local_files_only=True`：
  ```python
  snapshot_download("Qwen/Qwen3-TTS-12Hz-0.6B-Base", local_files_only=True)
  ```
- **参考音频**：`1.wav`，参考文本同上。
- **输出**：`qwen3-test-out.wav`

安装与运行（Windows / CPU）：

```bash
cd win
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python voice_clone_win.py
```

> 注：SoX 是系统级程序而非 pip 包，Windows 需自行安装并加入 PATH（缺失通常只打印警告，不影响 CPU 生成）。

## 下载 TTS 模型

两个脚本都从 HuggingFace 加载本地模型，需先用 `huggingface-cli` 下载。先安装：

```bash
pip install huggingface_hub
```

### mac/ — Breeze-TTS-2（mlx 4bit）

```bash
huggingface-cli download mlx-community/Breeze-TTS-2-mlx-4bit \
  --local-dir ./Breeze-TTS-2-mlx-4bit
```

下载后把脚本第 13 行的 `model_dir` 指向该目录：

```python
model_dir = './Breeze-TTS-2-mlx-4bit'
```

> 若用默认缓存下载（不加 `--local-dir`），模型位于 `~/.cache/huggingface/hub/models--mlx-community--Breeze-TTS-2-mlx-4bit/snapshots/<snapshot_id>`，把该路径填入 `model_dir` 即可。

### win/ — Qwen3-TTS-0.6B

```bash
huggingface-cli download Qwen/Qwen3-TTS-12Hz-0.6B-Base
```

下载到默认缓存即可，脚本中的 `snapshot_download(..., local_files_only=True)` 会直接从缓存读取。

> 若无法直接访问 HuggingFace，可设置镜像后重试：
> ```bash
> export HF_ENDPOINT=https://hf-mirror.com
> ```

## 使用方式

1. 将 `ref_audio` 替换为你要克隆的声音片段，`ref_text` 填写该片段的准确文字。
2. 修改 `generate` 中的 `text` 为你想让克隆音色朗读的内容。
3. 运行对应平台的脚本，输出音频保存在同目录。
