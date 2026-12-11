---
name: movie-recap
description: >-
  把一部电影/剧集做成影视解说视频：ffmpeg 镜头切分 + InsightFace 人脸聚类自动角色表 + 本地 strata 视觉模型逐镜头描述 + VoiceMagic MCP 字词级 ASR 台词时间轴 →
  本地模型写解说稿 → VoiceMagic TTS 配音 → ffmpeg 按镜头剪辑、压低原声、内嵌字幕。用户说「影视解说」「电影解说」「剧集解说」「movie recap」时使用。
---

# 影视解说流水线

脚本：`movie-recap/scripts/recap.py`（标准库 + ffmpeg；`cast` 步另需 InsightFace）。工作目录默认 `movie-recap-projects/<片名>/`（已 gitignore）。

## 前置

- **Python 3**：本机可用的 `python3`（或等价解释器）。依赖：`python3 -m pip install -r movie-recap/requirements.txt`（insightface / onnxruntime / opencv-python-headless）。首次跑 `cast` 会下载 InsightFace `buffalo_l` 模型到用户目录。
- `ffmpeg` / `ffprobe` 在 PATH 中可用。
- **视觉 / 写稿服务**：兼容 OpenAI Chat Completions、且支持多模态（`image_url`）的服务。默认 `http://127.0.0.1:47831/v1/chat/completions`，模型名默认 `qwen4-35b-a3b-compact`。用环境变量 `STRATA_URL` / `STRATA_MODEL` 指向本机实际端点（空值会回落到上述默认）。
- **VoiceMagic MCP** 可用（ASR `words` 需会员）。缺失时按流程第 0.2 步协助配置：https://voicemagic.demo2easy.com/skill-mcp/（需用户提供 `vmpat_` 令牌，配完后重启 Agent）。
- 可选：`python3 -m pip install demucs`，背景音乐重的片子用 `extract --vocals` 先分离人声再转写。

## 流程

记 `P=python3`，`R=movie-recap/scripts/recap.py`，`W=movie-recap-projects/<片名>`。若本机 Python 不叫 `python3`，把 `P` 换成实际命令即可。

0. **前置检查（必须先做，两项都过才继续）**：
   1. `$P $R check`：检查 ffmpeg/ffprobe、可选 InsightFace，并对视觉/写稿服务发一次文本试探。
      - **FAIL 视觉服务**：立刻停下，不要继续 `cast` / `vision` / `script`。请用户任选：启动本机 strata（或等价服务）；或提供可用的 Chat Completions URL + 视觉模型名。Agent 用 `export STRATA_URL=...` / `export STRATA_MODEL=...` 后**再跑一次** `$P $R check`，通过才继续。
      - **WARN insightface**：可先做 extract/ASR/scenes，但跑 `cast` 前需装好依赖。
   2. **VoiceMagic MCP**：立刻调用 `voicemagic_get_usage`（脚本查不到 MCP，必须由 Agent 调）。官方配置说明：https://voicemagic.demo2easy.com/skill-mcp/
      - **成功**：把余量告知用户，再进入第 1 步。ASR `words` 需会员；额度不足也要先告知用户。
      - **工具不存在 / 未配置**：不要开始 extract/ASR/TTS。Agent **应协助安装**（不能假装已连上）：
        1. 说明依赖 VoiceMagic MCP，并给出官方页链接。
        2. 请用户登录网站 →「我的 → MCP 令牌」创建 `vmpat_` 令牌（**仅显示一次**，Agent 无法代建；让用户粘贴到对话，或自行写入配置）。
        3. 拿到令牌后，按当前客户端写入 MCP 配置（标准 JSON 如下；路径因工具而异，如 Cursor 的 `~/.cursor/mcp.json` / 项目 `.cursor/mcp.json`，Claude Code / Codex / OpenCode 用各自 MCP 设置）。**不要覆盖用户已有的其他 mcpServers 条目**，只增改 `voicemagic`：
           ```json
           {
             "mcpServers": {
               "voicemagic": {
                 "url": "https://voicemagic.demo2easy.com/mcp",
                 "headers": {
                   "x-voicemagic-mcp-token": "vmpat_用户令牌"
                 },
                 "type": "streamable-http"
               }
             }
           }
           ```
        4. 写好后**明确提示用户：重启当前 Agent / 客户端（或按该工具要求重新加载 MCP）**，回到本对话（或新开会话）再说「继续影视解说」；本会话里新写入的 MCP 通常不会立刻可用。
        5. 重启后先再跑 `voicemagic_get_usage`，通过才继续流水线。
      - **已配置但未授权 / 调用报鉴权错**：若环境提供 MCP 登录/授权工具则先走授权；否则请用户检查令牌是否过期并按上面步骤更新配置后重启。
1. **抽音轨切片**：`$P $R extract <视频> -w $W`（默认每 600 秒一片）。
2. **ASR（Agent 调 MCP）**：对 extract 打印出的每一片调用 `voicemagic_transcribe_audio`，参数 `audio_base64="$file:<b64 绝对路径>"`、`file_name`、`output_format="words"`。结果很大，尽量写入文件再交给 `asr-import`，不要整段读进对话（若当前环境支持 `write_to_file` 或等价能力则开启）。然后 `$P $R asr-import -w $W <序号> <结果文件>`。各片可并行调用。
3. **镜头切分**：`$P $R scenes -w $W`。硬切检测阈值 `--threshold 0.3`；长镜头按 `--max-shot 10` 秒均分。
4. **角色表**：`$P $R cast -w $W`（需要第 2 步 ASR 已导入，才能用台词推断名字）。InsightFace 做人脸聚类 → 代表头像 + 同期台词 → 本地视觉模型起名，写 `cast.md` / `cast.json`，并把每个镜头的人物写入 `shots.json`。**把代表头像和名字给用户看一眼**；名字不对改 `cast.json` 的 `name`/`look`，不必重跑 cast。参数：`--sim 0.45`（越高分得越细）、`--min-shots 3`（少于此视为路人）、`--max-people 12`。
5. **画面识别**：`$P $R vision -w $W`，后台跑，每镜头约 5–10 秒，可断点续跑（结果在 `vision.jsonl`）。有 `cast.json` 时会提示「本镜头出现谁」。
6. **合并时间轴**：`$P $R merge -w $W` → `timeline.md`（每行：镜头号、人物、时间、画面、台词）。
7. **写稿**：`$P $R script -w $W --minutes 5`。按 `--window-chars` 分窗喂模型，带上一段结尾做衔接；缓存于 `script_parts.json`，删掉它重写。产出 `script.md` 给用户审，**等用户确认**；改稿直接改 `script.json`（`type=narration` 有 `text`+`shots`，`type=original` 只有 `shots`，保留原声）。
8. **配音（Agent 调 MCP）**：`$P $R tts-plan -w $W` 生成 `tts/plan.json`。先问用户用哪个音色，再逐段 `voicemagic_generate_speech`，`voicemagic_get_task_download_url` 拿链接后**用完整 URL**（含 `response-content-disposition`，否则签名 403）下载到 plan 里的 `out` 路径。
9. **成片**：`$P $R render -w $W` → `recap.mp4`（解说时原声压到 `--duck 0.15`，内嵌软字幕）+ `recap.srt`。若本机 ffmpeg 无 libass、需要硬字幕或精致样式，把 srt 导进剪映，或走 HyperFrames。

## 注意

- 建议先拿一集或约 10 分钟片段试跑调参，再跑全片。
- `extract` 会把视频的**绝对路径**写入 `meta.json`；换机器续跑同一工作目录时需改路径或重跑 extract。
- 镜头不够覆盖解说时长时，render 会顺延后续镜头补足画面。
- 字幕时间按标点分句、按字数比例分配，够用；要逐字精确，可对 `tts/seg_*.mp3` 再跑一次 `words` ASR。
- 全片约 1000–2000 个镜头时视觉识别要几个小时。
- InsightFace 预训练模型仅授权非商用；商用需换方案。
- 发布前提醒用户注意原片版权和平台二创规则。
