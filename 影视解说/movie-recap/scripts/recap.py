#!/usr/bin/env python3
"""影视解说流水线：本地 ffmpeg + strata 视觉模型 + VoiceMagic MCP（ASR/TTS 由 Agent 调用）。

步骤：
  check           检查 ffmpeg 与视觉/写稿服务（无需 -w）
  其余均以 -w WORK 指定工作目录：
  extract VIDEO   抽音轨、切片、生成 ASR 上传用 base64
  asr-import N F  导入第 N 片的 ASR 结果（CallDynamicTool write_to_file 的输出文件）
  scenes          镜头切分 + 抽帧
  cast            InsightFace 聚类 + 视觉模型起名
  vision          本地视觉模型逐镜头描述（可断点续跑）
  merge           台词时间轴 + 画面时间轴 → timeline.json / timeline.md
  script          分窗生成解说稿 → script.json / script.md
  tts-plan        列出待合成的解说段 → tts/plan.json
  render          按 script.json + tts/*.mp3 剪辑成片
"""
import argparse
import base64
import glob
import json
import math
import os
import re
import subprocess
import sys
import urllib.request

STRATA_URL = os.environ.get("STRATA_URL") or "http://127.0.0.1:47831/v1/chat/completions"
STRATA_MODEL = os.environ.get("STRATA_MODEL") or "qwen4-35b-a3b-compact"


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw)


def cmd_check(_a=None):
    """检查 ffmpeg / 可选依赖 / 视觉写稿服务；失败以非 0 退出。"""
    ok = True

    for bin_name in ("ffmpeg", "ffprobe"):
        try:
            run([bin_name, "-version"])
            print(f"OK   {bin_name}")
        except (FileNotFoundError, subprocess.CalledProcessError) as e:
            print(f"FAIL {bin_name}：未安装或不在 PATH（{e}）")
            ok = False

    try:
        import insightface  # noqa: F401
        import cv2  # noqa: F401
        print("OK   insightface / opencv（cast 可用）")
    except ImportError as e:
        print(f"WARN insightface / opencv 未装齐：{e}（cast 步需要：pip install -r requirements.txt）")

    print(f"检查视觉/写稿服务：{STRATA_URL}")
    print(f"  模型：{STRATA_MODEL}")
    try:
        body = {"model": STRATA_MODEL, "messages": [{"role": "user", "content": "回复 ok"}],
                "max_tokens": 8, "temperature": 0}
        req = urllib.request.Request(STRATA_URL, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.load(r)
        text = data["choices"][0]["message"]["content"]
        print(f"OK   视觉/写稿服务可用（试探回复：{text[:80]!r}）")
        print("提示：本检查为文本试探；cast/vision 还需要该模型支持 image_url / 多模态。")
    except Exception as e:
        print(f"FAIL 视觉/写稿服务不可用：{e}")
        print("处理办法（任选）：")
        print("  1. 启动本机 strata（或等价服务），确保 Vision 模型已加载；")
        print("  2. 导出兼容 OpenAI Chat Completions 的端点后再跑：")
        print('     export STRATA_URL="http://127.0.0.1:<端口>/v1/chat/completions"')
        print('     export STRATA_MODEL="<你的视觉模型名>"')
        print("  3. 改完后重新执行：python3 movie-recap/scripts/recap.py check")
        ok = False

    if not ok:
        sys.exit(1)
    print("前置检查通过。")


def duration(path):
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=duration", "-of", "csv=p=0", path]).stdout.strip()
    if out and out != "N/A":
        return float(out)
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "csv=p=0", path]).stdout.strip())


def load(work, name):
    with open(os.path.join(work, name), encoding="utf-8") as f:
        return json.load(f)


def save(work, name, data):
    with open(os.path.join(work, name), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def ts(sec):
    h, rem = divmod(int(sec), 3600)
    return f"{h:02d}:{rem // 60:02d}:{rem % 60:02d}"


def srt_ts(sec):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def llm(content, max_tokens=4096):
    body = {"model": STRATA_MODEL, "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0.4}
    req = urllib.request.Request(STRATA_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()


def llm_json(prompt, max_tokens=8192):
    for _ in range(2):
        text = llm(prompt, max_tokens)
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    raise RuntimeError("模型未返回合法 JSON：\n" + text[:500])


def cast_names(work):
    p = os.path.join(work, "cast.json")
    return {c["id"]: c["name"] for c in load(work, "cast.json")} if os.path.exists(p) else {}


def read_cast(work):
    if os.path.exists(os.path.join(work, "cast.json")):
        return "\n".join(f"{c['name']}：{c['look']}" for c in load(work, "cast.json"))
    p = os.path.join(work, "cast.md")
    return open(p, encoding="utf-8").read().strip() if os.path.exists(p) else ""


# ---------- extract ----------

def cmd_extract(a):
    work = a.work
    os.makedirs(os.path.join(work, "asr"), exist_ok=True)
    video = os.path.abspath(a.video)
    wav = os.path.join(work, "audio.wav")
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-vn", "-ac", "2", "-ar", "44100", wav])
    src = wav
    if a.vocals:
        run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-o", os.path.join(work, "sep"), wav])
        src = os.path.join(work, "sep", "htdemucs", "audio", "vocals.wav")
    pattern = os.path.join(work, "asr", "chunk_%03d.mp3")
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame",
         "-b:a", "32k", "-f", "segment", "-segment_time", str(a.chunk), pattern])
    chunks, offset = [], 0.0
    for mp3 in sorted(glob.glob(os.path.join(work, "asr", "chunk_*.mp3"))):
        with open(mp3, "rb") as f, open(mp3[:-4] + ".b64", "w") as out:
            out.write(base64.b64encode(f.read()).decode())
        d = duration(mp3)
        chunks.append({"file": os.path.basename(mp3), "offset": offset, "duration": d})
        offset += d
    save(work, "meta.json", {"video": video, "duration": duration(video), "chunks": chunks})
    print(f"切出 {len(chunks)} 片 ASR 音频。对每片调用 voicemagic_transcribe_audio：")
    for i, c in enumerate(chunks):
        b64 = os.path.abspath(os.path.join(work, "asr", c["file"][:-4] + ".b64"))
        print(f"  [{i}] audio_base64=$file:{b64}  file_name={c['file']}  output_format=words  (write_to_file=true)")
    print(f"然后：recap.py asr-import -w {work} <序号> <结果文件>")


def cmd_asr_import(a):
    raw = open(a.file, encoding="utf-8").read()
    data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    tr = data.get("transcript") or json.loads(data["task"]["result_data"])
    if not tr.get("words"):
        sys.exit("结果里没有 words，确认 output_format=words")
    save(a.work, f"asr/chunk_{a.index:03d}.json", tr)
    print(f"chunk {a.index}: {len(tr['words'])} 个词")


# ---------- scenes ----------

def cmd_scenes(a):
    work = a.work
    meta = load(work, "meta.json")
    video, total = meta["video"], meta["duration"]
    vf = f"scale=320:-2,select='gt(scene,{a.threshold})',showinfo"
    err = subprocess.run(["ffmpeg", "-hide_banner", "-i", video, "-an", "-vf", vf, "-f", "null", "-"],
                         text=True, capture_output=True).stderr
    cuts = [float(t) for t in re.findall(r"pts_time:([\d.]+)", err)]
    bounds = [0.0]
    for t in cuts:
        if t - bounds[-1] >= a.min_shot:
            bounds.append(t)
    if total - bounds[-1] < a.min_shot and len(bounds) > 1:
        bounds.pop()
    bounds.append(total)
    split = [bounds[0]]
    for e in bounds[1:]:
        s = split[-1]
        n = max(1, math.ceil((e - s) / a.max_shot))
        split += [s + (e - s) * k / n for k in range(1, n + 1)]
    bounds = split
    frames_dir = os.path.join(work, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    shots = []
    for i, (s, e) in enumerate(zip(bounds, bounds[1:])):
        n = 1 if e - s < 3 else a.frames
        files = []
        for k in range(n):
            t = min(s + (e - s) * (k + 1) / (n + 1), max(0, total - 0.2))
            out = os.path.join(frames_dir, f"shot_{i:04d}_{k}.jpg")
            run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", video, "-frames:v", "1",
                 "-vf", "scale=768:-2,format=yuvj420p", "-q:v", "4", out])
            files.append(os.path.basename(out))
        shots.append({"id": i, "start": round(s, 3), "end": round(e, 3), "frames": files})
    save(work, "shots.json", shots)
    print(f"{len(shots)} 个镜头，帧在 {frames_dir}")


# ---------- cast ----------

CAST_PROMPT = """你在为一部影片整理角色表。下面是人脸聚类得到的人物，每人附代表头像、出镜次数和其出镜镜头里的台词（台词不一定是本人说的）。
请根据台词里的称呼（名字、外号、职位、亲属称谓）和人物之间的排除关系，推断每个人物的角色名。
推断不出就把 name 写成外貌概括（如「戴眼镜的中年男人」），confidence 写「低」。
只输出 JSON：{{"cast":[{{"id":1,"name":"...","look":"外貌特征 20 字内","confidence":"高|中|低","reason":"依据 30 字内"}}]}}

{people}"""


def face_app():
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app


def cmd_cast(a):
    import cv2
    import numpy as np
    work = a.work
    shots = load(work, "shots.json")
    app = face_app()
    faces = []
    for s in shots:
        for f in s["frames"]:
            img = cv2.imread(os.path.join(work, "frames", f))
            for face in app.get(img):
                x1, y1, x2, y2 = face.bbox
                if face.det_score < a.min_score or min(x2 - x1, y2 - y1) < a.min_size:
                    continue
                faces.append({"shot": s["id"], "frame": f, "bbox": [float(v) for v in face.bbox],
                              "score": float(face.det_score), "cx": float((x1 + x2) / 2 / img.shape[1]),
                              "emb": face.normed_embedding})
        print(f"\r检测人脸：镜头 {s['id'] + 1}/{len(shots)}，累计 {len(faces)} 张", end="")
    print()
    if not faces:
        sys.exit("没检测到人脸")

    clusters = []
    for i, f in enumerate(faces):
        sims = [float(f["emb"] @ c["mean"]) for c in clusters]
        best = int(np.argmax(sims)) if sims else -1
        if best >= 0 and sims[best] >= a.sim:
            c = clusters[best]
            c["members"].append(i)
            c["sum"] += f["emb"]
            c["mean"] = c["sum"] / np.linalg.norm(c["sum"])
        else:
            clusters.append({"members": [i], "sum": f["emb"].copy(), "mean": f["emb"].copy()})
    clusters = [c for c in clusters if len({faces[i]["shot"] for i in c["members"]}) >= a.min_shots]
    clusters.sort(key=lambda c: -len(c["members"]))
    clusters = clusters[:a.max_people]

    dialogue = sentences(work, 500, 30) if glob.glob(os.path.join(work, "asr", "chunk_*.json")) else []
    cast_dir = os.path.join(work, "cast")
    os.makedirs(cast_dir, exist_ok=True)
    people_text, content, shot_people = [], [], {}
    for pid, c in enumerate(clusters, 1):
        for i in c["members"]:
            f = faces[i]
            pos = "左" if f["cx"] < 0.4 else "右" if f["cx"] > 0.6 else "中"
            shot_people.setdefault(f["shot"], {}).setdefault(pid, pos)
        best = max(c["members"], key=lambda i: faces[i]["score"] * (faces[i]["bbox"][2] - faces[i]["bbox"][0]))
        f = faces[best]
        img = cv2.imread(os.path.join(work, "frames", f["frame"]))
        x1, y1, x2, y2 = f["bbox"]
        pad = (x2 - x1) * 0.4
        crop = img[max(0, int(y1 - pad)):int(y2 + pad), max(0, int(x1 - pad)):int(x2 + pad)]
        crop_path = os.path.join(cast_dir, f"person_{pid:02d}.jpg")
        cv2.imwrite(crop_path, crop)
        in_shots = sorted({faces[i]["shot"] for i in c["members"]})
        lines = [d["text"] for d in dialogue
                 if any(shots[k]["start"] <= (d["start"] + d["end"]) / 2 < shots[k]["end"] for k in in_shots)]
        c.update(id=pid, shots=in_shots, crop=os.path.basename(crop_path))
        content.append({"type": "text", "text": f"人物{pid:02d}（出镜 {len(in_shots)} 个镜头）台词：{' / '.join(lines[:a.max_lines]) or '无'}"})
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(open(crop_path, "rb").read()).decode()}})
        people_text.append(f"人物{pid:02d}")

    content.insert(0, {"type": "text", "text": CAST_PROMPT.format(people="、".join(people_text) + " 如下：")})
    named = {p["id"]: p for p in llm_json(content)["cast"] if isinstance(p.get("id"), int)}
    cast = []
    for c in clusters:
        p = named.get(c["id"], {})
        cast.append({"id": c["id"], "name": p.get("name") or f"人物{c['id']:02d}", "look": p.get("look", ""),
                     "confidence": p.get("confidence", "低"), "reason": p.get("reason", ""),
                     "shots": len(c["shots"]), "crop": c["crop"]})
    save(work, "cast.json", cast)
    for s in shots:
        s["people"] = [{"id": pid, "pos": pos} for pid, pos in sorted(shot_people.get(s["id"], {}).items())]
    save(work, "shots.json", shots)
    with open(os.path.join(work, "cast.md"), "w", encoding="utf-8") as f:
        for p in cast:
            f.write(f"{p['name']}：{p['look']}\n")
    for p in cast:
        print(f"人物{p['id']:02d} → {p['name']}（{p['confidence']}，出镜 {p['shots']}）{p['look']}  依据：{p['reason']}")
    print(f"角色表 → cast.md / cast.json，头像在 {cast_dir}。名字不对直接改 cast.json 的 name，再重跑本步之后的 vision。")


# ---------- vision ----------

VISION_PROMPT = """你在为影视解说做镜头笔记。以下是同一镜头按时间顺序的截图。
{cast}用 1~2 句中文（不超过 60 字）客观描述：谁（能认出角色就用角色名）、在做什么、场景、情绪或关键道具。
不要猜剧情，不要写“这张图”“截图中”。只输出描述本身。"""


def cmd_vision(a):
    work = a.work
    shots = load(work, "shots.json")
    out_path = os.path.join(work, "vision.jsonl")
    done = {}
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            r = json.loads(line)
            done[r["id"]] = r["desc"]
    cast = read_cast(work)
    names = cast_names(work)
    prompt = VISION_PROMPT.format(cast=f"角色表：\n{cast}\n\n" if cast else "")
    with open(out_path, "a", encoding="utf-8") as out:
        for s in shots:
            if s["id"] in done:
                continue
            who = "、".join(f"{names[p['id']]}（画面{p['pos']}）" for p in s.get("people", []) if p["id"] in names)
            text = prompt + (f"\n人脸识别：本镜头出现 {who}，描述时直接用这些名字。" if who else "")
            content = [{"type": "text", "text": text}]
            for f in s["frames"]:
                b = base64.b64encode(open(os.path.join(work, "frames", f), "rb").read()).decode()
                content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}})
            desc = llm(content, max_tokens=1024)
            out.write(json.dumps({"id": s["id"], "desc": desc}, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{s['id']}/{len(shots) - 1}] {ts(s['start'])} {desc}")


# ---------- merge ----------

def sentences(work, gap_ms, max_chars):
    meta = load(work, "meta.json")
    sents = []
    for i, c in enumerate(meta["chunks"]):
        p = os.path.join(work, "asr", f"chunk_{i:03d}.json")
        if not os.path.exists(p):
            print(f"警告：缺少 {p}，这一片台词为空")
            continue
        off = c["offset"] * 1000
        cur = None
        for w in load(work, f"asr/chunk_{i:03d}.json")["words"]:
            b, e = w["begin_ms"] + off, w["end_ms"] + off
            if cur and (b - cur["end"] > gap_ms or len(cur["text"]) >= max_chars):
                sents.append(cur)
                cur = None
            if cur is None:
                cur = {"start": b, "end": e, "text": ""}
            cur["end"] = e
            cur["text"] += w["text"]
        if cur:
            sents.append(cur)
    return [{"start": s["start"] / 1000, "end": s["end"] / 1000, "text": s["text"]} for s in sents]


def cmd_merge(a):
    work = a.work
    shots = load(work, "shots.json")
    vision = {}
    vp = os.path.join(work, "vision.jsonl")
    if os.path.exists(vp):
        for line in open(vp, encoding="utf-8"):
            r = json.loads(line)
            vision[r["id"]] = r["desc"]
    sents = sentences(work, a.gap, a.max_chars)
    save(work, "dialogue.json", sents)
    names = cast_names(work)
    timeline, lines = [], []
    for s in shots:
        mid_in = [x["text"] for x in sents if s["start"] <= (x["start"] + x["end"]) / 2 < s["end"]]
        item = {**s, "desc": vision.get(s["id"], ""), "lines": mid_in}
        timeline.append(item)
        who = "、".join(names[p["id"]] for p in s.get("people", []) if p["id"] in names)
        who = f" 人物：{who}" if who else ""
        say = f" | 台词：{' / '.join(mid_in)}" if mid_in else ""
        lines.append(f"#{s['id']} [{ts(s['start'])}-{ts(s['end'])}]{who} 画面：{item['desc']}{say}")
    save(work, "timeline.json", timeline)
    with open(os.path.join(work, "timeline.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(sents)} 句台词，{len(timeline)} 个镜头 → timeline.md")


# ---------- script ----------

SCRIPT_PROMPT = """你是影视解说博主，正在为一部影片写口播解说稿（第 {part}/{parts} 部分）。
{cast}{prev}下面是这一部分的镜头时间轴（#编号 [时间] 画面描述 | 原片台词）：
{timeline}

要求：
- 这一部分解说总字数约 {chars} 字，口语化、有悬念、交代清楚剧情因果，不要逐镜头复述画面。
- 拆成若干段，每段 1~3 句话，配上最能说明这句话的镜头编号（按时间顺序，可多个）。
- 精彩原台词可以保留原声：用 type=original 的段，shots 填对应镜头，不写 text。全片少用。
- 镜头编号只能从上面的列表里选。
只输出 JSON：{{"segments":[{{"type":"narration","text":"...","shots":[12,13]}},{{"type":"original","shots":[20]}}]}}"""


def cmd_script(a):
    work = a.work
    timeline = load(work, "timeline.json")
    total = timeline[-1]["end"]
    total_chars = int(a.minutes * a.cpm)
    windows, cur, size = [], [], 0
    md = [l.rstrip("\n") for l in open(os.path.join(work, "timeline.md"), encoding="utf-8")]
    for item, line in zip(timeline, md):
        if cur and size + len(line) > a.window_chars:
            windows.append(cur)
            cur, size = [], 0
        cur.append((item, line))
        size += len(line)
    if cur:
        windows.append(cur)
    cache_path = os.path.join(work, "script_parts.json")
    parts = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    cast = read_cast(work)
    valid = {t["id"] for t in timeline}
    for i, win in enumerate(windows):
        if str(i) in parts:
            continue
        span = win[-1][0]["end"] - win[0][0]["start"]
        prev_text = "".join(s.get("text", "") for k in sorted(parts, key=int) for s in parts[k])[-400:]
        prompt = SCRIPT_PROMPT.format(
            part=i + 1, parts=len(windows),
            cast=f"角色表：\n{cast}\n\n" if cast else "",
            prev=f"上一部分解说结尾：……{prev_text}\n请自然衔接，不要重复。\n\n" if prev_text else "",
            timeline="\n".join(l for _, l in win),
            chars=max(60, int(total_chars * span / total)))
        segs = llm_json(prompt)["segments"]
        segs = [dict(s, shots=[x for x in s.get("shots", []) if x in valid]) for s in segs]
        parts[str(i)] = [s for s in segs if s["shots"] and (s.get("type") == "original" or s.get("text"))]
        json.dump(parts, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"第 {i + 1}/{len(windows)} 部分：{len(parts[str(i)])} 段")
    segments = [s for k in sorted(parts, key=int) for s in parts[k]]
    for n, s in enumerate(segments):
        s["id"] = n
        s.setdefault("type", "narration")
    save(work, "script.json", segments)
    with open(os.path.join(work, "script.md"), "w", encoding="utf-8") as f:
        for s in segments:
            body = s["text"] if s["type"] == "narration" else "【保留原声】"
            f.write(f"{s['id']:03d} {body}  (镜头 {s['shots']})\n")
    narr = sum(len(s.get("text", "")) for s in segments)
    print(f"{len(segments)} 段，解说 {narr} 字 → script.md（可直接改 script.json 再继续）")


# ---------- tts / render ----------

def cmd_tts_plan(a):
    work = a.work
    os.makedirs(os.path.join(work, "tts"), exist_ok=True)
    plan = [{"id": s["id"], "text": s["text"], "out": os.path.abspath(os.path.join(work, "tts", f"seg_{s['id']:03d}.mp3"))}
            for s in load(work, "script.json") if s["type"] == "narration"]
    save(work, "tts/plan.json", plan)
    todo = [p for p in plan if not os.path.exists(p["out"])]
    print(f"{len(plan)} 段待配音，{len(todo)} 段尚未生成 → tts/plan.json")


def clip_ranges(shot_ids, shots, need):
    """从指定镜头起按时间顺序取片段，不够就顺延后续镜头。"""
    ranges, got = [], 0.0
    order = list(shot_ids) + [i for i in range(max(shot_ids) + 1, len(shots))]
    for i in order:
        s = shots[i]
        take = min(s["end"] - s["start"], need - got)
        ranges.append((s["start"], take))
        got += take
        if got >= need - 0.01:
            break
    return ranges


def render_segment(video, ranges, out, narration=None, bg_vol=1.0, height=720):
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for start, dur in ranges:
        cmd += ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", video]
    n = len(ranges)
    chain = "".join(
        f"[{k}:v]scale=-2:{height},fps=30,setsar=1,format=yuv420p[v{k}];"
        f"[{k}:a]aresample=48000,aformat=channel_layouts=stereo[a{k}];" for k in range(n))
    chain += "".join(f"[v{k}][a{k}]" for k in range(n)) + f"concat=n={n}:v=1:a=1[v][a];"
    if narration:
        cmd += ["-i", narration]
        chain += (f"[a]volume={bg_vol}[bg];[{n}:a]aresample=48000,aformat=channel_layouts=stereo[nar];"
                  "[bg][nar]amix=inputs=2:duration=longest:normalize=0[aout]")
    else:
        chain += "[a]anull[aout]"
    total = sum(d for _, d in ranges)
    cmd += ["-filter_complex", chain, "-map", "[v]", "-map", "[aout]", "-t", f"{total:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-b:a", "160k", out]
    run(cmd)


def split_caption(text):
    parts = [p for p in re.split(r"(?<=[，。！？；、,.!?;])", text) if p.strip()]
    return parts or [text]


def cmd_render(a):
    work = a.work
    meta, shots, script = load(work, "meta.json"), load(work, "shots.json"), load(work, "script.json")
    seg_dir = os.path.join(work, "render")
    os.makedirs(seg_dir, exist_ok=True)
    files, srt, t, idx = [], [], 0.0, 1
    for s in script:
        out = os.path.join(seg_dir, f"seg_{s['id']:03d}.mp4")
        if s["type"] == "narration":
            mp3 = os.path.join(work, "tts", f"seg_{s['id']:03d}.mp3")
            if not os.path.exists(mp3):
                sys.exit(f"缺少配音 {mp3}，先完成 tts-plan 里的配音")
            d = duration(mp3) + a.pad
            render_segment(meta["video"], clip_ranges(s["shots"], shots, d), out, mp3, a.duck, a.height)
            pieces = split_caption(s["text"])
            n_chars = sum(len(p) for p in pieces)
            ct = t
            for p in pieces:
                pd = (d - a.pad) * len(p) / n_chars
                srt.append(f"{idx}\n{srt_ts(ct)} --> {srt_ts(ct + pd)}\n{p.strip('，。、；,;')}\n")
                idx += 1
                ct += pd
        else:
            ranges = [(shots[i]["start"], shots[i]["end"] - shots[i]["start"]) for i in s["shots"]]
            d = sum(x for _, x in ranges)
            render_segment(meta["video"], ranges, out, None, 1.0, a.height)
        files.append(out)
        t += d
        print(f"段 {s['id']:03d} {s['type']} {d:.1f}s")
    lst = os.path.join(seg_dir, "list.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{os.path.abspath(p)}'\n" for p in files)
    srt_path = os.path.join(work, "recap.srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(srt))
    final = os.path.join(work, "recap.mp4")
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", srt_path,
         "-map", "0", "-map", "1", "-c", "copy", "-c:s", "mov_text", "-metadata:s:s:0", "language=chi", final])
    print(f"成片 {final}（{t / 60:.1f} 分钟，内嵌软字幕；字幕文件 {srt_path}）")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("check", help="检查 ffmpeg 与视觉/写稿服务（不需要 -w）")
    sp.set_defaults(fn=cmd_check, work=None)

    def add(name, fn, **kw):
        sp = sub.add_parser(name, **kw)
        sp.add_argument("-w", "--work", required=True, help="工作目录")
        sp.set_defaults(fn=fn)
        return sp

    sp = add("extract", cmd_extract)
    sp.add_argument("video")
    sp.add_argument("--chunk", type=int, default=600, help="ASR 切片秒数")
    sp.add_argument("--vocals", action="store_true", help="先用 demucs 分离人声（需 pip install demucs）")
    sp = add("asr-import", cmd_asr_import)
    sp.add_argument("index", type=int)
    sp.add_argument("file")
    sp = add("scenes", cmd_scenes)
    sp.add_argument("--threshold", type=float, default=0.3)
    sp.add_argument("--min-shot", type=float, default=1.0, help="短于此秒数的镜头并入上一个")
    sp.add_argument("--max-shot", type=float, default=10, help="长于此秒数的镜头均分切开")
    sp.add_argument("--frames", type=int, default=2, help="每镜头抽帧数（短于 3 秒只抽 1 帧）")
    sp = add("cast", cmd_cast)
    sp.add_argument("--sim", type=float, default=0.45, help="人脸余弦相似度阈值，越高分得越细")
    sp.add_argument("--min-score", type=float, default=0.6, help="人脸检测置信度下限")
    sp.add_argument("--min-size", type=int, default=40, help="人脸最小边长（像素，帧宽 768）")
    sp.add_argument("--min-shots", type=int, default=3, help="出镜少于此镜头数的人物视为路人")
    sp.add_argument("--max-people", type=int, default=12)
    sp.add_argument("--max-lines", type=int, default=40, help="每人送给模型的台词条数上限")
    add("vision", cmd_vision)
    sp = add("merge", cmd_merge)
    sp.add_argument("--gap", type=int, default=500, help="词间停顿超过此毫秒数断句")
    sp.add_argument("--max-chars", type=int, default=30)
    sp = add("script", cmd_script)
    sp.add_argument("--minutes", type=float, default=5, help="目标解说时长（分钟）")
    sp.add_argument("--cpm", type=int, default=240, help="每分钟口播字数")
    sp.add_argument("--window-chars", type=int, default=12000, help="每次喂给模型的时间轴字数")
    add("tts-plan", cmd_tts_plan)
    sp = add("render", cmd_render)
    sp.add_argument("--duck", type=float, default=0.15, help="解说时原声音量")
    sp.add_argument("--pad", type=float, default=0.3, help="每段解说后留白秒数")
    sp.add_argument("--height", type=int, default=720)

    a = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if a.work:
        os.makedirs(a.work, exist_ok=True)
    a.fn(a)


if __name__ == "__main__":
    main()
