from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from qwen_tts import Qwen3TTSModel
import soundfile as sf

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def save_file(audio_data, sr, output_name):
    sf.write(str(output_name), audio_data, sr)
    print(f"保存完成：{output_name}，采样率 {sr}")

def load_and_say():
    model_dir = snapshot_download(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        local_files_only=True,
    )
    print("正在加载模型：", model_dir)

    model = Qwen3TTSModel.from_pretrained(
        model_dir,
        device_map=DEVICE,
        dtype=torch.float16 if DEVICE == "cuda" else torch.float32
    )
    print("模型加载完成")

    wavs, sr = model.generate_voice_clone(
        text="这就是Windows版本的声音克隆Python脚本～",
        language="chinese",
        ref_audio=str(Path(r"1.wav")),
        ref_text="变量这个词，劝退了多少想学编程的人。"
    )

    save_file(wavs[0], sr, Path("qwen3-test-out.wav"))

def main():
    print(f"使用设备：{DEVICE}")
    load_and_say()

if __name__ == '__main__':
    main()
