from mlx_audio.tts.utils import load_model
from mlx_audio.audio_io import write
import numpy as np

def save_file(results, output_name):
    audio = np.array(results[0].audio)
    sample_rate = int(results[0].sample_rate)
    write(output_name, audio, sample_rate)
    print("已保存", output_name, "采样率", sample_rate)

def load_and_say():
    # 1. 加载模型
    model_dir = '/Users/lynn/.cache/huggingface/hub/models--mlx-community--Breeze-TTS-2-mlx-4bit/snapshots/3a06d26b172ea4ae1da2f42d708383e9c79d5526'
    print("正在加载模型：" + model_dir)
    model = load_model(model_dir)
    print("加载模型完毕")

    # 2. 开始克隆声音
    results = list(model.generate(text='以后我就可以实现声音克隆自由啦～', ref_audio='1.mp3', ref_text='变量这个词，劝退了多少想学编程的人。'))
    save_file(results, '测试-2.mp3')

def main():
    print("Hello, Tech 指南")
    load_and_say()

main()
