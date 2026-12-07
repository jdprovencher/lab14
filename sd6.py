import torch, wave, numpy as np
from transformers import AutoProcessor, MusicgenForConditionalGeneration

processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
model = MusicgenForConditionalGeneration.from_pretrained(
    "facebook/musicgen-small", torch_dtype=torch.float16
).to("cuda")

inputs = processor(text=["melodic trap and psychedelic R&B beat"], return_tensors="pt").to("cuda")

with torch.no_grad():
    audio = model.generate(**inputs, max_new_tokens=200, do_sample=True, top_k=250)

samples = audio[0, 0].float().cpu().numpy()
samples = np.clip(samples, -1, 1)
pcm = (samples * 32767).astype(np.int16)

with wave.open("musicgen_output.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(32000)
    wf.writeframes(pcm.tobytes())
