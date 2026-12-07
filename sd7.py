import audioldm
import soundfile as sf

model = audioldm.build_model(
    ckpt_path="audioldm-s-full.ckpt"
)

waveform = audioldm.text_to_audio(
    model,
    "a computer error sound",
    duration=5.0
)

# Trim to 3.0 seconds (3.0s * 16000 Hz = 48000 samples)
sf.write("audioldm_output.wav", waveform.squeeze()[:48000], 16000)

