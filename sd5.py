# Note: Z-Image Turbo's native path uses a custom inference script.
# This is a simplified diffusers-style loader; check the reference for
# the official FP8 weights and offload configuration.
import torch
from diffusers import AutoPipelineForText2Image

pipe = AutoPipelineForText2Image.from_pretrained(
    "Tongyi-MAI/Z-Image-Turbo",
    dtype=torch.bfloat16
)

pipe.enable_sequential_cpu_offload()

pipe.vae.enable_tiling()
pipe.vae.enable_slicing()


image = pipe(
    "a cup of coffee on a office desk with sugar",
    num_inference_steps=9,
    guidance_scale=0.0
).images[0]
image.save("zimage_output.png")
