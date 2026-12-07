import torch
from diffusers import StableDiffusionPipeline

# 1. Load the base model (same as your Recipe 1)
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None
).to("cuda")
pipe.enable_attention_slicing()

# 2. Load the LoRA (replace with the actual SD1.5 pixel art LoRA you found)
pipe.load_lora_weights(
    "artificialguybr/pixelartredmond-1-5v-pixel-art-loras-for-sd-1-5",  # Hugging Face repo ID or local path
    weight_name="PixelArtRedmond15V-PixelArt-PIXARFK.safetensors",
    adapter_name="pixel"
)

# 3. Adjust LoRA strength
# 1.0 is the default; try 0.8-1.2 for an obvious effect
# Above 1.5 may cause oversaturation or artifacts
pipe.fuse_lora(adapter_names=["pixel"], lora_scale=1.0)

# 4. Generate
prompt = "Party at a McDonalds, high detail"
image = pipe(prompt, num_inference_steps=25).images[0]
image.save("pixel_art_result.png")
