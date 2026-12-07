import torch
from diffusers import Flux2KleinPipeline
from transformers import BitsAndBytesConfig, Qwen3ForCausalLM

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

text_encoder = Qwen3ForCausalLM.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B",
    subfolder="text_encoder",
    quantization_config=bnb_config,
    dtype=torch.bfloat16,
)

pipe = Flux2KleinPipeline.from_pretrained(
    "cukrus/FLUX.2-klein-4B-bnb-nf4",
    text_encoder=text_encoder,
    dtype=torch.bfloat16,
).to("cuda")

prompt = "A vivid red moose sitting calmly in deep white snow, soft natural winter lighting, detailed fur texture, crisp forest background, photorealistic"

image = pipe(
    prompt=prompt,
    num_inference_steps=4,
    guidance_scale=1.0,
    width=1024,
    height=1024,
).images[0]

image.save("red_moose.png")
print("Saved image to red_moose.png")

