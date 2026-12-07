import os
from acestep.handler import AceStepHandler
from acestep.llm_inference import LLMHandler
from acestep.inference import GenerationParams, GenerationConfig, generate_music

PROJECT_ROOT = "/home/rbl/teamZ-gen/ACE-Step-1.5"
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

dit_handler = AceStepHandler()
llm_handler = LLMHandler()

dit_handler.initialize_service(
    project_root=PROJECT_ROOT,
    config_path="acestep-v15-turbo",
    device="cuda",
    offload_to_cpu=True,
)

llm_handler.initialize(
    checkpoint_dir=CHECKPOINT_DIR,
    lm_model_path="acestep-5Hz-lm-0.6B",
    backend="pt",
    device="cuda",
    offload_to_cpu=True,
)

params = GenerationParams(
    caption="a terrible song played on recorder that is really off tune.",
    lyrics="[Instrumental]",
    instrumental=True,
    duration=30,
)
config = GenerationConfig(batch_size=1, audio_format="wav")
result = generate_music(dit_handler, llm_handler, params, config)

if result.success:
    for audio in result.audios:
        print(f"Saved to: {audio['path']}")
else:
    print(f"Error: {result.error}")

