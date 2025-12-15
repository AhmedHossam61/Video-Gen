from diffusers import DiffusionPipeline
import torch
import os

pipe = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16,
    use_safetensors=True,
    variant="fp16"
).to("cuda")


def gen_image(prompt: str, aspect_ratio: str = "1:1") -> str:
    """
    Generate an image based on the given prompt and aspect ratio.
    Returns the saved image path.
    """

    # Aspect ratio handling
    ratios = {
        "1:1": (1024, 1024),
        "16:9": (1344, 768),
        "9:16": (768, 1344)
    }
    
    width, height = ratios.get(aspect_ratio, (1024, 1024))

    image = pipe(
        prompt=prompt,
        width=width,
        height=height
    ).images[0]

    os.makedirs("generated", exist_ok=True)
    image_path = "generated/generated_image.png"
    image.save(image_path)

    return image_path
