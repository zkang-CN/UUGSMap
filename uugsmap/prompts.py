# A compact template set adapted from common CLIP zero-shot evaluation practice.
openai_imagenet_template = [
    lambda c: f"a photo of a {c}.",
    lambda c: f"a satellite image of {c}.",
    lambda c: f"a remote sensing image of {c}.",
    lambda c: f"an aerial image of {c}.",
    lambda c: f"a Sentinel-2 image of {c}.",
]
