"""Lets the user attach a screenshot from the video to a question."""
import base64
import io

from PIL import Image

from config import settings
from generation import prompts
from generation.llm import chat


def to_data_url(image_bytes, max_side=1280):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def describe_image(image_bytes, question):
    content = [
        {"type": "text", "text": prompts.DESCRIBE_IMAGE.format(question=question)},
        {"type": "image_url", "image_url": {"url": to_data_url(image_bytes)}},
    ]
    return chat(
        [{"role": "user", "content": content}], settings.VISION_MODEL, max_tokens=2000
    )
