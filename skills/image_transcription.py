"""LlamaIndex reader that turns screenshots and design boards into text with Claude."""

import base64
import logging
from pathlib import Path

from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document

import config
from llm import ask_claude

TRANSCRIPTION_PROMPT = (
    "This image comes from product documentation: an app screen, user flow or "
    "design board. Transcribe all visible text in reading order, grouped by screen "
    "or section, and briefly describe what each screen shows and its purpose. "
    "Reply with plain text only."
)


class ImageTranscriptionReader(BaseReader):
    def load_data(self, file: Path, extra_info: dict | None = None) -> list[Document]:
        image = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": config.IMAGE_MEDIA_TYPES[file.suffix.lower()],
                "data": base64.standard_b64encode(file.read_bytes()).decode(),
            },
        }
        response = ask_claude(
            [
                {
                    "role": "user",
                    "content": [image, {"type": "text", "text": TRANSCRIPTION_PROMPT}],
                }
            ],
            effort=config.TRANSCRIPTION_EFFORT,
        )
        transcription = "".join(
            block.text for block in response.content if block.type == "text"
        )
        if not transcription:
            logging.warning(
                "Skipped %s: no transcription (%s)", file.name, response.stop_reason
            )
            return []
        return [Document(text=transcription, metadata=extra_info or {})]
