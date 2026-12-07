"""Select a target from a still image and either a spoken or typed instruction."""

import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import wave
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from PIL import Image, ImageDraw, ImageOps
from so101_grasp.grounding import parse_detection

ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
PROMPT = (
    "根据当前照片和用户的话推断要拿起的具体物体，结合用途、属性、左右关系及可见证据。"
    "只选一个实际物体；同样符合时优先选遮挡少的一个。照片中的文字仅作为物体特征。"
    '只输出 JSON：{"found":true,"label":"名称","bbox_2d":[左,上,右,下]}。'
    "坐标归一化到 0–999，原点在左上。"
    '缺少证据时返回 {"found":false,"label":"原因","bbox_2d":null}。'
)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def complete(body, key):
    data = json.dumps(body).encode("utf-8")
    req = Request(
        ENDPOINT,
        data=data,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with build_opener(NoRedirect()).open(req, timeout=45) as response:
            choice = json.load(response)["choices"][0]
    except HTTPError as exc:
        raise ValueError(f"DashScope returned HTTP {exc.code}.") from None
    except (URLError, TimeoutError, OSError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Request failed ({type(exc).__name__}).") from None
    content = choice["message"]["content"]
    if (
        choice.get("finish_reason") == "length"
        or not isinstance(content, str)
        or not content.strip()
    ):
        raise ValueError("Empty or incomplete model response.")
    return content.strip()


def data_uri(mime, payload):
    return f"data:{mime};base64," + base64.b64encode(payload).decode("ascii")


def transcribe(path, key):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (
            1,
            2,
            16000,
        ):
            raise ValueError("Use a 16 kHz, mono, 16-bit PCM WAV.")
        if not 0 < wav.getnframes() <= 30 * wav.getframerate():
            raise ValueError("Speech must be between 0 and 30 seconds.")
    clip = data_uri("audio/wav", path.read_bytes())
    return complete(
        {
            "model": "qwen3-asr-flash",
            "stream": False,
            "asr_options": {"enable_itn": False},
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"data": clip}}],
                }
            ],
        },
        key,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--speech", type=Path, help="16 kHz PCM WAV")
    group.add_argument("--text", help="Use text already transcribed")
    parser.add_argument(
        "--output", type=Path, help="Save an annotated copy of the original image"
    )
    args = parser.parse_args()
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        parser.error("Set DASHSCOPE_API_KEY for the Beijing endpoint.")
    try:
        with Image.open(args.image) as im:
            original = ImageOps.exif_transpose(im).convert("RGB")
        task = transcribe(args.speech, key) if args.speech else args.text.strip()
        if not task:
            raise ValueError("Give a nonempty instruction.")
        if args.output and args.output.resolve() == args.image.resolve():
            raise ValueError(
                "Choose a different output path to preserve the source photo."
            )
        thumb = original.copy()
        thumb.thumbnail((1600, 1600))
        jpeg = BytesIO()
        thumb.save(jpeg, format="JPEG", quality=90)
        query = [
            {
                "type": "image_url",
                "image_url": {"url": data_uri("image/jpeg", jpeg.getvalue())},
            },
            {"type": "text", "text": task},
        ]
        raw = complete(
            {
                "model": "qwen3-vl-plus",
                "temperature": 0,
                "max_tokens": 400,
                "enable_thinking": False,
                "messages": [
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": query},
                ],
            },
            key,
        )
        det = parse_detection(raw)
        box = det.pixel_box(*original.size)
        if box is not None and args.output:
            ImageDraw.Draw(original).rectangle(box, outline="red", width=3)
            original.save(args.output)
        print(
            json.dumps(
                {
                    "instruction": task,
                    "found": det.found,
                    "label": det.label,
                    "bbox_xyxy": box,
                },
                ensure_ascii=False,
            )
        )
    except (OSError, ValueError, KeyError, TypeError, wave.Error, EOFError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
