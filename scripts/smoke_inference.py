# 이미지 한 장과 질문을 받아 답변, 모델 준비 시간, 추론 시간을 출력

import argparse
import os
from pathlib import Path
from time import perf_counter

from app.inference.load_model import DEFAULT_ADAPTER, DEFAULT_BASE_MODEL, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image file does not exist: {args.image}")
    if not args.question.strip() or args.max_new_tokens < 1:
        parser.error("Provide a non-empty question and a positive token limit.")

    from dotenv import load_dotenv
    from PIL import Image

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    with Image.open(args.image) as source:
        image = source.convert("RGB")

    adapter_id = os.getenv("MODEL_ID") or DEFAULT_ADAPTER
    revision = os.getenv("MODEL_REVISION") or None
    started = perf_counter()
    inference = load_model(
        base_model=os.getenv("BASE_MODEL_ID") or DEFAULT_BASE_MODEL,
        adapter_id=adapter_id,
        revision=revision,
    )
    load_seconds = perf_counter() - started
    started = perf_counter()
    answer = inference.answer(image, args.question, args.max_new_tokens)
    inference_seconds = perf_counter() - started

    print(f"Model: {adapter_id}@{revision or 'main'}")
    print(f"Answer: {answer}")
    print(f"Load: {load_seconds:.2f}s | Inference: {inference_seconds:.2f}s")


if __name__ == "__main__":
    main()
