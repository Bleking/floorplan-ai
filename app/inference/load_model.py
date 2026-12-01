# 베이스 모델과 연구 체크포인트를 로드하고, 평면도 이미지와 질문으로 답변 생성

from dataclasses import dataclass
from typing import Any


DEFAULT_BASE_MODEL = "liuhaotian/llava-v1.6-vicuna-7b"
DEFAULT_ADAPTER = "Bleking/llava-v1.6-vicuna-7b"
ADAPTER_FILES = (
    "config.json",
    "adapter_config.json",
    "adapter_model.safetensors",
    "non_lora_trainables.bin",
)


@dataclass
class LlavaInference:
    tokenizer: Any
    model: Any
    image_processor: Any
    conversation_mode: str = "llava_v1"

    def answer(self, image: Any, question: str, max_new_tokens: int = 64) -> str:
        import torch
        from llava.constants import (
            DEFAULT_IMAGE_TOKEN,
            DEFAULT_IM_END_TOKEN,
            DEFAULT_IM_START_TOKEN,
            IMAGE_TOKEN_INDEX,
        )
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token

        question = question.strip()
        if not question or DEFAULT_IMAGE_TOKEN in question or max_new_tokens < 1:
            raise ValueError("Provide a non-empty question without an image token and a positive token limit.")

        image_token = DEFAULT_IMAGE_TOKEN
        if self.model.config.mm_use_im_start_end:
            image_token = DEFAULT_IM_START_TOKEN + image_token + DEFAULT_IM_END_TOKEN

        conversation = conv_templates[self.conversation_mode].copy()
        conversation.append_message(conversation.roles[0], f"{image_token}\n{question}")
        conversation.append_message(conversation.roles[1], None)
        prompt = conversation.get_prompt()

        image = image.convert("RGB")
        vision_tower = self.model.get_vision_tower()
        image_batch = process_images([image], self.image_processor, self.model.config)
        images = [
            pixels.to(device=vision_tower.device, dtype=vision_tower.dtype)
            for pixels in image_batch
        ]
        input_ids = tokenizer_image_token(
            prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(self.model.get_input_embeddings().weight.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                images=images,
                image_sizes=[image.size],
                do_sample=False,
                max_new_tokens=max_new_tokens,
                use_cache=True,
            )
        return self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()


def load_model(
    base_model: str = DEFAULT_BASE_MODEL,
    adapter_id: str = DEFAULT_ADAPTER,
    revision: str | None = None,
) -> LlavaInference:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("LLaVA inference requires a CUDA GPU in this setup.")

    from pathlib import Path

    from huggingface_hub import snapshot_download
    from llava.model.builder import load_pretrained_model
    from llava.conversation import conv_templates
    from llava.utils import disable_torch_init

    # Match the upstream inference templates for the supported Llama-family checkpoints.
    conversation_mode = "chatml_direct" if "v1.6-34b" in base_model.lower() else "llava_v1"
    if "mistral" in base_model.lower():
        raise ValueError("This LoRA loader supports the Llama-family LLaVA checkpoints.")
    if conversation_mode not in conv_templates:
        raise RuntimeError(f"LLaVA template unavailable: {conversation_mode}")

    adapter_path = snapshot_download(
        repo_id=adapter_id, revision=revision, allow_patterns=list(ADAPTER_FILES)
    )
    missing = [name for name in ADAPTER_FILES if not (Path(adapter_path) / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing adapter files: {', '.join(missing)}")

    disable_torch_init()
    # The upstream loader selects its LoRA branch using the model name.
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=adapter_path,
        model_base=base_model,
        model_name="llava-lora",
    )
    model.eval()
    return LlavaInference(tokenizer, model, image_processor, conversation_mode)
