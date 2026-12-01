import argparse
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import traceback

from PIL import Image
import torch
from transformers import AutoProcessor, AutoTokenizer, Qwen2_5_VLForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = str(REPO_ROOT / "checkpoints" / "AnomalyR1")
DEFAULT_IMAGE_PATH = str(Path(__file__).resolve().parent / "test.png")

log_dir = "inference_logs"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f"inference_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("VLM-Inference")

_MODEL = None
_PROCESSOR = None
_TOKENIZER = None


def resolve_device_and_dtype(device: str = "auto", dtype: str = "auto"):
    """Select target device map and torch dtype based on hardware availability."""
    target_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if dtype == "auto":
        # float16 is often unsupported on CPU ops; bfloat16 keeps memory around ~7.5 GB for 3B models.
        target_dtype = torch.bfloat16
    else:
        target_dtype = getattr(torch, dtype)
    device_map = "auto" if target_device == "cuda" else "cpu"
    return target_device, device_map, target_dtype


def load_model_and_processor(model_path: str = DEFAULT_MODEL_PATH, device: str = "auto", dtype: str = "auto"):
    """Load the AnomalyR1 Qwen2.5-VL model, processor, and tokenizer once."""
    global _MODEL, _PROCESSOR, _TOKENIZER
    target_device, device_map, target_dtype = resolve_device_and_dtype(device, dtype)
    logger.info(f"Loading model from {model_path} (device={target_device}, dtype={target_dtype})")

    _MODEL = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=target_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    _MODEL.eval()
    _PROCESSOR = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    _TOKENIZER = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    logger.info("Model, processor and tokenizer loaded successfully")
    return _MODEL, _PROCESSOR, _TOKENIZER


def prepare_image(image_path: str, max_width: int = 1000, max_height: int = 800) -> Image.Image:
    """Open an image as RGB and cap dimensions to keep CPU/GPU visual token count bounded."""
    image = Image.open(image_path).convert("RGB")
    if image.width > max_width or image.height > max_height:
        ratio = min(max_width / image.width, max_height / image.height)
        new_size = (int(image.width * ratio), int(image.height * ratio))
        image = image.resize(new_size, Image.LANCZOS)
    return image


def extract_tag_content(text: str, tag: str) -> str:
    """Extract the content between the last <tag>...</tag> pair, or empty string if absent."""
    start_tag = f"<{tag}>"
    end_tag = f"</{tag}>"
    start = text.rfind(start_tag)
    end = text.rfind(end_tag)
    if start != -1 and end != -1 and start < end:
        return text[start + len(start_tag):end].strip()
    return ""


CHOICE_SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a choice question, and the Assistant solves it. "
    "The assistant first thinks about the reasoning process in the mind and then provides the user with the answer."
    "Respond with your reasoning in <think> </think> tags "
    "followed by a single letter answer in <answer> </answer> tags."
)
DEFAULT_OPTIONS = ["A. No.", "B. Yes."]


def build_prompt_and_images(
    processor,
    image_path: str,
    question: str,
    ref_images=None,
    mode: str = "choice",
    options=None,
):
    """Build chat-formatted multimodal prompt and ordered image list (0-shot or few-shot)."""
    if mode == "choice":
        option_list = options if options else DEFAULT_OPTIONS
        options_block = "\n".join(option_list)
        instruction = f"{question}\n{options_block}\n\n{CHOICE_SYSTEM_PROMPT}"
    else:
        instruction = (
            f"{question} First output the thinking process in <think> </think> tags "
            "and then output the final answer in <answer> </answer> tags. "
            "Output the final answer in JSON format."
        )

    images = []
    content = []

    if ref_images:
        content.append(
            {
                "type": "text",
                "text": f"Following is {len(ref_images)} normal sample image(s) for reference:\n",
            }
        )
        for ref_path in ref_images:
            images.append(prepare_image(ref_path))
            content.append({"type": "image"})
        content.append({"type": "text", "text": "\nTest image:\n"})

    images.append(prepare_image(image_path))
    content.append({"type": "image"})
    content.append({"type": "text", "text": f"\n\n{instruction}"})

    messages = [{"role": "user", "content": content}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt, images


def run_inference(
    image_path: str,
    question: str,
    log_results: bool = True,
    model=None,
    processor=None,
    tokenizer=None,
    max_new_tokens: int = 512,
    ref_images=None,
    mode: str = "choice",
    options=None,
):
    """Run visual anomaly reasoning inference on a single image (0-shot or few-shot)."""
    if model is None or processor is None or tokenizer is None:
        if _MODEL is None:
            load_model_and_processor()
        model, processor, tokenizer = _MODEL, _PROCESSOR, _TOKENIZER

    logger.info(f"Running inference on image: {image_path} (mode={mode})")
    if ref_images:
        logger.info(f"Using {len(ref_images)} reference image(s): {ref_images}")
    logger.info(f"Question: {question}")

    try:
        prompt, images = build_prompt_and_images(
            processor,
            image_path=image_path,
            question=question,
            ref_images=ref_images,
            mode=mode,
            options=options,
        )

        inputs = processor(
            text=[prompt],
            images=images,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )

        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(generated_ids, skip_special_tokens=True)

        thinking = extract_tag_content(response, "think")
        answer = extract_tag_content(response, "answer")

        if log_results:
            print("\n--- Raw Response ---")
            print(response)
            print("--------------------\n")
            print("--- Extracted Thinking ---")
            print(thinking)
            print("\n--- Extracted Answer ---")
            print(answer)
            print("-------------------------")

        return {
            "image_path": image_path,
            "ref_images": list(ref_images) if ref_images else [],
            "mode": mode,
            "question": question,
            "options": list(options) if options else (DEFAULT_OPTIONS if mode == "choice" else []),
            "raw_response": response,
            "thinking": thinking,
            "answer": answer,
        }

    except Exception as e:
        logger.error(f"Error during inference: {str(e)}")
        logger.error(traceback.format_exc())
        return {
            "error": str(e),
            "image_path": image_path,
            "ref_images": list(ref_images) if ref_images else [],
            "mode": mode,
            "question": question,
        }


def batch_inference(image_paths, questions=None, output_file=None, max_new_tokens: int = 512):
    """Run inference sequentially over a list of images and optionally save JSON results."""
    results = []

    if questions is None or isinstance(questions, str):
        default_question = questions or "Is it a bad object?"
        questions = [default_question] * len(image_paths)

    logger.info(f"Starting batch inference on {len(image_paths)} images")

    for img_path, question in zip(image_paths, questions):
        result = run_inference(img_path, question, log_results=True, max_new_tokens=max_new_tokens)
        results.append(result)

    if output_file:
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Batch results saved to {output_file}")

    return results


def main():
    parser = argparse.ArgumentParser(description="AnomalyR1 single-image inference (CPU or GPU)")
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH, help="Local path or HF model ID")
    parser.add_argument("--image_path", type=str, default=DEFAULT_IMAGE_PATH, help="Path to the input image")
    parser.add_argument(
        "--ref_image",
        type=str,
        nargs="+",
        default=None,
        help="Optional normal reference image path(s) for 1-shot / few-shot comparison",
    )
    parser.add_argument(
        "--question",
        type=str,
        default="Is there any defect in the object?",
        help="Question asked about the image",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="choice",
        choices=["choice", "json"],
        help="Prompt format: 'choice' matches GRPO training (A/B/C/D), 'json' uses free JSON output",
    )
    parser.add_argument(
        "--options",
        type=str,
        nargs="+",
        default=None,
        help="Multiple-choice options when --mode choice (default: 'A. No.' 'B. Yes.')",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float32", "float16"])
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--output_file", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    load_model_and_processor(args.model_path, device=args.device, dtype=args.dtype)
    result = run_inference(
        args.image_path,
        args.question,
        log_results=True,
        max_new_tokens=args.max_new_tokens,
        ref_images=args.ref_image,
        mode=args.mode,
        options=args.options,
    )

    if args.output_file:
        with open(args.output_file, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info(f"Result saved to {args.output_file}")


if __name__ == "__main__":
    main()
