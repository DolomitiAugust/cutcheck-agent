"""Optional one-GPU Qwen policy for a ModelScope Notebook.

Importing this module uses only the standard library and CutCheck. Explicitly
calling load() downloads weights into the current machine's ModelScope cache.
"""
import json

from . import vision

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"


def load():
    """Initialize once in the GPU runtime, then reuse the returned chooser."""
    try:
        import torch
    except ImportError:
        raise vision.VisionError("Use a ModelScope GPU image with PyTorch installed.") from None
    if not torch.cuda.is_available():
        raise vision.VisionError("GPU unavailable. No model weights were requested.")

    try:
        from modelscope import snapshot_download
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    except (ImportError, RuntimeError):
        raise vision.VisionError(
            "Check modelscope, Pillow, transformers 4.57.x and the torch/torchvision pair."
        ) from None

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    try:
        path = snapshot_download(MODEL_ID)
    except Exception as exc:
        raise vision.VisionError(
            f"ModelScope download failed ({type(exc).__name__}). Check network and disk."
        ) from None
    try:
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, dtype=dtype, local_files_only=True
        ).to("cuda").eval()
    except Exception as exc:
        raise vision.VisionError(
            f"Qwen loading failed ({type(exc).__name__}). Check package versions and GPU memory."
        ) from None

    def choose(brief, observation, frames, history, skill="", *, hide_motion=False):
        if len(frames) != 2 or not all(
            isinstance(f, str) and f.startswith("data:image/jpeg;base64,") for f in frames
        ):
            raise vision.VisionError("Expected two inline JPEG frames.")
        system, state = vision.prompt_for_model(
            brief, observation, history, skill, hide_motion=hide_motion
        )
        # Use the same visible state and system prompt as the hosted policy.
        parts = [{"type": "text", "text": json.dumps(state, ensure_ascii=False)}]
        parts.extend({"type": "image", "image": f} for f in frames)
        # ProcessorMixin in transformers 4.57.x scans *every* message for
        # media parts when tokenize=True, including the text-only system turn.
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": parts},
        ]
        try:
            with torch.inference_mode():
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors="pt",
                ).to(model.device)
                prompt_len = inputs["input_ids"].shape[1]
                generated = model.generate(**inputs, do_sample=False, max_new_tokens=160)
                # The decoder returns the prompt (including vision slots) as a prefix.
                completion = generated[:, prompt_len:]
                completion_len = completion.shape[1]
                content = processor.batch_decode(
                    completion, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0]
        except Exception as exc:
            raise vision.VisionError(f"Local Qwen inference failed ({type(exc).__name__}).") from None
        action, reason = vision.parse_decision(content)
        return action, reason[:500], {
            "prompt_tokens": prompt_len,
            "completion_tokens": completion_len,
            "total_tokens": prompt_len + completion_len,
        }

    return choose
