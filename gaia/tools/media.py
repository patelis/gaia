"""Multimodal tools: lazy VLM image analysis and ASR audio transcription."""
import base64
import os
from pathlib import Path

from huggingface_hub import InferenceClient
from langchain_core.tools import tool

from gaia.utils import get_hf_token, load_config, load_prompt

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

_DEFAULT_VLM_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"
_DEFAULT_ASR_MODEL = "openai/whisper-large-v3"
_DEFAULT_PROVIDER = "auto"

_media_config: dict | None = None
_vlm_system_prompt: str | None = None
_clients: dict[str, InferenceClient] = {}


def _get_media_config() -> dict:
    """Lazily load and cache VLM/ASR configuration with defaults."""
    global _media_config
    if _media_config is None:
        cfg = {}
        try:
            cfg = load_config() or {}
        except Exception:
            cfg = {}
        models = cfg.get("models") or {}
        vlm = models.get("vlm") or {}
        asr = models.get("asr") or {}
        _media_config = {
            "vlm": {
                "model_name": vlm.get("model_name") or _DEFAULT_VLM_MODEL,
                "provider": vlm.get("provider") or _DEFAULT_PROVIDER,
            },
            "asr": {
                "model_name": asr.get("model_name") or _DEFAULT_ASR_MODEL,
                "provider": asr.get("provider") or _DEFAULT_PROVIDER,
            },
        }
    return _media_config


def _get_vlm_system_prompt() -> str:
    """Lazily load and cache the VLM instruction prompt."""
    global _vlm_system_prompt
    if _vlm_system_prompt is None:
        prompt_path = _PROMPTS_DIR / "vlm_prompt.yaml"
        if prompt_path.exists():
            _vlm_system_prompt = load_prompt(str(prompt_path)).content
        else:
            _vlm_system_prompt = (
                "Analyze the provided image thoroughly and answer the specific question accurately."
            )
    return _vlm_system_prompt


def _get_client(provider: str = _DEFAULT_PROVIDER) -> InferenceClient:
    """Lazily instantiate and cache an InferenceClient for the given provider."""
    provider_key = provider or _DEFAULT_PROVIDER
    client = _clients.get(provider_key)
    if client is None:
        client = InferenceClient(provider=provider_key, api_key=get_hf_token())
        _clients[provider_key] = client
    return client


@tool
def analyze_image(image_path: str, question: str) -> str:
    """Analyze an image using a Vision Language Model to answer a specific question.

    Args:
        image_path: Path to the local image file (JPG, PNG, WEBP, GIF, BMP).
        question: The targeted question to answer about the image.

    Returns:
        A detailed answer based on the visual content, or an error string.
    """
    try:
        if not os.path.exists(image_path):
            return f"[analyze_image] image file not found at {image_path}"

        with open(image_path, "rb") as img_file:
            image_data = base64.b64encode(img_file.read()).decode("utf-8")

        ext = Path(image_path).suffix.lower().lstrip(".")
        mime_type = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext or 'png'}"
        image_url = f"data:{mime_type};base64,{image_data}"

        vlm_cfg = _get_media_config()["vlm"]
        client = _get_client(vlm_cfg["provider"])
        system_prompt = _get_vlm_system_prompt()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": f"{system_prompt}\n\nQuestion: {question}"},
                ],
            }
        ]

        output = client.chat_completion(
            messages=messages,
            model=vlm_cfg["model_name"],
            max_tokens=1000,
        )
        return output.choices[0].message.content
    except Exception as exc:
        return f"[analyze_image] VLM call failed: {exc}"


def transcribe_audio(audio_path: str) -> str:
    """Transcribe a local audio file (MP3, WAV, FLAC, OGG, M4A) using Whisper ASR."""
    if not os.path.exists(audio_path):
        return f"[transcribe_audio] file not found at {audio_path}"

    file_size = os.path.getsize(audio_path)
    if file_size == 0:
        return f"[transcribe_audio] file is empty at {audio_path}"

    asr_cfg = _get_media_config()["asr"]
    model_name = asr_cfg["model_name"]
    try:
        with open(audio_path, "rb") as audio_file:
            audio_bytes = audio_file.read()
        client = _get_client(asr_cfg["provider"])
        result = client.automatic_speech_recognition(
            audio=audio_bytes,
            model=model_name,
        )
        return f"Audio Transcription:\n{result.text}"
    except Exception as exc:
        return (
            f"[transcribe_audio] ASR call failed for {audio_path} ({file_size} bytes) "
            f"with model '{model_name}': {type(exc).__name__}: {exc}"
        )
