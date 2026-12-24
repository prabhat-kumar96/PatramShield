from __future__ import annotations

import base64
import io
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image


ABSTENTION_PATTERNS = [
    r"\[ABSTAIN\]",
    r"<abstain>",
    r"cannot\s+(?:read|verify|determine|extract)",
    r"illegible",
    r"too\s+blurry",
    r"insufficient\s+clarity",
]


@dataclass
class VLMResponse:
    raw_text: str
    parsed_json: Optional[Dict[str, Any]] = None
    mean_logprob: float = -0.15
    min_logprob: float = -0.45
    token_logprobs: List[float] = field(default_factory=list)
    native_abstained: bool = False
    backend_used: str = "mock"


def _detect_native_abstention(text: str, mean_logprob: float) -> bool:
    for pat in ABSTENTION_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            return True
    if mean_logprob < -1.8:
        return True
    return False


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class PatramInferenceClient:
    """Wrapper around Patram 1.5 (7B VLM) supporting vLLM, HuggingFace transformers, and mock mode."""

    def __init__(self, backend: Optional[str] = None, model_id: Optional[str] = None) -> None:
        self.backend = (backend or os.getenv("INFERENCE_BACKEND", "mock")).lower()
        self.model_id = model_id or os.getenv("PATRAM_MODEL_ID", "bharatgenai/Patram1.5-7B")
        self.vllm_url = os.getenv("VLLM_API_URL", "http://localhost:8000/v1")
        self._hf_model = None
        self._hf_processor = None

    def infer(
        self,
        image: Image.Image,
        prompt: str,
        mock_hint: Optional[Dict[str, Any]] = None,
    ) -> VLMResponse:
        if self.backend == "vllm":
            return self._infer_vllm(image, prompt)
        if self.backend == "transformers":
            return self._infer_transformers(image, prompt)
        return self._infer_mock(image, prompt, mock_hint=mock_hint)

    def _infer_vllm(self, image: Image.Image, prompt: str) -> VLMResponse:
        import requests

        b64 = _pil_to_base64(image)
        payload = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 1024,
            "logprobs": True,
            "top_logprobs": 2,
        }
        resp = requests.post(f"{self.vllm_url}/chat/completions", json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        text = choice["message"]["content"]
        lp_items = choice.get("logprobs", {}).get("content", [])
        token_lps = [float(item.get("logprob", -0.2)) for item in lp_items] or [-0.2]
        mean_lp = float(np.mean(token_lps))
        min_lp = float(np.min(token_lps))
        return VLMResponse(
            raw_text=text,
            parsed_json=_extract_json_block(text),
            mean_logprob=mean_lp,
            min_logprob=min_lp,
            token_logprobs=token_lps,
            native_abstained=_detect_native_abstention(text, mean_lp),
            backend_used="vllm",
        )

    def _infer_transformers(self, image: Image.Image, prompt: str) -> VLMResponse:
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as AutoVLMModel
        except ImportError:
            from transformers import AutoModelForVision2Seq as AutoVLMModel

        if self._hf_model is None:
            self._hf_processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
            self._hf_model = AutoVLMModel.from_pretrained(
                self.model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
            )
        inputs = self._hf_processor(text=prompt, images=image, return_tensors="pt").to(
            self._hf_model.device
        )
        with torch.no_grad():
            outputs = self._hf_model.generate(
                **inputs,
                max_new_tokens=768,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )
        seq = outputs.sequences[0][inputs["input_ids"].shape[1] :]
        text = self._hf_processor.decode(seq, skip_special_tokens=True)
        token_lps: List[float] = []
        for step_idx, scores in enumerate(outputs.scores):
            probs = torch.log_softmax(scores[0], dim=-1)
            tok_id = seq[step_idx]
            token_lps.append(float(probs[tok_id].item()))
        token_lps = token_lps or [-0.2]
        mean_lp = float(np.mean(token_lps))
        min_lp = float(np.min(token_lps))
        return VLMResponse(
            raw_text=text,
            parsed_json=_extract_json_block(text),
            mean_logprob=mean_lp,
            min_logprob=min_lp,
            token_logprobs=token_lps,
            native_abstained=_detect_native_abstention(text, mean_lp),
            backend_used="transformers",
        )

    def _infer_mock(
        self,
        image: Image.Image,
        prompt: str,
        mock_hint: Optional[Dict[str, Any]] = None,
    ) -> VLMResponse:
        """Deterministic mock backend that reacts to image degradation (blur/contrast) for testing."""
        arr = np.array(image.convert("L"))
        lap_var = float(cv2.Laplacian(arr, cv2.CV_64F).var())

        # Severe blur triggers lower logprobs and occasional native abstention
        if lap_var < 25.0:
            text = "[ABSTAIN] Document image is too blurry to reliably extract fields."
            return VLMResponse(
                raw_text=text,
                parsed_json=None,
                mean_logprob=-2.1,
                min_logprob=-3.4,
                token_logprobs=[-2.1, -2.5, -1.9],
                native_abstained=True,
                backend_used="mock",
            )

        base_payload: Dict[str, Any] = mock_hint.copy() if mock_hint else {
            "invoice_number": "INV-2026-0042",
            "gstin_seller": "27AABCU9603R1ZM",
            "gstin_buyer": "29AABCT1332L1ZT",
            "subtotal": 100000.0,
            "cgst": 9000.0,
            "sgst": 9000.0,
            "igst": 0.0,
            "grand_total": 118000.0,
            "po_number": "PO-2026-0018",
        }

        # Simulate slight confidence drop under moderate blur
        mean_lp = -0.12 if lap_var >= 80.0 else -0.58
        min_lp = -0.30 if lap_var >= 80.0 else -1.25
        text = json.dumps(base_payload)
        return VLMResponse(
            raw_text=text,
            parsed_json=base_payload,
            mean_logprob=mean_lp,
            min_logprob=min_lp,
            token_logprobs=[mean_lp] * 12,
            native_abstained=False,
            backend_used="mock",
        )
