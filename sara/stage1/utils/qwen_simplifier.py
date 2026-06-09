"""Qwen3-VL prompt simplifier for SAM 3.1 entity grounding.

Long MTSS entity descriptions ("A young Caucasian male with fair skin, short
curly light brown hair...") are typically too verbose for the SAM 3.1 text
prompt encoder, which prefers short noun phrases (1-4 words). This module
asks a remote Qwen3-VL chat server (served via ``sglang`` over an OpenAI-
compatible HTTP API) to rewrite each description into a SAM-friendly phrase,
and to optionally produce a per-entity bounding box used to disambiguate
multiple instances of the same category in one frame.

Why a remote server instead of an in-process load? Loading a 4B-class LLM
inside the same Python process as Wan2.2 + V-JEPA + SAM 3.1 + the trainable
aligner triggers FSDP CUDA memory corruption on most setups. Hosting Qwen
on a separate process (or node) and calling it over HTTP is the clean fix.

Bring up the server with::

    bash scripts/run_sglang_server.sh

and point the trainer at it via::

    --qwen_simplify_api http://<host>:<port>/v1
    --qwen_simplify_model <model name registered on the server>

The simplifier is entirely optional — when ``--qwen_simplify_api`` is not
set, training falls back to using the raw MTSS descriptions as SAM prompts.
"""

from __future__ import annotations

import base64
import io
import logging
import re
from typing import List, Optional, Tuple

from openai import OpenAI

logger = logging.getLogger(__name__)


class QwenPromptSimplifier:
    """Wraps a remote Qwen3-VL chat server (sglang) for SAM 3.1 prompt rewriting."""

    def __init__(
        self,
        api_base: str = "http://localhost:8000/v1",
        model: str = "Qwen/Qwen3-VL-4B-Instruct",
    ):
        self.client = OpenAI(base_url=api_base, api_key="EMPTY")
        self.model = model
        self._cache: dict = {}
        logger.info(
            f"QwenPromptSimplifier: sglang API at {api_base} (model={model})"
        )

    # ------------------------------------------------------------------
    # Internal: chat completion helper
    # ------------------------------------------------------------------

    def _chat(
        self,
        messages,
        max_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 1.0,
        presence_penalty: float = 2.0,
        extra_body: Optional[dict] = None,
    ) -> str:
        body = extra_body or {}
        body.setdefault("chat_template_kwargs", {"enable_thinking": False})
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            extra_body=body,
        )
        return resp.choices[0].message.content.strip()

    # ------------------------------------------------------------------
    # Public: prompt simplification
    # ------------------------------------------------------------------

    def simplify(self, description: str, entity_mode: bool = False) -> str:
        """Rewrite a single MTSS entity description into a short SAM prompt.

        Args:
            description: full MTSS entity sentence.
            entity_mode: when True (paper default for entity-separated
                supervision), keep the most distinctive adjective so multiple
                same-category entities can be told apart (e.g. "red-dressed
                woman" vs "blue-dressed woman"). When False, collapse to a
                bare category noun (e.g. "person").
        """
        cache_key = (description, entity_mode)
        if cache_key in self._cache:
            return self._cache[cache_key]

        if entity_mode:
            prompt_text = (
                'Simplify this description to a short noun phrase (2-5 words) '
                'for visual grounding. Keep the most visually distinctive '
                'adjective(s) that distinguish this entity from others of the '
                'same type (e.g. color, clothing, hair). '
                'Format: [adjective] [noun].\n\n'
                f'Description: "{description}"\n'
                'Simplified:'
            )
        else:
            prompt_text = (
                'Simplify this object description to 1-4 words for visual '
                'detection. Keep only the core noun with one key modifier. '
                'Do NOT include actions, emotions, or relationships.\n\n'
                f'Description: "{description}"\n'
                'Simplified:'
            )

        messages = [{"role": "user", "content": prompt_text}]
        try:
            raw_text = self._chat(
                messages, max_tokens=128,
                temperature=0.7, top_p=0.8, presence_penalty=1.5,
                extra_body={
                    "top_k": 20,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
        except Exception as e:
            logger.warning(f"Qwen API call failed: {e}")
            return self._fallback(description, cache_key)

        result = raw_text.strip('"\'').strip()
        words = result.split()[:6]
        result = " ".join(words) if words else description.split()[0]

        # Reject garbage (mostly punctuation / non-alpha).
        alpha_chars = sum(1 for c in result if c.isalpha())
        if alpha_chars < 2 or re.fullmatch(r'[^a-zA-Z\u4e00-\u9fff]+', result):
            logger.warning(
                f'Qwen simplify produced garbage: {repr(raw_text[:200])}'
            )
            return self._fallback(description, cache_key)

        self._cache[cache_key] = result
        return result

    def simplify_batch(
        self,
        descriptions: List[str],
        entity_mode: bool = False,
    ) -> List[str]:
        """Batch wrapper around :meth:`simplify` (cached)."""
        return [self.simplify(d, entity_mode=entity_mode) for d in descriptions]

    def _fallback(self, description: str, cache_key) -> str:
        words = [w for w in description.split() if any(c.isalpha() for c in w)]
        result = ' '.join(words[:3]) if words else 'object'
        self._cache[cache_key] = result
        return result

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    # ------------------------------------------------------------------
    # Public: bounding-box detection (used to disambiguate same-category
    # entities before SAM 3.1 multi-object grounding).
    # ------------------------------------------------------------------

    @staticmethod
    def _pil_to_data_url(pil_img) -> str:
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"

    @staticmethod
    def _parse_bbox(response_text: str) -> Optional[Tuple[float, float, float, float]]:
        """Parse a Qwen3-VL bbox response into (x, y, w, h) in [0, 1]."""
        for pattern in (
            r'<\|box_start\|>\s*\((\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\)\s*,\s*\((\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\)\s*<\|box_end\|>',
            r'\((\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\)\s*,?\s*\((\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\)',
            r'\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]',
        ):
            m = re.search(pattern, response_text)
            if not m:
                continue
            vals = [float(v) for v in m.groups()]
            # Qwen often emits bbox coordinates in the 0-1000 range.
            if any(v > 1.0 for v in vals):
                vals = [v / 1000.0 for v in vals]
            x1, y1, x2, y2 = vals
            xn = max(0.0, min(x1, x2))
            yn = max(0.0, min(y1, y2))
            w = min(1.0, max(x1, x2)) - xn
            h = min(1.0, max(y1, y2)) - yn
            if w > 0.01 and h > 0.01:
                return (xn, yn, w, h)
        return None

    def detect_bbox(
        self,
        description: str,
        frame_pil,
    ) -> Optional[Tuple[float, float, float, float]]:
        """Ask Qwen3-VL for the bounding box of ``description`` in ``frame_pil``."""
        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": self._pil_to_data_url(frame_pil)}},
                {"type": "text",
                 "text": f"Detect and locate: {description}\nOutput the bounding box."},
            ],
        }]
        try:
            response = self._chat(
                messages, max_tokens=256,
                temperature=0.7, top_p=0.8, presence_penalty=1.5,
                extra_body={
                    "top_k": 20,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
        except Exception as e:
            logger.warning(f"Qwen bbox API call failed: {e}")
            return None
        return self._parse_bbox(response)

    def detect_bboxes_batch(
        self,
        descriptions: List[str],
        frame_pil,
    ) -> List[Optional[Tuple[float, float, float, float]]]:
        return [self.detect_bbox(d, frame_pil) for d in descriptions]
