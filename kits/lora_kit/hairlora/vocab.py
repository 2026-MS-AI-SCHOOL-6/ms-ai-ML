"""지시문. 학습 데이터의 지시문과 서비스 요청의 지시문이 같은 틀 · 같은 태그로 만들어져야 LoRA가 배운 "스위치"가 맞는다

스타일: 데이터셋 lora/vocab.json의 틀 (태그 판 hairstyle-tags-v3)
  "Give this person this hairstyle: {style}, {length}, {curl}, {color}. Keep the face, clothes and background unchanged."
염색만: "Change this person's hair color to {색 이름}. Keep the hairstyle, face, clothes and background unchanged."
  색 이름 = 카탈로그(prompts.json) modelTag에서 끝의 " hair"를 뗀 것. 서비스는 BE가 "그대로" 값을 보내면 이 지시문을 쓴다
"""
import hashlib
import json
from pathlib import Path

from .paths import KIT

TAGS_VERSION = "hairstyle-tags-v3"
KINDS = ("style", "length", "curl", "color")
DYE_TMPL = "Change this person's hair color to {c}. Keep the hairstyle, face, clothes and background unchanged."


def prompt_key(prompt):
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]


class Vocab:
    """데이터셋의 lora/vocab.json (태그 · 틀)"""

    def __init__(self, data_root):
        v = json.loads((Path(data_root) / "lora" / "vocab.json").read_text(encoding="utf-8"))
        if v["version"] != TAGS_VERSION:
            raise SystemExit(f"데이터셋 태그 판이 {v['version']}입니다. 이 키트는 {TAGS_VERSION}에 맞춰져 있습니다")
        self.version = v["version"]
        self.template = v["prompt_template"]
        self.tag = {k: {e["enum"]: e["tag"] for e in v[k]} for k in KINDS}

    def prompt(self, style, length, curl, color):
        return self.template.format(tag_style=self.tag["style"][style], tag_length=self.tag["length"][length],
                                    tag_curl=self.tag["curl"][curl], tag_color=self.tag["color"][color])

    def prompt_from_tags(self, style, length, curl, color):
        """카탈로그 modelTag(글자)로 바로 만든다. 서비스와 평가가 쓰는 길"""
        return self.template.format(tag_style=style, tag_length=length, tag_curl=curl, tag_color=color)


def catalogue():
    """서비스 카탈로그 사본 (prompts.json: 색 19 · 스타일 29 · 기장 5 · 컬 4 · 조합 88)"""
    return json.loads((KIT / "prompts.json").read_text(encoding="utf-8"))


def dye_prompt(color):
    """color: 카탈로그 색 한 줄 ({"id", "modelTag", "hexCode", ...})"""
    return DYE_TMPL.format(c=color["modelTag"].removesuffix(" hair"))
