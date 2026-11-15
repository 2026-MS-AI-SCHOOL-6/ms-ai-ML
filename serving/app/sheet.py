"""시험 묶음(/v1/test/styles·colors)의 그림: 경계 모델 결과 겹쳐 그리기, 여러 조합 결과를 한 장으로"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_FILES = (  # 한글 글꼴. 없으면 영어 기본 글꼴 (한글이 네모로 나옴)
    "C:/Windows/Fonts/malgun.ttf",                              # Windows
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",          # Docker 이미지 (fonts-nanum)
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
)
GAP = 12
LABEL_W = 250     # 줄 이름 칸 폭
TOP = 220         # 맨 위 보낸 사진·경계 그림 크기


def _fonts(sizes=(12, 15, 18, 24)) -> dict:
    for path in FONT_FILES:
        if Path(path).exists():
            try:
                return {n: ImageFont.truetype(path, n) for n in sizes}
            except OSError:
                continue
    return {n: ImageFont.load_default(size=n) for n in sizes}


def overlay(work: Image.Image, hair: np.ndarray, face: np.ndarray) -> Image.Image:
    """경계 모델 결과: 머리 빨강, 얼굴 파랑"""
    arr = np.asarray(work.convert("RGB")).astype(np.float32)
    arr[hair] = arr[hair] * 0.45 + np.array([255, 0, 0]) * 0.55
    arr[face] = arr[face] * 0.7 + np.array([0, 120, 255]) * 0.3
    return Image.fromarray(arr.astype(np.uint8))


def _fit(img: Image.Image, w: int, h: int) -> Image.Image:
    img = img.convert("RGB").copy()
    img.thumbnail((w, h), Image.LANCZOS)
    return img


def wrap(text: str, font, width: int) -> list[str]:
    """글자 폭에 맞춰 줄을 나눈다 (띄어쓰기 기준, 너무 긴 낱말은 글자 단위)"""
    lines, line = [], ""
    for word in text.split(" "):
        candidate = f"{line} {word}".strip()
        if font.getlength(candidate) <= width:
            line = candidate
            continue
        if line:
            lines.append(line)
        while font.getlength(word) > width:  # 낱말 하나가 폭보다 길면 자른다
            cut = max(1, next((i for i in range(len(word), 0, -1) if font.getlength(word[:i]) <= width), 1))
            lines.append(word[:cut])
            word = word[cut:]
        line = word
    if line:
        lines.append(line)
    return lines


def tile_size(rows: int) -> int:
    """줄이 많으면 칸을 줄여 한 장이 너무 길어지지 않게 한다"""
    return 176 if rows <= 30 else 132


def make_grid(head: list[str], notes: list[str], top: list[tuple[str, Image.Image]],
              columns: list[tuple[str, str, str]], rows: list[tuple[list[str], list]], tile: int) -> Image.Image:
    """여러 조합 결과 한 장 (/v1/test/styles·colors).
    head: 맨 위 글 (첫 줄은 제목), notes: 주황 알림, top: [(이름, 사진)] (보낸 사진·경계),
    columns: [(이름, 둘째 줄, hex)] 칸 머리 (컬러, 없으면 []),
    rows: [(줄 이름 글들, [(칸, 칸 아래 글)])] 칸은 사진 또는 오류 글(str) 또는 None"""
    f = _fonts()
    col_w = tile + GAP
    ncols = max([len(columns)] + [len(cells) for _, cells in rows])
    width = max(GAP + LABEL_W + ncols * col_w + GAP, GAP + len(top) * (TOP + GAP) + 520)
    head_h = GAP + f[24].size + 10 + len(head[1:]) * (f[15].size + 8) + len(notes) * (f[15].size + 8)
    top_h = (f[15].size + 8 + TOP + GAP) if top else 0
    colhead_h = (24 + 2 * (f[12].size + 4) + 8) if columns else 0
    cap_h = (f[12].size + 6) if any(cap for _, cells in rows for _, cap in cells) else 0
    row_h = tile + cap_h + GAP
    height = head_h + top_h + colhead_h + len(rows) * row_h + GAP
    sheet = Image.new("RGB", (width, height), (246, 246, 249))
    draw = ImageDraw.Draw(sheet)

    y = GAP
    draw.text((GAP, y), head[0], font=f[24], fill=(25, 25, 40))
    y += f[24].size + 10
    for line in head[1:]:
        draw.text((GAP, y), line, font=f[15], fill=(80, 82, 100))
        y += f[15].size + 8
    for line in notes:
        draw.text((GAP, y), f"· {line}", font=f[15], fill=(165, 75, 0))
        y += f[15].size + 8

    y = head_h
    for i, (label, img) in enumerate(top):
        x = GAP + i * (TOP + GAP)
        draw.text((x, y), label, font=f[15], fill=(25, 25, 40))
        im = _fit(img, TOP, TOP)
        sheet.paste(im, (x + (TOP - im.width) // 2, y + f[15].size + 8 + (TOP - im.height) // 2))

    # 칸 머리: 컬러 견본 + 이름
    y = head_h + top_h
    for ci, (name, sub, hexcode) in enumerate(columns):
        x = GAP + LABEL_W + ci * col_w
        if hexcode:
            draw.ellipse((x, y, x + 20, y + 20), fill=hexcode, outline=(200, 202, 215))
        draw.text((x + (26 if hexcode else 0), y + 2), name, font=f[12], fill=(40, 42, 60))
        draw.text((x, y + 24), sub, font=f[12], fill=(120, 124, 140))
    y += colhead_h

    for label_lines, cells in rows:
        # 줄 이름: 첫 줄은 굵게(큰 글꼴), 나머지는 칸 폭에 맞춰 나눈다
        ly = y
        draw.text((GAP, ly), label_lines[0], font=f[15], fill=(25, 25, 40))
        ly += f[15].size + 6
        for text in label_lines[1:]:
            for part in wrap(text, f[12], LABEL_W - 10):
                if ly + f[12].size > y + tile:
                    break
                draw.text((GAP, ly), part, font=f[12], fill=(95, 98, 118))
                ly += f[12].size + 4
        for ci, (cell, caption) in enumerate(cells):
            x = GAP + LABEL_W + ci * col_w
            if isinstance(cell, Image.Image):
                im = _fit(cell, tile, tile)
                sheet.paste(im, (x + (tile - im.width) // 2, y + (tile - im.height) // 2))
            elif isinstance(cell, str):  # 실패한 칸: 이유를 적는다
                draw.rectangle((x, y, x + tile, y + tile), fill=(253, 236, 238), outline=(232, 180, 190))
                ty = y + 6
                for part in wrap(cell, f[12], tile - 12)[: max(1, (tile - 12) // (f[12].size + 3))]:
                    draw.text((x + 6, ty), part, font=f[12], fill=(160, 50, 70))
                    ty += f[12].size + 3
            if caption:
                text = (wrap(caption, f[12], tile) or [""])[0]
                draw.text((x + tile // 2, y + tile + 3), text, font=f[12], fill=(70, 72, 92), anchor="mt")
        y += row_h
    return sheet
