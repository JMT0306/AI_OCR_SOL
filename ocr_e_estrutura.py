import os
import json
import re
import time
from pathlib import Path
from datetime import datetime

import fitz  # pymupdf
import numpy as np
from PIL import Image, ImageOps
import easyocr
import requests
from tqdm import tqdm
import csv


# =========================
# CONFIG
# =========================
IN_DIR = Path("./entrada")
OUT_DIR = Path("./out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 260
LANGS = ["pt", "en"]
GPU = False

LMSTUDIO_BASE = "http://127.0.0.1:1234/v1"
LM_MODEL = "google/gemma-3-4b"
TIMEOUT_S = 180

PDF_EXT = {".pdf"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

reader = easyocr.Reader(LANGS, gpu=GPU)


# =========================
# REGEX (REGRAS DURAS)
# =========================
# NIF: 9 dígitos (aceita com "NIF:" ou perdido no texto, mas valida tamanho)
NIF_LABEL_REGEX = re.compile(r"(?i)\b(?:NIF|Contribuinte|VAT)\s*[:\-]?\s*([0-9\s]{9,20})\b")
NIF_9DIG_REGEX = re.compile(r"\b(\d{9})\b")

# Data (pt e iso)
DATE_PT = re.compile(r"\b([0-3]?\d)[/.-]([01]?\d)[/.-]((?:19|20)\d{2})\b")
DATE_ISO = re.compile(r"\b((?:19|20)\d{2})[-/.]([01]?\d)[-/.]([0-3]?\d)\b")

# Nº documento: apanha códigos tipo VC0792003/003922, NC1202600269, FTFA..., FT..., etc.
DOC_REGEX = re.compile(r"(?ix)\b(VC|NC|ND|FTFA|FT)\s*([A-Z0-9\/\-\.\s]{3,40})\b")

# Pedido: procurar primeiro por labels e capturar o número (não a label)
PEDIDO_LABEL_CAPTURE = re.compile(
    r"""(?ix)
    (V\s*/\s*(?:ENCOMENDA|ENC\.?|REF(?:ER[ÊE]NCIA)?|REFERENCIA|REF\.)|
     ORDEM\s+DE\s+COMPRA|
     PEDIDO(?:\s+DE\s*COMPRA)?|
     ENCOMENDA)
    \s*[:\-]?\s*
    ([0-9][0-9\s]{5,30})
    """
)

# fallback: número “parece pedido” (geralmente começa por 4, mas pode variar; aqui só dígitos 6-20)
PEDIDO_FALLBACK = re.compile(r"\b(4\d{5,19})\b")


# =========================
# HELPERS
# =========================
def lmstudio_healthcheck():
    try:
        r = requests.get(f"{LMSTUDIO_BASE}/models", timeout=5)
        return r.status_code == 200
    except:
        return False

def call_lmstudio(prompt: str):
    url = f"{LMSTUDIO_BASE}/chat/completions"
    payload = {
        "model": LM_MODEL,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": "Responde APENAS com JSON válido. Não inventes."},
            {"role": "user", "content": prompt},
        ],
    }
    r = requests.post(url, json=payload, timeout=TIMEOUT_S)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

def safe_json(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except:
        return None

def pdf_to_images(pdf_path: Path, dpi: int):
    doc = fitz.open(str(pdf_path))
    images = []
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    for i in range(doc.page_count):
        page = doc.load_page(i)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    doc.close()
    return images

def image_to_images(img_path: Path):
    img = Image.open(str(img_path))
    img = ImageOps.exif_transpose(img).convert("RGB")
    return [img]

def ocr_images_to_text(images):
    pages = []
    for i, img in enumerate(tqdm(images, desc="OCR páginas", leave=False)):
        arr = np.array(img)
        lines = reader.readtext(arr, detail=0, paragraph=True, rotation_info=[0, 90, 180, 270])
        page_text = "\n".join([ln.strip() for ln in lines if ln and ln.strip()])
        pages.append(f"--- PÁGINA {i+1} ---\n{page_text}")
    return "\n\n".join(pages)

def extract_nif(text: str):
    # 1) via label
    m = NIF_LABEL_REGEX.search(text)
    if m:
        digits = re.sub(r"\D+", "", m.group(1))
        if len(digits) == 9:
            return digits

    # 2) fallback qualquer 9 dígitos (pode ter ruído, mas melhor que CP)
    # (podes depois cruzar com lista de NIFs conhecidos se tiveres)
    m2 = NIF_9DIG_REGEX.search(text)
    return m2.group(1) if m2 else None

def extract_date(text: str):
    # preferir PT dd/mm/yyyy
    m = DATE_PT.search(text)
    if m:
        dd = m.group(1).zfill(2)
        mm = m.group(2).zfill(2)
        yyyy = m.group(3)
        return f"{dd}/{mm}/{yyyy}"

    # iso yyyy-mm-dd
    m2 = DATE_ISO.search(text)
    if m2:
        yyyy = m2.group(1)
        mm = m2.group(2).zfill(2)
        dd = m2.group(3).zfill(2)
        return f"{dd}/{mm}/{yyyy}"

    return None

def extract_num_documento(text: str):
    # devolve algo tipo "NC1202600269" ou "VC0792003/003922"
    for m in DOC_REGEX.finditer(text):
        prefix = m.group(1).upper()
        rest = re.sub(r"\s+", "", m.group(2))
        candidate = f"{prefix}{rest}"
        # filtro simples para evitar lixo demasiado curto
        if len(candidate) >= 8:
            return candidate
    return None

def extract_pedido(text: str):
    # 1) com label, mas devolve só o número
    m = PEDIDO_LABEL_CAPTURE.search(text)
    if m:
        digits = re.sub(r"\D+", "", m.group(2))
        if len(digits) >= 6:
            return digits

    # 2) fallback: começa por 4 (caso comum)
    m2 = PEDIDO_FALLBACK.search(text)
    if m2:
        return m2.group(1)

    return None

def build_prompt_fornecedor(ocr_text: str):
    return f"""
Do texto OCR abaixo, devolve APENAS o nome do fornecedor (empresa emissora do documento).
- Não devolvas moradas, códigos postais, nem nomes de cliente.
- Devolve só o nome (string) ou null.
Formato JSON obrigatório:

{{ "fornecedor_nome": null }}

TEXTO OCR:
\"\"\"{ocr_text}\"\"\"
""".strip()

def extract_fornecedor_nome(text: str):
    # heurística simples (sem LLM)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines[:35]:
        low = ln.lower()
        if any(k in low for k in ["nif", "contribuinte", "vat", "fatura", "factura", "invoice", "data", "pedido", "encomenda", "ordem", "total"]):
            continue
        if DATE_PT.search(ln) or DATE_ISO.search(ln):
            continue
        if len(ln) < 3 or len(ln) > 90:
            continue
        digits = sum(ch.isdigit() for ch in ln)
        if digits / max(len(ln), 1) > 0.25:
            continue
        return ln
    return None


def process_file(path: Path):
    base = path.stem
    txt_path = OUT_DIR / f"{base}.txt"
    json_path = OUT_DIR / f"{base}.json"

    if path.suffix.lower() in PDF_EXT:
        images = pdf_to_images(path, dpi=DPI)
    else:
        images = image_to_images(path)

    ocr_text = ocr_images_to_text(images)
    txt_path.write_text(ocr_text, encoding="utf-8")

    # extrair por regras
    fornecedor_nome = extract_fornecedor_nome(ocr_text)
    fornecedor_nif = extract_nif(ocr_text)
    numero_documento = extract_num_documento(ocr_text)
    numero_pedido = extract_pedido(ocr_text)
    data_documento = extract_date(ocr_text)

    # se fornecedor_nome ficou fraco, usar Gemma só para isso
    if (not fornecedor_nome or len(fornecedor_nome) < 4) and lmstudio_healthcheck():
        try:
            llm_out = call_lmstudio(build_prompt_fornecedor(ocr_text))
            j = safe_json(llm_out)
            if j and isinstance(j.get("fornecedor_nome"), str) and j["fornecedor_nome"].strip():
                fornecedor_nome = j["fornecedor_nome"].strip()
        except:
            pass

    data = {
        "fornecedor_nome": fornecedor_nome,
        "fornecedor_nif": fornecedor_nif,
        "numero_documento": numero_documento,
        "numero_pedido": numero_pedido,
        "data_documento": data_documento,
        "data_digitalizacao": datetime.now().strftime("%d/%m/%Y"),
    }

    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    estado = "OK" if (numero_pedido or numero_documento or fornecedor_nif) else "REVER"
    print(f"[{estado}] {path.name} -> {txt_path.name} + {json_path.name}")
    return data, estado


def main():
    files = [p for p in IN_DIR.iterdir() if p.is_file() and p.suffix.lower() in (PDF_EXT | IMG_EXT)]
    if not files:
        print(f"[INFO] Mete PDFs/imagens em {IN_DIR.resolve()}")
        return

    rows = []
    for f in files:
        print(f"\n[PROCESSAR] {f.name}")
        t0 = time.time()
        try:
            data, estado = process_file(f)
            rows.append({"ficheiro": f.name, **{k: data.get(k) or "" for k in [
                "fornecedor_nome","fornecedor_nif","numero_documento","numero_pedido","data_documento","data_digitalizacao"
            ]}, "estado": estado})
            print(f"[TEMPO] {time.time()-t0:.1f}s")
        except Exception as e:
            rows.append({"ficheiro": f.name, "fornecedor_nome":"", "fornecedor_nif":"", "numero_documento":"",
                         "numero_pedido":"", "data_documento":"", "data_digitalizacao":datetime.now().strftime("%d/%m/%Y"),
                         "estado": f"ERRO: {type(e).__name__}"})
            print(f"[ERRO] {f.name}: {e}")

    # resultados.csv
    with open(OUT_DIR / "resultados.csv", "w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=[
            "ficheiro","fornecedor_nome","fornecedor_nif","numero_documento","numero_pedido","data_documento","data_digitalizacao","estado"
        ], delimiter=";")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (str(r.get(k,"")).replace("\n"," ").replace("\r"," ").strip()) for k in writer.fieldnames})

    print(f"\nOK — CSV em: {(OUT_DIR / 'resultados.csv').resolve()}")


if __name__ == "__main__":
    main()
