# ocr_e_extrair_auto_easyocr.py
# 1) OCR (EasyOCR) -> cria .txt por ficheiro
# 2) Extrai campos (Fornecedor, NIF, Nº Fatura/Doc, Nº Pedido)
# 3) Gera resultados.csv
#
# Pasta:
#   ./entrada  (PDFs + imagens)
#
# Saídas:
#   ./saida_txt/<nome>.txt
#   ./resultados.csv

import re
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from pdf2image import convert_from_path
import easyocr


# =========================
# CONFIG
# =========================
POPPLER_PATH = r"C:\poppler\Library\bin"
DPI = 300

GPU = False  # mete True se o EasyOCR estiver estável na 3060
LANGS = ["pt", "en"]

INPUT_DIR = Path("entrada")
TXT_DIR = Path("saida_txt")
OUT_CSV = Path("resultados.csv")

PDF_EXT = {".pdf"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


# =========================
# REGEX (simples mas eficaz)
# =========================
NIF_REGEX = re.compile(r"\b(?:NIF|Contribuinte|VAT)\s*[:\-]?\s*(\d{9})\b", re.IGNORECASE)

# Nº documento/fatura comuns (podes acrescentar mais)
DOC_LINE_REGEX = re.compile(
    r"(?ix)\b(?:FATURA|FACTURA|FTFA|FT\s*FA|FT|INVOICE|DOC(?:UMENTO)?|VC|NC|ND)\b\s*[:\-]?\s*([A-Z0-9\/\-\.\s]{3,160})"
)
DOC_CANDIDATE_REGEX = re.compile(r"\b([A-Z]{1,12}\s*\d{2,4}[\/\-\.]\d{2,16}|\d{6,16})\b")

# Pedido por labels típicos (inclui V/Referência, V/Encomenda)
PEDIDO_LABEL_REGEX = re.compile(
    r"""(?ix)
    (?:
        V\s*/\s*(?:ENCOMENDA|ENC\.?|REF(?:ER[ÊE]NCIA)?|REFERENCIA|REF\.) |
        ORDEM\s+DE\s+COMPRA |
        PEDIDO(?:\s+DE\s*COMPRA)? |
        ENCOMENDA
    )
    \s*[:\-]?\s*
    ([4]\d[\d\s]{4,60})
    """
)


# =========================
# HELPERS
# =========================
def safe_cell(v: str) -> str:
    v = (v or "").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    return re.sub(r"\s+", " ", v).strip()

def normalize_digits(s: str) -> str:
    return re.sub(r"\D+", "", s or "")

def guess_fornecedor(text: str) -> str:
    # tenta apanhar "nome do fornecedor" pela primeira linha "limpa"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines[:35]:
        low = ln.lower()
        if any(k in low for k in ["nif", "contribuinte", "vat", "fatura", "factura", "invoice", "data", "pedido", "encomenda", "ordem"]):
            continue
        if len(ln) < 3 or len(ln) > 90:
            continue
        digits = sum(ch.isdigit() for ch in ln)
        if digits / max(len(ln), 1) > 0.35:
            continue
        return ln
    return ""

def find_nif(text: str) -> str:
    m = NIF_REGEX.search(text)
    if m:
        return m.group(1)
    # fallback: 9 dígitos
    m2 = re.search(r"\b(\d{9})\b", text)
    return m2.group(1) if m2 else ""

def find_documento(text: str) -> str:
    # tenta por linhas tipo "FT ...", "VC ...", "FATURA ..."
    for m in DOC_LINE_REGEX.finditer(text):
        tail = safe_cell(m.group(1))
        mm = DOC_CANDIDATE_REGEX.search(tail)
        if mm:
            return safe_cell(mm.group(1))
        if len(tail) >= 3:
            return tail

    # fallback geral
    for ln in text.splitlines():
        if re.search(r"\b(FATURA|FACTURA|FTFA|FT\s*FA|FT|INVOICE|VC|NC|ND)\b", ln, re.IGNORECASE):
            mm = DOC_CANDIDATE_REGEX.search(ln)
            if mm:
                return safe_cell(mm.group(1))
    return ""

def find_pedido(text: str) -> str:
    m = PEDIDO_LABEL_REGEX.search(text)
    if m:
        return normalize_digits(m.group(1))

    # fallback simples: qualquer sequência que comece por 4 e tenha 8-12 dígitos
    m2 = re.search(r"\b(4\d{7,11})\b", normalize_digits(text))
    return m2.group(1) if m2 else ""


# =========================
# OCR
# =========================
def load_images(file_path: Path):
    if file_path.suffix.lower() == ".pdf":
        return convert_from_path(str(file_path), dpi=DPI, poppler_path=POPPLER_PATH)
    return [Image.open(str(file_path))]

def easyocr_full_text(reader: easyocr.Reader, img: Image.Image) -> str:
    img = ImageOps.exif_transpose(img).convert("RGB")
    arr = np.array(img)

    # rotation_info ajuda se vier rodado
    lines = reader.readtext(arr, detail=0, paragraph=False, rotation_info=[0, 90, 180, 270])
    return "\n".join([l.strip() for l in lines if l and l.strip()])


# =========================
# MAIN
# =========================
def main():
    if not INPUT_DIR.exists():
        INPUT_DIR.mkdir(parents=True, exist_ok=True)
        print("Criei ./entrada — mete lá PDFs/imagens e volta a correr.")
        return

    TXT_DIR.mkdir(parents=True, exist_ok=True)

    files = [p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in (PDF_EXT | IMG_EXT)]
    if not files:
        print("A pasta ./entrada está vazia.")
        return

    reader = easyocr.Reader(LANGS, gpu=GPU)

    rows = []
    for f in sorted(files):
        try:
            images = load_images(f)

            # OCR todas as páginas/frames
            full_text_parts = []
            for i, img in enumerate(images, 1):
                t = easyocr_full_text(reader, img)
                full_text_parts.append(t)
                full_text_parts.append(f"\n--- PAGINA {i} ---\n")

            full_text = "\n".join(full_text_parts).strip()

            # guardar TXT
            txt_path = TXT_DIR / (f.stem + ".txt")
            txt_path.write_text(full_text, encoding="utf-8")

            # extrair campos
            fornecedor = guess_fornecedor(full_text)
            nif = find_nif(full_text)
            documento = find_documento(full_text)
            pedido = find_pedido(full_text)

            estado = "OK" if pedido else "REVER"

            rows.append({
                "ficheiro": f.name,
                "tipo": f.suffix.lower(),
                "txt_guardado": txt_path.name,
                "fornecedor": fornecedor,
                "nif": nif,
                "numero_documento": documento,
                "numero_pedido_compra": pedido,
                "estado": estado
            })

            print(f"[{estado}] {f.name} -> TXT: {txt_path.name}")

        except Exception as e:
            rows.append({
                "ficheiro": f.name,
                "tipo": f.suffix.lower(),
                "txt_guardado": "",
                "fornecedor": "",
                "nif": "",
                "numero_documento": "",
                "numero_pedido_compra": "",
                "estado": f"ERRO: {type(e).__name__}"
            })
            print(f"[ERRO] {f.name} -> {e}")

    # CSV
    with OUT_CSV.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "ficheiro", "tipo", "txt_guardado",
                "fornecedor", "nif",
                "numero_documento", "numero_pedido_compra",
                "estado"
            ],
            delimiter=";"
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({k: safe_cell(r.get(k, "")) for k in writer.fieldnames})

    print(f"\nOK — gerado: {OUT_CSV} ({len(rows)} ficheiros)")
    print("TXT por ficheiro em: ./saida_txt")


if __name__ == "__main__":
    main()
