# extrair_lote_easyocr.py
# Lê PDFs + imagens em ./entrada e extrai:
# fornecedor, nif, numero_fatura, numero_pedido_compra (validado por Excel), estado
# Gera resultados.csv (separador ; para Excel PT)

import re
import csv
from pathlib import Path

import pdfplumber
from pdf2image import convert_from_path
from PIL import Image, ImageOps
import openpyxl

import numpy as np
import easyocr


# =========================
# CONFIG
# =========================
POPPLER_PATH = r"C:\poppler\Library\bin"
EXCEL_PEDIDOS = Path("Pedidos de compra FDA.xlsx")

# pedidos variáveis, mas começam por 4 (ajusta se precisares)
PEDIDO_MIN_LEN = 6
PEDIDO_MAX_LEN = 20


# =========================
# REGEX
# =========================
NIF_REGEX = re.compile(r"\b(?:NIF|Contribuinte|VAT)\s*[:\-]?\s*(\d{9})\b", re.IGNORECASE)
FORNECEDOR_REGEX = re.compile(r"^\s*Fornecedor\s*[:\-]?\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)

FATURA_LINE_REGEX = re.compile(
    r"(?ix)\b(?:FATURA|FACTURA|DOC(?:UMENTO)?|FTFA|FT\s*FA|FT|INVOICE|VC|NC|ND)\b\s*[:\-]?\s*([A-Z0-9\/\-\.\s]{3,140})"
)
FATURA_CANDIDATE_REGEX = re.compile(r"\b([A-Z]{1,12}\s*\d{2,4}[\/\-\.]\d{2,12}|\d{6,14})\b")

CUTOFF_MARKERS_REGEX = re.compile(
    r"\b(Pedido\s*de\s*Compra|Pedido|Compra|Encomenda|PO|P\.O\.|NIF|Contribuinte|VAT|Data|Morada|Tel|Telefone)\b",
    re.IGNORECASE
)

PEDIDO_LABEL_REGEX = re.compile(
    r"""(?ix)
    (?:
        V\s*/\s*(?:ENCOMENDA|REF(?:ER[ÊE]NCIA)?|REFERENCIA) |
        ORDEM\s+DE\s+COMPRA |
        PEDIDO(?:\s+DE\s*COMPRA)? |
        ENCOMENDA |
        REQUISI(?:Ç|C)[AÃ]O |
        N[.ºo]\s*(?:ENCOMENDA|PEDIDO)
    )
    \s*[:\-]?\s*
    ([4]\d[\d\s]{4,40})
    """
)


# =========================
# HELPERS
# =========================
def safe_cell(value: str) -> str:
    value = (value or "").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    value = re.sub(r"\s+", " ", value).strip()
    return value

def clean_code(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" ;,.)(")

def normalize_digits(s: str) -> str:
    return re.sub(r"\D+", "", s or "")


# =========================
# EXCEL: carregar pedidos válidos
# =========================
def load_valid_pedidos(excel_path: Path) -> set[str]:
    if not excel_path.exists():
        return set()

    wb = openpyxl.load_workbook(excel_path, data_only=True)
    ws = wb.active

    valid = set()
    for row in ws.iter_rows(values_only=True):
        for v in row:
            if v is None:
                continue
            d = normalize_digits(str(v))
            if d.startswith("4") and PEDIDO_MIN_LEN <= len(d) <= PEDIDO_MAX_LEN:
                valid.add(d)
    return valid


# =========================
# OCR (EasyOCR)
# =========================
def easyocr_read(reader: easyocr.Reader, img: Image.Image) -> str:
    """
    OCR com EasyOCR:
    - tenta rotações 0/90/180/270
    - junta texto normal + pass "só dígitos" (melhora pedidos)
    """
    img = ImageOps.exif_transpose(img).convert("RGB")
    arr = np.array(img)

    # Pass 1: texto geral
    res1 = reader.readtext(arr, detail=0, paragraph=False, rotation_info=[0, 90, 180, 270])
    text1 = "\n".join(res1)

    # Pass 2: focado em dígitos (para apanhar pedidos quebrados)
    res2 = reader.readtext(
        arr,
        detail=0,
        paragraph=False,
        rotation_info=[0, 90, 180, 270],
        allowlist="0123456789"
    )
    text2 = "\n".join(res2)

    return (text1 + "\n" + text2).strip()


def extract_text_from_pdf(pdf_path: Path, reader: easyocr.Reader) -> tuple[str, str]:
    # 1) tenta texto nativo
    parts = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            t = page.extract_text() or ""
            if t.strip():
                parts.append(t)

    native_text = "\n".join(parts).strip()
    if native_text:
        return native_text, "TEXTO"

    # 2) OCR via imagens
    images = convert_from_path(str(pdf_path), dpi=300, poppler_path=POPPLER_PATH)
    ocr_parts = [easyocr_read(reader, img) for img in images]
    return "\n".join(ocr_parts), "EASYOCR"


def extract_text_from_image(img_path: Path, reader: easyocr.Reader) -> tuple[str, str]:
    img = Image.open(str(img_path))
    return easyocr_read(reader, img), "EASYOCR"


# =========================
# FIELD EXTRACTORS
# =========================
def find_nif(text: str) -> str:
    m = NIF_REGEX.search(text)
    if m:
        return m.group(1)
    m2 = re.search(r"\b(\d{9})\b", text)
    return m2.group(1) if m2 else ""

def find_fornecedor(text: str) -> str:
    m = FORNECEDOR_REGEX.search(text)
    return clean_code(m.group(1)) if m else ""

def guess_fornecedor(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines[:40]:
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

def find_num_fatura(text: str) -> str:
    for m in FATURA_LINE_REGEX.finditer(text):
        tail = clean_code(m.group(1))
        cut = CUTOFF_MARKERS_REGEX.search(tail)
        if cut:
            tail = tail[:cut.start()].strip()

        mm = FATURA_CANDIDATE_REGEX.search(tail)
        if mm:
            return clean_code(mm.group(1))
        if len(tail) >= 3 and not re.fullmatch(r"\d{9}", tail):
            return tail

    for ln in text.splitlines():
        if re.search(r"\b(FATURA|FACTURA|FTFA|FT\s*FA|FT|INVOICE|VC|NC|ND)\b", ln, re.IGNORECASE):
            ln_clean = clean_code(ln)
            cut = CUTOFF_MARKERS_REGEX.search(ln_clean)
            if cut:
                ln_clean = ln_clean[:cut.start()].strip()
            m2 = FATURA_CANDIDATE_REGEX.search(ln_clean)
            if m2:
                return clean_code(m2.group(1))

    return ""


def find_pedido_compra(text: str, valid_pedidos: set[str]) -> str:
    # 1) por label (V/Encomenda, Ordem de Compra, etc.)
    m = PEDIDO_LABEL_REGEX.search(text)
    if m:
        d = normalize_digits(m.group(1))
        if d in valid_pedidos:
            return d

    # 2) fallback: procurar “candidatos” começados por 4 e validar pelo Excel
    raw = re.findall(r"\b4(?:[\d\s]{5,50})\b", text)
    for r in raw:
        d = normalize_digits(r)
        if d in valid_pedidos:
            return d

    return ""


# =========================
# PROCESS FILES
# =========================
PDF_EXT = {".pdf"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

def process_file(path: Path, reader: easyocr.Reader, valid_pedidos: set[str]) -> dict:
    ext = path.suffix.lower()

    if ext in PDF_EXT:
        text, metodo = extract_text_from_pdf(path, reader)
    elif ext in IMG_EXT:
        text, metodo = extract_text_from_image(path, reader)
    else:
        return {
            "ficheiro": path.name,
            "tipo": ext,
            "metodo": "",
            "fornecedor": "",
            "nif": "",
            "numero_fatura": "",
            "numero_pedido_compra": "",
            "estado": "IGNORADO"
        }

    fornecedor = find_fornecedor(text) or guess_fornecedor(text)
    nif = find_nif(text)
    num_fatura = find_num_fatura(text)
    pedido_compra = find_pedido_compra(text, valid_pedidos)

    # pedido é o principal
    estado = "OK" if pedido_compra else "REVER"

    return {
        "ficheiro": path.name,
        "tipo": ext,
        "metodo": metodo,
        "fornecedor": fornecedor,
        "nif": nif,
        "numero_fatura": num_fatura,
        "numero_pedido_compra": pedido_compra,
        "estado": estado
    }


def main():
    input_dir = Path("entrada")
    out_csv = Path("resultados.csv")

    valid_pedidos = load_valid_pedidos(EXCEL_PEDIDOS)
    if not valid_pedidos:
        print("AVISO: não foi possível carregar pedidos válidos do Excel (ou ficheiro não encontrado).")
        print(f"Esperado: {EXCEL_PEDIDOS.resolve()}")
    else:
        print(f"Pedidos válidos carregados do Excel: {len(valid_pedidos)}")

    # EasyOCR Reader (PT + EN). GPU=False para ser simples/estável
    reader = easyocr.Reader(["pt", "en"], gpu=False)

    if not input_dir.exists():
        input_dir.mkdir(parents=True, exist_ok=True)
        print("Criei a pasta ./entrada — mete lá PDFs e imagens e volta a correr.")
        return

    files = [p for p in input_dir.iterdir() if p.is_file()]
    if not files:
        print("A pasta ./entrada está vazia — mete lá PDFs/imagens.")
        return

    rows = []
    for f in sorted(files):
        try:
            row = process_file(f, reader, valid_pedidos)
            rows.append(row)
            print(f"[{row['estado']}] {f.name}")
        except Exception as e:
            rows.append({
                "ficheiro": f.name,
                "tipo": f.suffix.lower(),
                "metodo": "",
                "fornecedor": "",
                "nif": "",
                "numero_fatura": "",
                "numero_pedido_compra": "",
                "estado": f"ERRO: {type(e).__name__}"
            })
            print(f"[ERRO] {f.name} -> {e}")

    with out_csv.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "ficheiro", "tipo", "metodo",
                "fornecedor", "nif",
                "numero_fatura", "numero_pedido_compra",
                "estado"
            ],
            delimiter=";"
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({k: safe_cell(r.get(k, "")) for k in writer.fieldnames})

    print(f"\nOK — gerado: {out_csv} ({len(rows)} ficheiros)")


if __name__ == "__main__":
    main()
