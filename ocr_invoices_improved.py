import os
import json
import re
import time
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Tuple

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
TIMEOUT_S = 300  # 5 minutos para modelos maiores/CPU
MAX_RETRIES = 2  # Retry se LLM falhar

PDF_EXT = {".pdf"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

# Cache do reader para não recarregar
reader = easyocr.Reader(LANGS, gpu=GPU)

# Flag global: LLM disponível?
LLM_AVAILABLE = False


# =========================
# REGEX (REGRAS DURAS)
# =========================
# NIF: 9 dígitos
NIF_LABEL_REGEX = re.compile(r"(?i)\b(?:NIF|Contribuinte|VAT|N\.?\s*I\.?\s*F\.?)\s*[:\-]?\s*([0-9\s]{9,20})\b")
NIF_9DIG_REGEX = re.compile(r"\b(\d{9})\b")

# Data (pt e iso)
DATE_PT = re.compile(r"\b([0-3]?\d)[/.-]([01]?\d)[/.-]((?:19|20)\d{2})\b")
DATE_ISO = re.compile(r"\b((?:19|20)\d{2})[-/.]([01]?\d)[-/.]([0-3]?\d)\b")

# Nº documento: mais flexível
DOC_REGEX = re.compile(
    r"(?ix)\b(VC|NC|ND|FTFA|FT|FR|RC|VD|GT|GR|FAC|FACT)\s*[:\-/]?\s*([A-Z0-9\/\-\.\s]{3,40})\b"
)

# Pedido: labels comuns
PEDIDO_LABEL_CAPTURE = re.compile(
    r"""(?ix)
    (?:V\s*/\s*(?:ENCOMENDA|ENC\.?|REF(?:ER[ÊE]NCIA)?|REFERENCIA|REF\.)|
     ORDEM\s+(?:DE\s+)?COMPRA|
     N[úu]mero\s+(?:de\s+)?Pedido|
     PEDIDO(?:\s+DE\s*COMPRA)?|
     ENCOMENDA|
     PO\s+(?:Number|N[úu]mero))
    \s*[:\-]?\s*
    ([0-9][0-9\s/\-]{4,30})
    """
)

# Fallback: números longos (6-20 dígitos)
PEDIDO_FALLBACK = re.compile(r"\b([0-9]{6,20})\b")


# =========================
# VALIDAÇÃO
# =========================
def validate_nif(nif: str) -> bool:
    """Valida NIF português (algoritmo módulo 11)"""
    if not nif or len(nif) != 9 or not nif.isdigit():
        return False
    
    # Primeiro dígito deve ser válido (1,2,3,5,6,8,9)
    if nif[0] not in "123456789":
        return False
    
    # Cálculo do dígito de controlo
    check_sum = sum(int(nif[i]) * (9 - i) for i in range(8))
    check_digit = (11 - (check_sum % 11)) % 10
    
    return check_digit == int(nif[8])


def validate_date(date_str: str) -> bool:
    """Valida se a data é plausível (entre 1990 e hoje+1 ano)"""
    if not date_str:
        return False
    
    try:
        parts = date_str.replace("-", "/").split("/")
        if len(parts) != 3:
            return False
        
        # Assume dd/mm/yyyy ou yyyy/mm/dd
        if len(parts[0]) == 4:  # yyyy/mm/dd
            year = int(parts[0])
        else:  # dd/mm/yyyy
            year = int(parts[2])
        
        return 1990 <= year <= datetime.now().year + 1
    except:
        return False


# =========================
# LLM HELPERS
# =========================
def lmstudio_healthcheck() -> bool:
    """Verifica se LM Studio está acessível"""
    try:
        r = requests.get(f"{LMSTUDIO_BASE}/models", timeout=5)
        return r.status_code == 200
    except:
        return False


def call_lmstudio(prompt: str, retry: int = 0) -> Optional[str]:
    """Chama LM Studio com retry automático"""
    if retry >= MAX_RETRIES:
        return None
    
    try:
        url = f"{LMSTUDIO_BASE}/chat/completions"
        payload = {
            "model": LM_MODEL,
            "temperature": 0.0,
            "max_tokens": 500,
            "messages": [
                {
                    "role": "system",
                    "content": "És um assistente de extração de dados. Responde APENAS com JSON válido, sem texto extra."
                },
                {"role": "user", "content": prompt},
            ],
        }
        
        r = requests.post(url, json=payload, timeout=TIMEOUT_S)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    
    except requests.exceptions.Timeout:
        print(f"  [LLM] Timeout, retry {retry+1}/{MAX_RETRIES}...")
        time.sleep(2)
        return call_lmstudio(prompt, retry + 1)
    
    except Exception as e:
        print(f"  [LLM] Erro: {e}")
        return None


def safe_json(text: str) -> Optional[dict]:
    """Extrai JSON da resposta da LLM"""
    if not text:
        return None
    
    # Remove markdown
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    
    # Procura objeto JSON
    m = re.search(r"\{[^}]*\}", text, re.S)
    if not m:
        return None
    
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# =========================
# OCR
# =========================
def pdf_to_images(pdf_path: Path, dpi: int) -> List[Image.Image]:
    """Converte PDF em lista de imagens"""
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


def image_to_images(img_path: Path) -> List[Image.Image]:
    """Carrega imagem com rotação EXIF corrigida"""
    img = Image.open(str(img_path))
    img = ImageOps.exif_transpose(img).convert("RGB")
    return [img]


def ocr_images_to_text(images: List[Image.Image]) -> str:
    """Faz OCR em lista de imagens"""
    pages = []
    
    for i, img in enumerate(tqdm(images, desc="OCR", leave=False)):
        arr = np.array(img)
        
        # EasyOCR com rotação automática
        lines = reader.readtext(
            arr,
            detail=0,
            paragraph=True,
            rotation_info=[0, 90, 180, 270]
        )
        
        page_text = "\n".join([ln.strip() for ln in lines if ln and ln.strip()])
        pages.append(f"--- PÁGINA {i+1} ---\n{page_text}")
    
    return "\n\n".join(pages)


# =========================
# EXTRAÇÃO REGEX (1ª FASE)
# =========================
def extract_nif_regex(text: str) -> Tuple[Optional[str], float]:
    """
    Extrai NIF por regex.
    Retorna (nif, confiança) onde confiança = 0.0-1.0
    """
    # 1) Via label
    m = NIF_LABEL_REGEX.search(text)
    if m:
        digits = re.sub(r"\D+", "", m.group(1))
        if len(digits) == 9:
            if validate_nif(digits):
                return digits, 0.95  # Alta confiança: label + validação OK
            return digits, 0.6  # Média: label mas validação falhou
    
    # 2) Fallback: qualquer sequência de 9 dígitos
    candidates = NIF_9DIG_REGEX.findall(text)
    for cand in candidates:
        if validate_nif(cand):
            return cand, 0.5  # Baixa confiança: sem label
    
    return None, 0.0


def extract_date_regex(text: str) -> Tuple[Optional[str], float]:
    """Extrai data por regex"""
    # Preferir formato PT
    m = DATE_PT.search(text)
    if m:
        dd = m.group(1).zfill(2)
        mm = m.group(2).zfill(2)
        yyyy = m.group(3)
        date_str = f"{dd}/{mm}/{yyyy}"
        
        conf = 0.8 if validate_date(date_str) else 0.4
        return date_str, conf
    
    # ISO
    m2 = DATE_ISO.search(text)
    if m2:
        yyyy = m2.group(1)
        mm = m2.group(2).zfill(2)
        dd = m2.group(3).zfill(2)
        date_str = f"{dd}/{mm}/{yyyy}"
        
        conf = 0.7 if validate_date(date_str) else 0.3
        return date_str, conf
    
    return None, 0.0


def extract_num_documento_regex(text: str) -> Tuple[Optional[str], float]:
    """Extrai número de documento"""
    for m in DOC_REGEX.finditer(text):
        prefix = m.group(1).upper()
        rest = re.sub(r"\s+", "", m.group(2))
        candidate = f"{prefix}{rest}"
        
        if len(candidate) >= 8:
            # Confiança baseada no tamanho e se tem dígitos
            digits = sum(c.isdigit() for c in candidate)
            conf = 0.9 if digits >= 4 else 0.6
            return candidate, conf
    
    return None, 0.0


def extract_pedido_regex(text: str) -> Tuple[Optional[str], float]:
    """Extrai número de pedido"""
    # 1) Com label
    m = PEDIDO_LABEL_CAPTURE.search(text)
    if m:
        digits = re.sub(r"\D+", "", m.group(2))
        if len(digits) >= 6:
            return digits, 0.85
    
    # 2) Fallback: números longos (menos confiável)
    candidates = PEDIDO_FALLBACK.findall(text)
    for cand in candidates:
        # Evitar datas, NIFs, etc
        if len(cand) in [8, 9] or int(cand[:2]) <= 31:
            continue
        return cand, 0.4
    
    return None, 0.0


def extract_fornecedor_nome_heuristic(text: str) -> Tuple[Optional[str], float]:
    """Extrai nome do fornecedor por heurística"""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    
    # Procura nas primeiras 40 linhas
    for ln in lines[:40]:
        low = ln.lower()
        
        # Skip linhas com keywords de metadados
        if any(k in low for k in [
            "nif", "contribuinte", "vat", "fatura", "factura", "invoice",
            "data", "pedido", "encomenda", "ordem", "total", "página",
            "telefone", "telef", "email", "@", "www", "http"
        ]):
            continue
        
        # Skip datas
        if DATE_PT.search(ln) or DATE_ISO.search(ln):
            continue
        
        # Skip se for muito curta ou muito longa
        if len(ln) < 3 or len(ln) > 100:
            continue
        
        # Skip se tiver muitos dígitos (provavelmente código)
        digits = sum(ch.isdigit() for ch in ln)
        if digits / max(len(ln), 1) > 0.3:
            continue
        
        # Skip se for só maiúsculas (geralmente labels)
        if ln.isupper() and len(ln) < 10:
            continue
        
        # Pontos extra se tiver palavras empresariais
        conf = 0.5
        if any(w in low for w in ["lda", "sa", "ltd", "unipessoal", "limitada", "&"]):
            conf = 0.7
        
        return ln, conf
    
    return None, 0.0


# =========================
# EXTRAÇÃO LLM (2ª FASE)
# =========================
def build_extraction_prompt(ocr_text: str, regex_results: dict) -> str:
    """
    Prompt para LLM extrair/corrigir TODOS os campos.
    Inclui resultados do regex como sugestões.
    """
    # Limitar texto OCR para não explodir o contexto
    ocr_sample = ocr_text[:3000]
    
    suggestions = []
    if regex_results.get("fornecedor_nome"):
        suggestions.append(f"- Fornecedor (sugestão): {regex_results['fornecedor_nome']}")
    if regex_results.get("fornecedor_nif"):
        suggestions.append(f"- NIF (sugestão): {regex_results['fornecedor_nif']}")
    if regex_results.get("numero_documento"):
        suggestions.append(f"- Nº Documento (sugestão): {regex_results['numero_documento']}")
    if regex_results.get("numero_pedido"):
        suggestions.append(f"- Nº Pedido (sugestão): {regex_results['numero_pedido']}")
    if regex_results.get("data_documento"):
        suggestions.append(f"- Data (sugestão): {regex_results['data_documento']}")
    
    sugg_text = "\n".join(suggestions) if suggestions else "Nenhuma sugestão disponível."
    
    return f"""
Extrai os seguintes campos de uma fatura/documento comercial.

SUGESTÕES AUTOMÁTICAS (pode estar errado, valida):
{sugg_text}

REGRAS:
1. fornecedor_nome: Nome da empresa emissora (não morada, não cliente)
2. fornecedor_nif: 9 dígitos (Portugal) ou null
3. numero_documento: Código do documento (ex: FT2024/001, NC123456)
4. numero_pedido: Número da encomenda/ordem de compra (geralmente 6+ dígitos)
5. data_documento: Data de emissão no formato dd/mm/yyyy

Responde APENAS com JSON válido (sem markdown):

{{
  "fornecedor_nome": null,
  "fornecedor_nif": null,
  "numero_documento": null,
  "numero_pedido": null,
  "data_documento": null
}}

TEXTO OCR:
\"\"\"
{ocr_sample}
\"\"\"
""".strip()


def extract_with_llm(ocr_text: str, regex_results: dict) -> Optional[dict]:
    """
    Usa LLM para extrair/validar campos.
    Retorna dict com campos extraídos ou None se falhar.
    """
    if not LLM_AVAILABLE:
        return None
    
    prompt = build_extraction_prompt(ocr_text, regex_results)
    response = call_lmstudio(prompt)
    
    if not response:
        return None
    
    data = safe_json(response)
    if not data:
        print("  [LLM] Resposta inválida (não é JSON)")
        return None
    
    return data


# =========================
# MERGE INTELIGENTE
# =========================
def merge_results(regex_results: dict, llm_results: Optional[dict], confidences: dict) -> dict:
    """
    Combina resultados do regex e LLM.
    Prioriza LLM se confiança do regex for baixa.
    """
    final = {}
    
    for field in ["fornecedor_nome", "fornecedor_nif", "numero_documento", "numero_pedido", "data_documento"]:
        regex_val = regex_results.get(field)
        regex_conf = confidences.get(field, 0.0)
        
        llm_val = llm_results.get(field) if llm_results else None
        
        # Normalizar valores da LLM
        if isinstance(llm_val, str):
            llm_val = llm_val.strip()
            if llm_val.lower() in ["null", "none", "n/a", ""]:
                llm_val = None
        
        # Lógica de merge
        if regex_conf >= 0.8:
            # Alta confiança no regex: manter
            final[field] = regex_val
        elif llm_val and not regex_val:
            # LLM encontrou algo que regex não encontrou
            final[field] = llm_val
        elif llm_val and regex_val and regex_conf < 0.6:
            # Baixa confiança no regex: preferir LLM
            final[field] = llm_val
        else:
            # Manter regex por defeito
            final[field] = regex_val
    
    return final


# =========================
# PROCESSAMENTO PRINCIPAL
# =========================
def process_file(path: Path) -> Tuple[dict, str]:
    """
    Processa um ficheiro (PDF ou imagem).
    Retorna (dados_extraídos, estado)
    """
    base = path.stem
    txt_path = OUT_DIR / f"{base}.txt"
    json_path = OUT_DIR / f"{base}.json"
    
    # OCR
    print(f"  [1/4] OCR...")
    if path.suffix.lower() in PDF_EXT:
        images = pdf_to_images(path, dpi=DPI)
    else:
        images = image_to_images(path)
    
    ocr_text = ocr_images_to_text(images)
    txt_path.write_text(ocr_text, encoding="utf-8")
    
    # Fase 1: Regex
    print(f"  [2/4] Extração por regex...")
    nif_val, nif_conf = extract_nif_regex(ocr_text)
    date_val, date_conf = extract_date_regex(ocr_text)
    doc_val, doc_conf = extract_num_documento_regex(ocr_text)
    ped_val, ped_conf = extract_pedido_regex(ocr_text)
    forn_val, forn_conf = extract_fornecedor_nome_heuristic(ocr_text)
    
    regex_results = {
        "fornecedor_nome": forn_val,
        "fornecedor_nif": nif_val,
        "numero_documento": doc_val,
        "numero_pedido": ped_val,
        "data_documento": date_val,
    }
    
    confidences = {
        "fornecedor_nome": forn_conf,
        "fornecedor_nif": nif_conf,
        "numero_documento": doc_conf,
        "numero_pedido": ped_conf,
        "data_documento": date_conf,
    }
    
    # Fase 2: LLM (se disponível e se confiança média for baixa)
    llm_results = None
    avg_conf = sum(confidences.values()) / len(confidences)
    
    if LLM_AVAILABLE and avg_conf < 0.7:
        print(f"  [3/4] Validação com LLM (confiança regex: {avg_conf:.0%})...")
        llm_results = extract_with_llm(ocr_text, regex_results)
    else:
        print(f"  [3/4] Skip LLM (confiança regex: {avg_conf:.0%})")
    
    # Fase 3: Merge
    print(f"  [4/4] Consolidação...")
    final_data = merge_results(regex_results, llm_results, confidences)
    
    # Metadata
    final_data["data_digitalizacao"] = datetime.now().strftime("%d/%m/%Y")
    final_data["_confianca_media"] = f"{avg_conf:.0%}"
    final_data["_llm_usado"] = "sim" if llm_results else "não"
    
    # Guardar JSON
    json_path.write_text(
        json.dumps(final_data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    
    # Determinar estado
    campos_criticos = sum([
        bool(final_data.get("numero_documento")),
        bool(final_data.get("numero_pedido")),
        bool(final_data.get("fornecedor_nif")),
    ])
    
    if campos_criticos >= 2:
        estado = "OK"
    elif campos_criticos == 1:
        estado = "REVER"
    else:
        estado = "FALHA"
    
    return final_data, estado


# =========================
# MAIN
# =========================
def main():
    global LLM_AVAILABLE
    
    print("="*60)
    print("OCR + EXTRAÇÃO INTELIGENTE DE FATURAS")
    print("="*60)
    
    # Health check LLM
    print("\n[INIT] A verificar LM Studio...")
    LLM_AVAILABLE = lmstudio_healthcheck()
    
    if LLM_AVAILABLE:
        print(f"✓ LM Studio disponível ({LM_MODEL})")
    else:
        print("✗ LM Studio offline - apenas regex será usado")
    
    # Listar ficheiros
    files = [
        p for p in IN_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in (PDF_EXT | IMG_EXT)
    ]
    
    if not files:
        print(f"\n[INFO] Nenhum ficheiro encontrado em: {IN_DIR.resolve()}")
        print(f"[INFO] Formatos aceites: {', '.join(PDF_EXT | IMG_EXT)}")
        return
    
    print(f"\n[INFO] {len(files)} ficheiro(s) para processar\n")
    
    # Processar
    rows = []
    for f in files:
        print(f"\n{'─'*60}")
        print(f"[FICHEIRO] {f.name}")
        print(f"{'─'*60}")
        
        t0 = time.time()
        
        try:
            data, estado = process_file(f)
            
            rows.append({
                "ficheiro": f.name,
                "fornecedor_nome": data.get("fornecedor_nome") or "",
                "fornecedor_nif": data.get("fornecedor_nif") or "",
                "numero_documento": data.get("numero_documento") or "",
                "numero_pedido": data.get("numero_pedido") or "",
                "data_documento": data.get("data_documento") or "",
                "data_digitalizacao": data.get("data_digitalizacao") or "",
                "confianca": data.get("_confianca_media") or "",
                "llm": data.get("_llm_usado") or "",
                "estado": estado,
            })
            
            elapsed = time.time() - t0
            print(f"\n✓ Concluído em {elapsed:.1f}s | Estado: {estado}")
        
        except Exception as e:
            rows.append({
                "ficheiro": f.name,
                "fornecedor_nome": "",
                "fornecedor_nif": "",
                "numero_documento": "",
                "numero_pedido": "",
                "data_documento": "",
                "data_digitalizacao": datetime.now().strftime("%d/%m/%Y"),
                "confianca": "0%",
                "llm": "não",
                "estado": f"ERRO: {type(e).__name__}",
            })
            print(f"\n✗ ERRO: {e}")
    
    # CSV resumo
    print(f"\n{'='*60}")
    print("RESULTADOS")
    print(f"{'='*60}\n")
    
    csv_path = OUT_DIR / "resultados.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:
        fieldnames = [
            "ficheiro", "fornecedor_nome", "fornecedor_nif",
            "numero_documento", "numero_pedido", "data_documento",
            "data_digitalizacao", "confianca", "llm", "estado"
        ]
        
        writer = csv.DictWriter(fp, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        
        for r in rows:
            # Limpar newlines
            clean_row = {
                k: str(r.get(k, "")).replace("\n", " ").replace("\r", " ").strip()
                for k in fieldnames
            }
            writer.writerow(clean_row)
    
    # Estatísticas
    total = len(rows)
    ok = sum(1 for r in rows if r["estado"] == "OK")
    rever = sum(1 for r in rows if r["estado"] == "REVER")
    falha = sum(1 for r in rows if "ERRO" in r["estado"] or r["estado"] == "FALHA")
    
    print(f"Total processado: {total}")
    print(f"  ✓ OK: {ok}")
    print(f"  ⚠ REVER: {rever}")
    print(f"  ✗ FALHA/ERRO: {falha}")
    print(f"\n[CSV] {csv_path.resolve()}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()