# extrair_lote_ocr_melhorado.py
# Versão melhorada com extração mais robusta e inteligente

import re
import csv
import logging
from pathlib import Path
from collections import defaultdict
from typing import Optional, Tuple, Dict, Set, List
from dataclasses import dataclass

import pdfplumber
from pdf2image import convert_from_path
import pytesseract
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import openpyxl
import cv2
import numpy as np


# =========================
# CONFIGURAÇÃO
# =========================
pytesseract.pytesseract.tesseract_cmd = r"C:\Users\joaoterra\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
POPPLER_PATH = r"C:\poppler\Library\bin"

EXCEL_PEDIDOS = Path("Pedidos de compra FDA.xlsx")
PEDIDO_MIN_LEN = 6
PEDIDO_MAX_LEN = 20
PDF_DPI = 400

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('extracao.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# =========================
# CLASSES DE DADOS
# =========================
@dataclass
class DocumentData:
    """Dados extraídos do documento"""
    ficheiro: str
    tipo: str
    metodo: str
    fornecedor: str
    nif: str
    numero_fatura: str
    numero_pedido_compra: str
    estado: str
    confianca: float = 0.0
    notas: str = ""


# =========================
# REGEX PATTERNS (melhorados)
# =========================
class Patterns:
    # NIF com variações
    NIF = re.compile(
        r"""(?ix)
        (?:NIF|N\.?I\.?F\.?|Contribuinte|NIPC|VAT|Tax\s+ID)
        \s*[:\-]?\s*
        ([PT\s]?\d[\d\s]{7}\d)
        """,
        re.IGNORECASE
    )
    
    # Fornecedor em labels comuns
    FORNECEDOR = re.compile(
        r"""(?ix)
        ^[\s]*
        (?:Fornecedor|Supplier|Vendor|Vendedor|Emitente|Emissor)
        \s*[:\-]?\s*
        (.+?)
        \s*$
        """,
        re.MULTILINE
    )
    
    # Número de fatura - patterns múltiplos
    FATURA_LABELS = re.compile(
        r"""(?ix)
        (?:
            FATURA|FACTURA|DOC(?:UMENTO)?|
            FTFA|FT\s*FA|FT|
            INVOICE|
            VC|NC|ND|
            N[.ºo]\s*(?:FATURA|DOC)
        )
        \s*[:\-]?\s*
        ([A-Z0-9\/\-\.\s]{3,60})
        """
    )
    
    FATURA_CANDIDATE = re.compile(
        r"""(?x)
        \b
        (?:
            [A-Z]{1,5}\s*\d{2,4}[\/\-\.]\d{2,16} |  # FT 2024/123
            [A-Z]{2,6}\s*\d{4,16} |                  # FTFA 202400123
            \d{6,16}                                  # 202400123
        )
        \b
        """
    )
    
    # Pedido de compra - labels expandidos
    PEDIDO_LABELS = re.compile(
        r"""(?ix)
        (?:
            V\s*/\s*(?:ENCOMENDA|ENC\.?|REF(?:ER[ÊE]NCIA)?|REFERENCIA|REF\.) |
            (?:N[.ºo]\s*)?ORDEM\s+DE\s+COMPRA |
            (?:N[.ºo]\s*)?PEDIDO(?:\s+DE\s*COMPRA)? |
            (?:N[.ºo]\s*)?ENCOMENDA |
            REQUISI(?:Ç|C)[AÃ]O |
            PO\s*(?:NUMBER|#|N[.ºo])? |
            P\.O\. |
            PURCHASE\s+ORDER
        )
        \s*[:\-]?\s*
        ([4]\d[\d\s\-\.]{4,60})
        """
    )
    
    # Marcadores de corte (melhorados)
    CUTOFF = re.compile(
        r"""(?ix)
        \b(?:
            Pedido|Compra|Encomenda|Ordem|PO|P\.O\. |
            NIF|NIPC|Contribuinte|VAT|Tax |
            Data|Date|Morada|Address|Rua |
            Tel(?:efone)?|Phone|Fax |
            Email|E-mail |
            Total|Subtotal|IVA|VAT
        )\b
        """
    )
    
    # Datas (para filtrar de fornecedor)
    DATE = re.compile(r"\d{1,2}[-/\.]\d{1,2}[-/\.]\d{2,4}")
    
    # Tokens que começam com 4 (potenciais pedidos)
    PEDIDO_TOKEN = re.compile(r"\b4[\d\s\-\.]{5,80}\b")


# =========================
# PRÉ-PROCESSAMENTO DE IMAGENS
# =========================
class ImagePreprocessor:
    """Múltiplas técnicas de pré-processamento"""
    
    @staticmethod
    def basic_enhance(img: Image.Image) -> Image.Image:
        """Pré-processamento básico"""
        img = ImageOps.exif_transpose(img)
        img = img.convert("L")
        img = ImageEnhance.Contrast(img).enhance(1.8)
        img = ImageEnhance.Sharpness(img).enhance(1.5)
        w, h = img.size
        img = img.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        return img
    
    @staticmethod
    def adaptive_threshold(img: Image.Image) -> Image.Image:
        """Thresholding adaptativo com OpenCV"""
        img = ImageOps.exif_transpose(img).convert("L")
        
        # Converter para numpy
        img_np = np.array(img)
        
        # Thresholding adaptativo
        thresh = cv2.adaptiveThreshold(
            img_np, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11, 2
        )
        
        # Denoising
        denoised = cv2.fastNlMeansDenoising(thresh, None, 10, 7, 21)
        
        # Voltar para PIL e upscale
        result = Image.fromarray(denoised)
        w, h = result.size
        result = result.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        
        return result
    
    @staticmethod
    def high_contrast(img: Image.Image) -> Image.Image:
        """Alto contraste para texto fraco"""
        img = ImageOps.exif_transpose(img).convert("L")
        img = ImageOps.autocontrast(img, cutoff=2)
        img = ImageEnhance.Sharpness(img).enhance(2.0)
        w, h = img.size
        img = img.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        return img
    
    @staticmethod
    def denoise(img: Image.Image) -> Image.Image:
        """Remoção de ruído"""
        img = ImageOps.exif_transpose(img).convert("L")
        
        # Filtros PIL
        img = img.filter(ImageFilter.MedianFilter(size=3))
        img = ImageEnhance.Contrast(img).enhance(1.6)
        
        w, h = img.size
        img = img.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        return img


# =========================
# OCR MELHORADO
# =========================
class OCREngine:
    """Engine OCR com múltiplas estratégias"""
    
    @staticmethod
    def ocr_multi_strategy(img: Image.Image, lang: str = "por") -> str:
        """Tenta múltiplas estratégias e combina resultados"""
        strategies = [
            ("basic", ImagePreprocessor.basic_enhance, "--oem 3 --psm 6"),
            ("adaptive", ImagePreprocessor.adaptive_threshold, "--oem 3 --psm 6"),
            ("contrast", ImagePreprocessor.high_contrast, "--oem 3 --psm 6"),
            ("denoise", ImagePreprocessor.denoise, "--oem 3 --psm 6"),
            ("psm3", ImagePreprocessor.basic_enhance, "--oem 3 --psm 3"),  # Automatic
            ("psm4", ImagePreprocessor.basic_enhance, "--oem 3 --psm 4"),  # Single column
        ]
        
        results = []
        for name, preprocess, config in strategies:
            try:
                processed = preprocess(img)
                text = pytesseract.image_to_string(processed, lang=lang, config=config)
                results.append((name, text, len(text.strip())))
                logger.debug(f"Estratégia {name}: {len(text.strip())} chars")
            except Exception as e:
                logger.warning(f"Estratégia {name} falhou: {e}")
        
        # Escolhe o resultado com mais conteúdo
        if results:
            best = max(results, key=lambda x: x[2])
            logger.info(f"Melhor estratégia: {best[0]} ({best[2]} chars)")
            return best[1]
        
        return ""
    
    @staticmethod
    def ocr_digits_only(img: Image.Image) -> str:
        """OCR focado em dígitos"""
        img = ImagePreprocessor.adaptive_threshold(img)
        config = "--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789"
        try:
            return pytesseract.image_to_string(img, config=config)
        except Exception as e:
            logger.warning(f"OCR digits falhou: {e}")
            return ""
    
    @staticmethod
    def ocr_with_rotation(img: Image.Image, valid_pedidos: Set[str]) -> Tuple[str, int]:
        """Testa rotações e escolhe melhor"""
        best_text = ""
        best_score = -1
        best_rotation = 0
        
        for rotation in [0, 90, 180, 270]:
            try:
                test_img = ImageOps.exif_transpose(img)
                if rotation:
                    test_img = test_img.rotate(rotation, expand=True)
                
                text = OCREngine.ocr_multi_strategy(test_img)
                digits = OCREngine.ocr_digits_only(test_img)
                combined = f"{text}\n{digits}"
                
                score = OCREngine.score_extraction(combined, valid_pedidos)
                
                logger.debug(f"Rotação {rotation}°: score={score}")
                
                if score > best_score:
                    best_score = score
                    best_text = combined
                    best_rotation = rotation
            
            except Exception as e:
                logger.warning(f"Rotação {rotation}° falhou: {e}")
        
        logger.info(f"Melhor rotação: {best_rotation}° (score={best_score})")
        return best_text, best_rotation
    
    @staticmethod
    def score_extraction(text: str, valid_pedidos: Set[str]) -> int:
        """Score para avaliar qualidade da extração"""
        score = 0
        
        # Base score: quantidade de texto
        score += min(len(text), 1000) // 10
        
        # Boost se encontrar pedido com label
        if Patterns.PEDIDO_LABELS.search(text):
            m = Patterns.PEDIDO_LABELS.search(text)
            if m and normalize_digits(m.group(1)) in valid_pedidos:
                score += 100
        
        # Boost por cada pedido válido encontrado
        for match in Patterns.PEDIDO_TOKEN.finditer(text):
            if normalize_digits(match.group(0)) in valid_pedidos:
                score += 20
        
        # Boost por campos importantes
        if Patterns.NIF.search(text):
            score += 10
        if Patterns.FATURA_LABELS.search(text):
            score += 10
        if Patterns.FORNECEDOR.search(text):
            score += 10
        
        return score


# =========================
# HELPERS
# =========================
def normalize_digits(s: str) -> str:
    """Remove tudo exceto dígitos"""
    return re.sub(r"\D+", "", s or "")

def clean_text(s: str) -> str:
    """Limpa e normaliza texto"""
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" ;,.)([]{}\"'")

def safe_cell(value: str) -> str:
    """Prepara valor para CSV"""
    value = (value or "")
    value = value.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    value = re.sub(r"\s+", " ", value).strip()
    return value


# =========================
# EXCEL - PEDIDOS VÁLIDOS
# =========================
def load_valid_pedidos(excel_path: Path) -> Tuple[Set[str], Dict[int, Set[str]]]:
    """Carrega pedidos válidos do Excel"""
    if not excel_path.exists():
        logger.warning(f"Excel não encontrado: {excel_path}")
        return set(), {}
    
    try:
        wb = openpyxl.load_workbook(excel_path, data_only=True)
        ws = wb.active
        
        valid = set()
        by_len = defaultdict(set)
        
        for row in ws.iter_rows(values_only=True):
            for v in row:
                if v is None:
                    continue
                d = normalize_digits(str(v))
                if d.startswith("4") and PEDIDO_MIN_LEN <= len(d) <= PEDIDO_MAX_LEN:
                    valid.add(d)
                    by_len[len(d)].add(d)
        
        logger.info(f"Pedidos carregados: {len(valid)} | Comprimentos: {sorted(by_len.keys())}")
        return valid, dict(by_len)
    
    except Exception as e:
        logger.error(f"Erro ao carregar Excel: {e}")
        return set(), {}


# =========================
# EXTRATORES DE CAMPOS
# =========================
class FieldExtractor:
    """Extratores especializados para cada campo"""
    
    @staticmethod
    def extract_nif(text: str) -> Tuple[str, float]:
        """Extrai NIF com score de confiança"""
        # Procura com label
        m = Patterns.NIF.search(text)
        if m:
            nif = normalize_digits(m.group(1))
            if len(nif) == 9:
                logger.debug(f"NIF encontrado com label: {nif}")
                return nif, 1.0
        
        # Procura qualquer sequência de 9 dígitos
        for match in re.finditer(r"\b\d{9}\b", text):
            nif = match.group(0)
            # Validações básicas de NIF português
            if nif[0] in "12356789":  # Primeiro dígito válido
                logger.debug(f"NIF encontrado (sem label): {nif}")
                return nif, 0.7
        
        return "", 0.0
    
    @staticmethod
    def extract_fornecedor(text: str) -> Tuple[str, float]:
        """Extrai fornecedor"""
        # Com label
        m = Patterns.FORNECEDOR.search(text)
        if m:
            fornecedor = clean_text(m.group(1))
            if 3 <= len(fornecedor) <= 100:
                logger.debug(f"Fornecedor com label: {fornecedor}")
                return fornecedor, 1.0
        
        # Heurística: primeira linha com texto significativo
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        
        for ln in lines[:50]:
            # Ignora linhas com keywords técnicas
            low = ln.lower()
            if any(k in low for k in [
                "nif", "contribuinte", "vat", "nipc",
                "fatura", "factura", "invoice",
                "data", "date", "pedido", "encomenda",
                "total", "iva", "tel", "fax", "email"
            ]):
                continue
            
            # Ignora linhas com datas
            if Patterns.DATE.search(ln):
                continue
            
            # Ignora linhas muito curtas ou longas
            if not (3 <= len(ln) <= 100):
                continue
            
            # Ignora linhas com muitos dígitos (provavelmente não é nome)
            digits = sum(ch.isdigit() for ch in ln)
            if digits / max(len(ln), 1) > 0.35:
                continue
            
            # Ignora linhas all caps com menos de 4 palavras (provavelmente headers)
            words = ln.split()
            if ln.isupper() and len(words) < 4:
                continue
            
            logger.debug(f"Fornecedor por heurística: {ln}")
            return ln, 0.6
        
        return "", 0.0
    
    @staticmethod
    def extract_fatura(text: str) -> Tuple[str, float]:
        """Extrai número de fatura"""
        # Procura com labels
        for m in Patterns.FATURA_LABELS.finditer(text):
            tail = clean_text(m.group(1))
            
            # Remove tudo após keywords de corte
            cut = Patterns.CUTOFF.search(tail)
            if cut:
                tail = tail[:cut.start()].strip()
            
            # Procura padrão de fatura
            mm = Patterns.FATURA_CANDIDATE.search(tail)
            if mm:
                fatura = clean_text(mm.group(0))
                if len(fatura) >= 3:
                    logger.debug(f"Fatura com label: {fatura}")
                    return fatura, 1.0
            
            # Se não encontrou padrão mas tail é válido
            if len(tail) >= 3 and not re.fullmatch(r"\d{9}", tail):
                logger.debug(f"Fatura (tail válido): {tail}")
                return tail, 0.8
        
        # Procura em linhas que mencionam fatura
        for ln in text.splitlines():
            if re.search(r"\b(FATURA|FACTURA|FTFA|FT|INVOICE)\b", ln, re.IGNORECASE):
                ln_clean = clean_text(ln)
                
                cut = Patterns.CUTOFF.search(ln_clean)
                if cut:
                    ln_clean = ln_clean[:cut.start()].strip()
                
                m2 = Patterns.FATURA_CANDIDATE.search(ln_clean)
                if m2:
                    fatura = clean_text(m2.group(0))
                    logger.debug(f"Fatura em linha: {fatura}")
                    return fatura, 0.7
        
        return "", 0.0
    
    @staticmethod
    def extract_pedido(
        text: str,
        valid_pedidos: Set[str],
        pedidos_by_len: Dict[int, Set[str]]
    ) -> Tuple[str, float]:
        """Extrai pedido de compra"""
        
        # 1. Procura com label (máxima confiança)
        m = Patterns.PEDIDO_LABELS.search(text)
        if m:
            d = normalize_digits(m.group(1))
            if d in valid_pedidos:
                logger.debug(f"Pedido com label: {d}")
                return d, 1.0
        
        # 2. Tokens que começam com 4
        for match in Patterns.PEDIDO_TOKEN.finditer(text):
            d = normalize_digits(match.group(0))
            if d in valid_pedidos:
                logger.debug(f"Pedido por token: {d}")
                return d, 0.9
        
        # 3. Busca no stream de dígitos (substring matching)
        digits_stream = normalize_digits(text)
        if not digits_stream:
            return "", 0.0
        
        # Tenta comprimentos maiores primeiro
        for L in sorted(pedidos_by_len.keys(), reverse=True):
            if L < PEDIDO_MIN_LEN or L > PEDIDO_MAX_LEN:
                continue
            
            bucket = pedidos_by_len[L]
            for i in range(0, len(digits_stream) - L + 1):
                chunk = digits_stream[i:i + L]
                if chunk in bucket:
                    logger.debug(f"Pedido por substring: {chunk}")
                    return chunk, 0.7
        
        return "", 0.0


# =========================
# EXTRAÇÃO DE TEXTO
# =========================
def extract_text_from_pdf(
    pdf_path: Path,
    valid_pedidos: Set[str]
) -> Tuple[str, str, float]:
    """Extrai texto de PDF (nativo ou OCR)"""
    
    # Tenta texto nativo primeiro
    parts = []
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                if t.strip():
                    parts.append(t)
        
        native_text = "\n".join(parts).strip()
        
        # Se tem conteúdo razoável, usa
        if len(native_text) > 100:
            logger.info(f"PDF {pdf_path.name}: texto nativo ({len(native_text)} chars)")
            return native_text, "TEXTO", 1.0
    
    except Exception as e:
        logger.warning(f"Erro ao extrair texto nativo: {e}")
    
    # Fallback: OCR
    logger.info(f"PDF {pdf_path.name}: usando OCR")
    try:
        images = convert_from_path(
            str(pdf_path),
            dpi=PDF_DPI,
            poppler_path=POPPLER_PATH
        )
        
        ocr_parts = []
        for i, img in enumerate(images):
            logger.debug(f"OCR página {i+1}/{len(images)}")
            text, _ = OCREngine.ocr_with_rotation(img, valid_pedidos)
            ocr_parts.append(text)
        
        combined = "\n".join(ocr_parts)
        return combined, "OCR", 0.8
    
    except Exception as e:
        logger.error(f"Erro no OCR do PDF: {e}")
        return "", "ERRO", 0.0


def extract_text_from_image(
    img_path: Path,
    valid_pedidos: Set[str]
) -> Tuple[str, str, float]:
    """Extrai texto de imagem"""
    try:
        img = Image.open(str(img_path))
        text, rotation = OCREngine.ocr_with_rotation(img, valid_pedidos)
        
        logger.info(f"Imagem {img_path.name}: OCR ({len(text)} chars, rotação {rotation}°)")
        return text, "OCR", 0.8
    
    except Exception as e:
        logger.error(f"Erro no OCR da imagem: {e}")
        return "", "ERRO", 0.0


# =========================
# PROCESSAMENTO DE ARQUIVO
# =========================
PDF_EXT = {".pdf"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

def process_file(
    path: Path,
    valid_pedidos: Set[str],
    pedidos_by_len: Dict[int, Set[str]]
) -> DocumentData:
    """Processa um arquivo e extrai dados"""
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Processando: {path.name}")
    logger.info(f"{'='*60}")
    
    ext = path.suffix.lower()
    
    # Extrai texto
    if ext in PDF_EXT:
        text, metodo, conf_extracao = extract_text_from_pdf(path, valid_pedidos)
    elif ext in IMG_EXT:
        text, metodo, conf_extracao = extract_text_from_image(path, valid_pedidos)
    else:
        logger.warning(f"Tipo de arquivo não suportado: {ext}")
        return DocumentData(
            ficheiro=path.name,
            tipo=ext,
            metodo="",
            fornecedor="",
            nif="",
            numero_fatura="",
            numero_pedido_compra="",
            estado="IGNORADO",
            confianca=0.0,
            notas="Tipo não suportado"
        )
    
    if not text:
        logger.error("Nenhum texto extraído")
        return DocumentData(
            ficheiro=path.name,
            tipo=ext,
            metodo=metodo,
            fornecedor="",
            nif="",
            numero_fatura="",
            numero_pedido_compra="",
            estado="ERRO",
            confianca=0.0,
            notas="Falha na extração"
        )
    
    # Extrai campos
    logger.info("Extraindo campos...")
    
    fornecedor, conf_forn = FieldExtractor.extract_fornecedor(text)
    nif, conf_nif = FieldExtractor.extract_nif(text)
    fatura, conf_fat = FieldExtractor.extract_fatura(text)
    pedido, conf_ped = FieldExtractor.extract_pedido(text, valid_pedidos, pedidos_by_len)
    
    # Calcula confiança geral
    confiancas = [conf_extracao, conf_forn, conf_nif, conf_fat, conf_ped]
    confianca_geral = sum(c for c in confiancas if c > 0) / max(sum(1 for c in confiancas if c > 0), 1)
    
    # Determina estado
    if pedido:
        if confianca_geral >= 0.8:
            estado = "OK"
        else:
            estado = "REVER"
    else:
        estado = "SEM_PEDIDO"
    
    # Notas
    notas = []
    if conf_ped < 0.9 and pedido:
        notas.append("Pedido com baixa confiança")
    if not fornecedor:
        notas.append("Fornecedor não encontrado")
    if not nif:
        notas.append("NIF não encontrado")
    if not fatura:
        notas.append("Nº fatura não encontrado")
    
    logger.info(f"Resultados:")
    logger.info(f"  Fornecedor: {fornecedor or '(vazio)'} (conf: {conf_forn:.2f})")
    logger.info(f"  NIF: {nif or '(vazio)'} (conf: {conf_nif:.2f})")
    logger.info(f"  Fatura: {fatura or '(vazio)'} (conf: {conf_fat:.2f})")
    logger.info(f"  Pedido: {pedido or '(vazio)'} (conf: {conf_ped:.2f})")
    logger.info(f"  Estado: {estado} (confiança geral: {confianca_geral:.2f})")
    
    return DocumentData(
        ficheiro=path.name,
        tipo=ext,
        metodo=metodo,
        fornecedor=fornecedor,
        nif=nif,
        numero_fatura=fatura,
        numero_pedido_compra=pedido,
        estado=estado,
        confianca=confianca_geral,
        notas="; ".join(notas)
    )


# =========================
# MAIN
# =========================
def main():
    input_dir = Path("entrada")
    out_csv = Path("resultados.csv")
    
    logger.info("="*60)
    logger.info("EXTRAÇÃO EM LOTE - VERSÃO MELHORADA")
    logger.info("="*60)
    
    # Carrega pedidos válidos
    valid_pedidos, pedidos_by_len = load_valid_pedidos(EXCEL_PEDIDOS)
    if not valid_pedidos:
        logger.warning("AVISO: Nenhum pedido válido carregado do Excel")
        logger.warning(f"Esperado: {EXCEL_PEDIDOS.resolve()}")
    
    # Verifica pasta de entrada
    if not input_dir.exists():
        input_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Pasta ./entrada criada. Adicione PDFs e imagens.")
        return
    
    files = [p for p in input_dir.iterdir() if p.is_file()]
    if not files:
        logger.warning("Pasta ./entrada está vazia")
        return
    
    logger.info(f"Encontrados {len(files)} arquivos")
    
    # Processa arquivos
    results: List[DocumentData] = []
    
    for f in sorted(files):
        try:
            doc_data = process_file(f, valid_pedidos, pedidos_by_len)
            results.append(doc_data)
            
            status_icon = "✓" if doc_data.estado == "OK" else "⚠" if doc_data.estado == "REVER" else "✗"
            print(f"{status_icon} [{doc_data.estado:12}] {f.name} (conf: {doc_data.confianca:.2f})")
        
        except Exception as e:
            logger.exception(f"ERRO ao processar {f.name}")
            results.append(DocumentData(
                ficheiro=f.name,
                tipo=f.suffix.lower(),
                metodo="",
                fornecedor="",
                nif="",
                numero_fatura="",
                numero_pedido_compra="",
                estado="ERRO",
                confianca=0.0,
                notas=f"Exceção: {type(e).__name__}"
            ))
    
    # Gera CSV
    logger.info(f"\nGerando CSV: {out_csv}")
    
    with out_csv.open("w", newline="", encoding="utf-8-sig") as fp:
        fieldnames = [
            "ficheiro", "tipo", "metodo",
            "fornecedor", "nif",
            "numero_fatura", "numero_pedido_compra",
            "estado", "confianca", "notas"
        ]
        
        writer = csv.DictWriter(fp, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        
        for doc in results:
            writer.writerow({
                "ficheiro": safe_cell(doc.ficheiro),
                "tipo": safe_cell(doc.tipo),
                "metodo": safe_cell(doc.metodo),
                "fornecedor": safe_cell(doc.fornecedor),
                "nif": safe_cell(doc.nif),
                "numero_fatura": safe_cell(doc.numero_fatura),
                "numero_pedido_compra": safe_cell(doc.numero_pedido_compra),
                "estado": safe_cell(doc.estado),
                "confianca": f"{doc.confianca:.2f}",
                "notas": safe_cell(doc.notas)
            })
    
    # Sumário
    logger.info("\n" + "="*60)
    logger.info("SUMÁRIO")
    logger.info("="*60)
    
    total = len(results)
    ok = sum(1 for r in results if r.estado == "OK")
    rever = sum(1 for r in results if r.estado == "REVER")
    sem_pedido = sum(1 for r in results if r.estado == "SEM_PEDIDO")
    erro = sum(1 for r in results if r.estado == "ERRO")
    
    logger.info(f"Total de arquivos: {total}")
    logger.info(f"  ✓ OK: {ok} ({ok/total*100:.1f}%)")
    logger.info(f"  ⚠ REVER: {rever} ({rever/total*100:.1f}%)")
    logger.info(f"  ✗ SEM PEDIDO: {sem_pedido} ({sem_pedido/total*100:.1f}%)")
    logger.info(f"  ✗ ERRO: {erro} ({erro/total*100:.1f}%)")
    logger.info(f"\nResultados salvos em: {out_csv.resolve()}")
    logger.info(f"Log detalhado em: extracao.log")


if __name__ == "__main__":
    main()