# preprocess_judicial.py
from __future__ import annotations
import re
import unicodedata
from dataclasses import dataclass

_HEADER_RE = re.compile(
    r"""(?mx)
    ^\s*PODER\s+JUDICI[ÁA]RIO.*?\n        # cabeçalho do tribunal
    .*?E-mail:.*?\n?                      # linha do e-mail no cabeçalho
    """,
)
_ESAJ_BLOCK_RE = re.compile(
    r"""(?mx)
    ^\s*Para\s+conferir\s+o\s+original.*?$|
    ^\s*Este\s+documento\s+.*assinado\s+digitalmente.*?$|
    ^\s*https?://\S+$
    """,
)
_FLS_RE = re.compile(r"(?m)^\s*fls?\.\s*\d+\s*$")
_PAGE_NUMBER_ONLY = re.compile(r"(?m)^\s*\d{1,4}\s*$")

# Frases/processuais comuns para remoção
_FORMULAS_RE = re.compile(
    r"""(?imx)
    ^\s*Publique-se\.\s*Registre-se\.\s*Intime-se\.\s*$|
    ^\s*Decido\.\s*$|
    ^\s*Relatei,\s+no\s+pertinente\.\s*$|
    ^\s*A[çc][aã]o\s+isenta\s+de\s+custas.*$|
    ^\s*Certifique\s+a\s+Serventia.*$|
    ^\s*Expedientes\s+pertinentes.*$|
    ^\s*Cientifiquem-se\.\s*$|
    ^\s*Publique-se\.\s*$|
    ^\s*Registre-se\.\s*$|
    ^\s*Intime-se\.\s*$
    """,
)

# Jurisprudências: títulos/ementas comuns
_JURIS_START_RE = re.compile(
    r"""(?imx)
    ^\s*(EMENTA:|PROCESSUAL\s+CIVIL\.|REEXAME\s+NECESS[AÁ]RIO\.|APELA[ÇC][AÃ]O\.)\s*
    """
)

# Enunciados que queremos manter, mas sem excesso de formatação
_ENUNCIADO_HEADER_RE = re.compile(r"(?im)^\s*ENUNCIADO\s*n?[ºo]?\s*\d+\s*:?\s*$")

# Valores monetários/datas/CIDs (para *não* perder em normalizações agressivas)
_MONEY_RE = re.compile(r"R\$\s*\d{1,3}(\.\d{3})*,\d{2}")
_DATE_RE = re.compile(
    r"(?i)\b(\d{1,2}\s+de\s+[A-Za-zçéáíóúãõ]+\s+de\s+\d{4}|\d{2}/\d{2}/\d{4})\b"
)
_CID_RE = re.compile(r"\bCID[- ]?10[:\s]*[A-Z]\d{2}(?:\.\d)?\b")

@dataclass
class PreprocessSettings:
    drop_headers_and_footers: bool = True
    drop_esaj_blocks: bool = True
    drop_folios_and_page_numbers: bool = True
    drop_formulas_processuais: bool = True
    dedupe_adjacent_lines: bool = True
    normalize_whitespace: bool = True
    fix_hyphen_newlines: bool = True
    fix_midword_newlines: bool = True
    normalize_unicode_nfc: bool = True
    normalize_tables_inline: bool = True
    truncate_jurisprudence: bool = True
    jurisprudence_max_chars: int = 600  # mantém só o essencial
    keep_enunciados: bool = True

def _normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text)

def _strip_headers_footers(text: str) -> str:
    return _HEADER_RE.sub("", text)

def _strip_esaj_blocks(text: str) -> str:
    return _ESAJ_BLOCK_RE.sub("", text)

def _strip_folios_pages(text: str) -> str:
    text = _FLS_RE.sub("", text)
    text = _PAGE_NUMBER_ONLY.sub("", text)
    return text

def _drop_formulas(text: str) -> str:
    return _FORMULAS_RE.sub("", text)

def _fix_hyphen_newlines(text: str) -> str:
    # junta "admi-\nnistração" -> "administração"
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)
    return text

def _fix_midword_newlines(text: str) -> str:
    # quebra de linha entre letras -> espaço
    text = re.sub(r"(?<=\w)\n(?=\w)", " ", text)
    # múltiplas quebras quebrando frases -> um espaço
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)  # normaliza novas linhas
    return text

def _normalize_whitespace(text: str) -> str:
    # colapsa espaços múltiplos
    text = re.sub(r"[ \t]+", " ", text)
    # remove linhas vazias excessivas (deixa no máx. 1)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def _dedupe_adjacent_lines(text: str) -> str:
    lines = text.splitlines()
    out = []
    prev = None
    for ln in lines:
        ln_norm = ln.strip()
        if not ln_norm:
            # preserva um vazio se o anterior não era vazio
            if prev != "":
                out.append("")
                prev = ""
            continue
        if ln_norm == prev:
            continue
        out.append(ln_norm)
        prev = ln_norm
    return "\n".join(out)

def _normalize_tables_inline(text: str) -> str:
    """
    Converte linhas de tabela simples tipo:
      'Psicologia R$ 6,30 (sessão)'
    para:
      'Psicologia: R$ 6,30 por sessão.'
    """
    def repl(m: re.Match) -> str:
        item = m.group("item").strip()
        price = m.group("price").strip()
        unit = m.group("unit") or ""
        unit = unit.strip("() ").strip()
        unit = f" por {unit}" if unit else ""
        return f"{item}: {price}{unit}."
    pattern = re.compile(
        r"(?im)^(?P<item>[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç/ ]{2,})\s+(?P<price>R\$\s*\d{1,3}(?:\.\d{3})*,\d{2})\s*(?P<unit>\([^)]+\))?\s*$"
    )
    return pattern.sub(repl, text)

def _truncate_jurisprudence_blocks(text: str, max_chars: int) -> str:
    """
    Para blocos iniciados por 'EMENTA:', 'PROCESSUAL CIVIL.', etc.,
    mantém apenas os primeiros N caracteres (mantendo CIDs/valores/datas).
    """
    out_lines = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if _JURIS_START_RE.match(ln):
            block = [ln]
            i += 1
            # agrega até blank line dupla ou fim
            while i < len(lines) and lines[i].strip():
                block.append(lines[i])
                i += 1
            blk = "\n".join(block)
            # preserva valores/datas/CIDs detectados antes do corte
            if len(blk) > max_chars:
                kept = blk[:max_chars].rstrip()
                # garanta que tokens importantes apareçam
                imp = []
                imp.extend(_MONEY_RE.findall(blk))
                imp.extend(_DATE_RE.findall(blk))
                imp.extend(_CID_RE.findall(blk))
                imp = list({s if isinstance(s, str) else " ".join(s) for s in imp})
                if imp:
                    kept += "\n(… resumo; referências: " + "; ".join(imp[:5]) + ")"
                blk = kept
            out_lines.append(blk)
            # pular linhas em branco seguintes imediatas
            while i < len(lines) and not lines[i].strip():
                i += 1
            continue
        else:
            out_lines.append(ln)
            i += 1
    return "\n".join(out_lines)

def _normalize_enunciados(text: str) -> str:
    # Converte cabeçalhos de enunciados em formato limpo "ENUNCIADO 41: ..."
    lines = text.splitlines()
    for idx, ln in enumerate(lines):
        if _ENUNCIADO_HEADER_RE.match(ln):
            lines[idx] = re.sub(r"\s+", " ", ln.strip()).upper().rstrip(":") + ":"
    return "\n".join(lines)

def preprocess(text: str, settings: PreprocessSettings | None = None) -> str:
    """
    Pipeline principal de pré-processamento/normalização para decisões/sentenças.
    """
    s = settings or PreprocessSettings()

    if s.normalize_unicode_nfc:
        text = _normalize_unicode(text)

    if s.drop_headers_and_footers:
        text = _strip_headers_footers(text)

    if s.drop_esaj_blocks:
        text = _strip_esaj_blocks(text)

    if s.drop_folios_and_page_numbers:
        text = _strip_folios_pages(text)

    if s.fix_hyphen_newlines:
        text = _fix_hyphen_newlines(text)

    if s.fix_midword_newlines:
        text = _fix_midword_newlines(text)

    if s.normalize_tables_inline:
        text = _normalize_tables_inline(text)

    if s.keep_enunciados:
        text = _normalize_enunciados(text)

    if s.truncate_jurisprudence:
        text = _truncate_jurisprudence_blocks(text, s.jurisprudence_max_chars)

    if s.drop_formulas_processuais:
        text = _drop_formulas(text)

    if s.dedupe_adjacent_lines:
        text = _dedupe_adjacent_lines(text)

    if s.normalize_whitespace:
        text = _normalize_whitespace(text)

    return text


# ---------- Exemplo de uso ----------
if __name__ == "__main__":
    import sys, pathlib
    p = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if not p or not p.exists():
        print("Uso: python preprocess_judicial.py <arquivo.txt>")
        sys.exit(1)
    raw = p.read_text(encoding="utf-8", errors="ignore")
    cleaned = preprocess(raw)
    outp = p.with_suffix(".clean.txt")
    outp.write_text(cleaned, encoding="utf-8")
    print(f"Arquivo limpo salvo em: {outp}")
