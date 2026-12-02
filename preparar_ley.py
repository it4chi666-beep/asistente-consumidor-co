"""
Convierte el PDF oficial de la Ley 1480 de 2011 (normograma de la Cancillería) en una lista de
artículos JSON para el RAG: data/processed/ley_1480_articulos.json

- Conserva el texto VIGENTE de cada artículo.
- Elimina las anotaciones editoriales del normograma (Notas de Vigencia, Jurisprudencia,
  Legislación Anterior / textos originales derogados, Notas del Editor, Concordancias).
- Guarda el capítulo de cada artículo como contexto adicional para la búsqueda.

Requiere 'pdftotext' (poppler-utils). Uso:  python src/preparar_ley.py
Fuente: https://www.cancilleria.gov.co/sites/default/files/Normograma/docs/pdf/ley_1480_2011.pdf
"""
import json
import re
import subprocess
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
PDF = RAIZ / "data" / "raw" / "ley_1480_2011.pdf"
SALIDA = RAIZ / "data" / "processed" / "ley_1480_articulos.json"

ENCABEZADOS_NOTA = ("Notas de Vigencia", "Jurisprudencia Vigencia", "Legislación Anterior",
                    "Notas del Editor", "Concordancias", "Doctrina Concordante")
RE_ARTICULO = re.compile(r"^\s*ART[ÍI]CULO\s+(\d+)[oº°]?\.\s*(.*)$")
RE_TITULO_ART = re.compile(r"^((?:[A-ZÁÉÍÓÚÑÜ0-9,;()\-–\"' ]|\s)+?)\.\s+(.*)$")


def extraer_lineas(pdf=PDF):
    texto = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True,
                           text=True, check=True).stdout
    return texto.replace("\f", "\n").splitlines()


def limpiar_lineas(lineas):
    """Quita el preámbulo y las anotaciones editoriales. Las notas del normograma están sangradas
    con un espacio; el texto de la ley empieza en la columna 0 (o con 'ARTÍCULO' sangrado)."""
    inicio = next(i for i, l in enumerate(lineas) if RE_ARTICULO.match(l))
    limpias, en_nota = [], False
    for l in lineas[inicio:]:
        s = l.strip()
        if s.startswith(ENCABEZADOS_NOTA):
            en_nota = True
            continue
        if en_nota:
            # Las notas van sangradas con UN espacio (incluso los textos originales derogados que
            # empiezan con " ARTÍCULO N."); los encabezados reales van en columna 0 o con 2+ espacios.
            una_sangria = l.startswith(" ") and not l.startswith("  ")
            if not s or una_sangria or (l.startswith(" ") and not RE_ARTICULO.match(l)):
                continue
            en_nota = False
        limpias.append(l.rstrip())
    return limpias


def partir_articulos(lineas):
    articulos, actual, capitulo, esperando_nombre_cap = [], None, "", False
    for l in lineas:
        s = l.strip()
        if re.match(r"^(TÍTULO|CAPÍTULO)\s+[IVXLC]+\.?", s):
            resto = re.sub(r"^(TÍTULO|CAPÍTULO)\s+[IVXLC]+\.?\s*", "", s)
            if s.startswith("CAPÍTULO"):
                capitulo = resto.strip(" .") if resto and "<No incluido" not in resto else ""
                esperando_nombre_cap = not resto
            continue
        if esperando_nombre_cap and s and s.isupper() and not RE_ARTICULO.match(l):
            capitulo, esperando_nombre_cap = s.strip(" ."), False
            continue
        if esperando_nombre_cap and s.isupper() is False and s:
            esperando_nombre_cap = False
        m = RE_ARTICULO.match(l)
        if m:
            if actual:
                articulos.append(actual)
            actual = {"numero": int(m.group(1)), "capitulo": capitulo.title(), "lineas": [m.group(2)]}
            continue
        if actual is not None:
            actual["lineas"].append(s)
    if actual:
        articulos.append(actual)
    return articulos


def normalizar(articulo):
    """Une las líneas cortadas por el PDF respetando los párrafos y separa título y texto."""
    parrafos, buf = [], []
    for s in articulo["lineas"]:
        if s:
            buf.append(s)
        elif buf:
            parrafos.append(" ".join(buf)); buf = []
    if buf:
        parrafos.append(" ".join(buf))
    cuerpo = "\n".join(parrafos)
    # Marcas editoriales del normograma que no hacen parte del texto legal
    cuerpo = re.sub(r"<[^<>]{0,300}?(nuevo texto es el siguiente:|Ver Notas del Editor|Aparte tachado INEXEQUIBLE|sic)>\s*",
                    "", cuerpo)
    cuerpo = re.sub(r"[ \t]+", " ", cuerpo).strip()
    # El título del artículo es el texto en MAYÚSCULAS antes del primer punto: "GARANTÍA LEGAL."
    m = re.match(r"^([A-ZÁÉÍÓÚÑÜ0-9][A-ZÁÉÍÓÚÑÜ0-9 ,;()\-–/\"']+?)\.\s*(.*)$", cuerpo, flags=re.S)
    titulo, texto = (m.group(1).strip(), m.group(2).strip()) if m else ("", cuerpo)
    vigente = not re.match(r"^<\s*Art[íi]culo\s+(derogado|INEXEQUIBLE)", texto, flags=re.I)
    return {"numero": articulo["numero"], "titulo": titulo.capitalize() or articulo["capitulo"],
            "capitulo": articulo["capitulo"], "vigente": vigente, "texto": texto}


def main():
    todos = [normalizar(a) for a in partir_articulos(limpiar_lineas(extraer_lineas()))]
    articulos = [a for a in todos if a["vigente"]]
    print("Excluidos (derogados o inexequibles):", [a["numero"] for a in todos if not a["vigente"]])
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(json.dumps(articulos, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(articulos)} artículos -> {SALIDA}")


if __name__ == "__main__":
    main()
