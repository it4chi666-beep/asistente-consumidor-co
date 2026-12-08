"""
RAG (Generación Aumentada por Recuperación) sobre la Ley 1480 de 2011 — Estatuto del Consumidor.

Flujo:
  1. Corpus: el texto oficial de la ley dividido en artículos (data/processed/ley_1480_articulos.json).
  2. Fragmentación: un fragmento por artículo; los artículos largos se parten por numerales/párrafos.
  3. Indexación: cada fragmento se convierte en un vector (embeddings de Gemini). Si no hay clave
     de API o el servicio falla, se usa un índice TF-IDF local como respaldo.
  4. Recuperación: similitud coseno entre el vector de la pregunta y los vectores de los fragmentos.
  5. Generación: Gemini redacta la respuesta USANDO SOLO los fragmentos recuperados y citando
     el artículo. Si la generación falla, se devuelven los artículos recuperados (modo extractivo).
"""
import json
import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

RAIZ = Path(__file__).resolve().parents[1]
RUTA_ARTICULOS = RAIZ / "data" / "processed" / "ley_1480_articulos.json"

# Modelos vigentes en dic-2026 (los 2.0 ya fueron apagados; los 2.5 solo están disponibles para cuentas antiguas)
MODELOS_GENERACION = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-flash-latest", "gemini-2.5-flash"]
MODELOS_EMBEDDING = ["gemini-embedding-001"]  # gemini-embedding-2 devuelve 1 vector por petición y gasta la cuota

INSTRUCCIONES = """Eres un asistente de orientación al consumidor en Colombia.
Respondes en español claro y sencillo, usando ÚNICAMENTE los fragmentos de la Ley 1480 de 2011
(Estatuto del Consumidor) que se te entregan como contexto.
Reglas:
- Cita el artículo de donde sale cada afirmación con el formato (Ley 1480, Art. N).
- Si los fragmentos no contienen la respuesta, dilo con honestidad y no inventes normas, plazos ni cifras.
- No des asesoría legal personalizada: orienta y recomienda acudir a la Superintendencia de
  Industria y Comercio (SIC) o a un abogado cuando el caso lo requiera.
- Sé breve: máximo 2 párrafos y, si sirve, una lista corta de pasos."""


# ----------------------------------------------------------------- corpus
def cargar_articulos(ruta=RUTA_ARTICULOS):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def fragmentar(articulos, max_chars=1400, solape=150):
    """Un fragmento por artículo; si es muy largo, se divide en bloques con solapamiento
    para no cortar ideas a la mitad. Cada fragmento conserva su número de artículo."""
    fragmentos = []
    for a in articulos:
        capitulo = f" (Capítulo: {a['capitulo']})" if a.get("capitulo") else ""
        encabezado = f"Ley 1480 de 2011, Artículo {a['numero']}. {a['titulo']}{capitulo}"
        texto = a["texto"].strip()
        if len(texto) <= max_chars:
            fragmentos.append({"numero": a["numero"], "titulo": a["titulo"], "parte": 1,
                               "texto": texto, "para_indexar": f"{encabezado}\n{texto}"})
            continue
        parrafos = []
        for p in (p.strip() for p in re.split(r"\n+", texto) if p.strip()):
            if len(p) <= max_chars:
                parrafos.append(p)
            else:                                          # párrafo enorme: se parte por oraciones
                parrafos += [o.strip() for o in re.split(r"(?<=[.;:])\s+", p) if o.strip()]
        bloque, parte = "", 1
        for p in parrafos:
            if bloque and len(bloque) + len(p) > max_chars:
                fragmentos.append({"numero": a["numero"], "titulo": a["titulo"], "parte": parte,
                                   "texto": bloque, "para_indexar": f"{encabezado} (parte {parte})\n{bloque}"})
                parte += 1
                bloque = bloque[-solape:] + "\n" + p      # solapamiento con el bloque anterior
            else:
                bloque = f"{bloque}\n{p}" if bloque else p
        if bloque:
            fragmentos.append({"numero": a["numero"], "titulo": a["titulo"], "parte": parte,
                               "texto": bloque, "para_indexar": f"{encabezado} (parte {parte})\n{bloque}"})
    return fragmentos


# ----------------------------------------------------------------- expansión de consulta (solo TF-IDF)
# El índice TF-IDF compara palabras exactas: "¿cuánto dura?" no coincide con "término". Este pequeño
# diccionario traduce expresiones cotidianas al vocabulario de la ley (no se usa con embeddings).
EXPANSIONES = [
    (r"\bdur(a|an|ar|acion|ación)\b|cu[aá]nto tiempo", "término plazo"),
    (r"no me (dijeron|informaron|indicaron)|no dec[ií]a nada|sin decir", "no indicarse término un año"),
    (r"devolv|devoluc|arrepent|ya no (lo|la|los|las) quiero", "retracto"),
    (r"tarjeta|cobr(o|aron) (doble|dos veces)|fraude|no autoric", "reversión del pago"),
    (r"publicidad|anunci|promoci|descuento", "publicidad engañosa información"),
    (r"da[ñn]|defect|no (funciona|sirve|prende)", "garantía calidad idoneidad"),
    (r"no (me )?(lo |la )?(han )?entreg|no llega", "entrega"),
]


def expandir_consulta(consulta):
    t = consulta.lower()
    extra = [termino for patron, termino in EXPANSIONES if re.search(patron, t)]
    return f"{consulta} {' '.join(extra)}".strip()


# ----------------------------------------------------------------- índice vectorial
def _normalizar(M):
    M = np.asarray(M, dtype=np.float32)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)


class IndiceVectorial:
    """Matriz de vectores normalizados en memoria; la similitud coseno es un producto punto.
    (Equivale a lo que hacen bases vectoriales como FAISS o Chroma, a escala de un solo documento.)"""

    def __init__(self, fragmentos, cliente=None):
        self.fragmentos = fragmentos
        self.cliente = cliente
        self.motor, self.modelo_embedding, self.error_embedding = "tfidf", None, None
        textos = [f["para_indexar"] for f in fragmentos]
        # El índice TF-IDF se construye siempre: es el respaldo si Gemini falla en cualquier momento.
        self.tfidf = FeatureUnion([
            ("p", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode")),
            ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                  strip_accents="unicode"))])
        self.matriz_tfidf = self.tfidf.fit_transform(textos)
        if cliente is not None:
            try:
                self.matriz = _normalizar(self._embeber(textos, "RETRIEVAL_DOCUMENT"))
                self.motor = "gemini"
                self._autoverificar()
            except Exception as e:                         # sin cuota, modelo no disponible, etc.
                self.motor, self.error_embedding = "tfidf", str(e)

    def _autoverificar(self):
        """Prueba de humo: con embeddings correctos, una pregunta obvia debe traer su artículo."""
        prueba = [("¿Puedo devolver un producto que compré por internet?", "47"),
                  ("¿Cuánto dura la garantía de un producto nuevo?", "8")]
        for consulta, art in prueba:
            if art not in [str(r["numero"]) for r in self.buscar(consulta, k=6)]:
                raise RuntimeError(f"los embeddings de {self.modelo_embedding} no superaron la autoverificación")

    def _embeber(self, textos, tarea):
        from google.genai import types
        ultimo_error = None
        for modelo in ([self.modelo_embedding] if self.modelo_embedding else MODELOS_EMBEDDING):
            try:
                config = types.EmbedContentConfig(task_type=tarea)
                vectores = []
                for i in range(0, len(textos), 50):          # lotes de 50 textos por petición
                    lote = textos[i:i + 50]
                    r = self.cliente.models.embed_content(model=modelo, contents=lote, config=config)
                    if len(r.embeddings) != len(lote):     # algunos modelos devuelven 1 vector por petición
                        r_emb = []
                        for t in lote:
                            r_emb += self.cliente.models.embed_content(model=modelo, contents=t, config=config).embeddings[:1]
                    else:
                        r_emb = r.embeddings
                    vectores += [e.values for e in r_emb]
                if len(vectores) != len(textos):
                    raise RuntimeError(f"{modelo} devolvió {len(vectores)} vectores para {len(textos)} textos")
                self.modelo_embedding = modelo
                return vectores
            except Exception as e:
                ultimo_error = e
        raise RuntimeError(f"No fue posible generar embeddings: {ultimo_error}")

    def _sims_tfidf(self, consulta):
        q = self.tfidf.transform([expandir_consulta(consulta)])
        M = self.matriz_tfidf
        return (M @ q.T).toarray().ravel() / (
            np.sqrt(M.multiply(M).sum(axis=1)).A.ravel() * np.sqrt(q.multiply(q).sum()) + 1e-12)

    def buscar(self, consulta, k=4):
        sims = None
        if self.motor == "gemini":
            try:
                q = _normalizar(self._embeber([consulta], "RETRIEVAL_QUERY"))[0]
                sims = self.matriz @ q
            except Exception as e:                         # falla puntual de la API: se responde con TF-IDF
                self.error_embedding = str(e)
        if sims is None:
            sims = self._sims_tfidf(consulta)
        orden = np.argsort(sims)[::-1]
        resultados, vistos = [], set()
        for i in orden:                                    # un resultado por artículo
            f = self.fragmentos[i]
            if f["numero"] in vistos:
                continue
            vistos.add(f["numero"])
            resultados.append({**f, "similitud": float(sims[i])})
            if len(resultados) == k:
                break
        return resultados


# ----------------------------------------------------------------- generación
def crear_cliente(api_key):
    if not api_key:
        return None
    try:
        from google import genai
        from google.genai import types
        # máximo 40 s por petición y sin reintentos largos: si un modelo falla, se pasa al siguiente
        for crear_opciones in (lambda: types.HttpOptions(timeout=40_000, retry_options=types.HttpRetryOptions(attempts=1)),
                               lambda: types.HttpOptions(timeout=40_000)):
            try:
                return genai.Client(api_key=api_key, http_options=crear_opciones())
            except Exception:
                pass
        return genai.Client(api_key=api_key)
    except Exception:
        return None


def construir_prompt(pregunta, fragmentos, contexto_extra=""):
    contexto = "\n\n".join(f"[Ley 1480, Art. {f['numero']} — {f['titulo']}]\n{f['texto']}" for f in fragmentos)
    extra = f"\nInformación adicional del caso: {contexto_extra}\n" if contexto_extra else ""
    return (f"FRAGMENTOS DE LA LEY (única fuente permitida):\n{contexto}\n{extra}\n"
            f"PREGUNTA DEL CONSUMIDOR: {pregunta}\n\nRespuesta:")


def _priorizar(modelo):
    """Deja de primero el modelo que sí respondió, para no volver a esperar a los que fallan."""
    if modelo in MODELOS_GENERACION:
        MODELOS_GENERACION.remove(modelo)
        MODELOS_GENERACION.insert(0, modelo)


def responder(pregunta, indice, cliente=None, k=4, contexto_extra=""):
    """Devuelve dict con la respuesta, los fragmentos usados y el modo (generativo o extractivo)."""
    fragmentos = indice.buscar(f"{pregunta} {contexto_extra}".strip(), k=k)
    if cliente is not None:
        from google.genai import types
        prompt = construir_prompt(pregunta, fragmentos, contexto_extra)
        errores = []
        for modelo in list(MODELOS_GENERACION):
            try:
                r = cliente.models.generate_content(
                    model=modelo, contents=prompt,
                    config=types.GenerateContentConfig(system_instruction=INSTRUCCIONES, temperature=0.2))
                if r.text:
                    _priorizar(modelo)
                    return {"respuesta": r.text.strip(), "fuentes": fragmentos, "modo": f"generativo ({modelo})"}
                errores.append(f"{modelo}: respuesta vacía")
            except Exception as e:
                errores.append(f"{modelo}: {str(e)[:90]}")
        modo = "extractivo (Gemini no respondió → " + " | ".join(errores) + ")"
    else:
        modo = "extractivo (sin clave de Gemini)"
    resumen = "\n\n".join(f"**Art. {f['numero']} — {f['titulo']}:** {f['texto'][:450]}…" for f in fragmentos[:3])
    return {"respuesta": "Estos son los artículos de la Ley 1480 más relacionados con tu consulta:\n\n" + resumen,
            "fuentes": fragmentos, "modo": modo}
