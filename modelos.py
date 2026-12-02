"""
Pipeline de datos y modelos del Asistente del Consumidor.

1. limpiar()          -> limpieza determinística (duplicados, textos vacíos, ciudades)
2. dividir()          -> train/test estratificado ANTES de calcular cualquier estadístico
3. imputar()          -> mediana / moda aprendidas SOLO con train
4. crear_vectorizador -> TF-IDF de palabras (1-2 gramas) + caracteres (3-5 gramas)
5. entrenar_todo()    -> Regresión Logística (base), Red neuronal MLP y K-Means
6. analizar_sesgo()   -> desempeño por registro de lenguaje y mitigación por re-muestreo
"""
import re
import unicodedata
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, silhouette_score)

SEED = 42
CATEGORIAS = ["garantia", "retracto", "publicidad_enganosa",
              "cobros_indebidos", "incumplimiento_entrega", "seguridad_producto"]
NOMBRE_CATEGORIA = {
    "garantia": "Garantía (producto defectuoso)",
    "retracto": "Derecho de retracto",
    "publicidad_enganosa": "Publicidad engañosa / promociones",
    "cobros_indebidos": "Cobros indebidos / reversión del pago",
    "incumplimiento_entrega": "Incumplimiento en la entrega",
    "seguridad_producto": "Seguridad del producto (daños)",
}
MAPA_CIUDADES = {"bogota": "Bogotá", "bogota d.c.": "Bogotá", "medellin": "Medellín",
                 "b/quilla": "Barranquilla", "barranquilla": "Barranquilla"}


# ----------------------------------------------------------------- limpieza
def _sin_tildes(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def normalizar_texto(t):
    """Normalización mínima: espacios y mayúsculas. Las tildes las maneja el TF-IDF."""
    t = str(t).strip()
    return re.sub(r"\s+", " ", t)


def limpiar(raw):
    """Operaciones fila a fila: no aprenden estadísticos, se pueden aplicar antes del split."""
    df = raw.drop_duplicates().copy()                                   # doble radicación
    reporte = {"filas_iniciales": len(raw), "duplicados": len(raw) - len(df)}
    df["texto"] = df["texto"].fillna("").map(normalizar_texto)
    vacio = df["texto"].str.len() < 15                                  # "", ".", "N/A"
    reporte["textos_vacios"] = int(vacio.sum())
    df = df[~vacio].copy()
    df["ciudad"] = df["ciudad"].map(
        lambda c: c if pd.isna(c) else MAPA_CIUDADES.get(_sin_tildes(str(c)).strip().lower(), str(c).strip()))
    reporte["filas_finales"] = len(df)
    return df.reset_index(drop=True), reporte


def dividir(df, test_size=0.2):
    return train_test_split(df, test_size=test_size, stratify=df["categoria"], random_state=SEED)


def imputar(train, test):
    """Mediana y moda calculadas SOLO con train y aplicadas a ambos conjuntos (sin fuga de datos)."""
    mediana, moda = train["monto_cop"].median(), train["ciudad"].mode()[0]
    out = []
    for d in (train, test):
        d = d.copy()
        d["monto_cop"] = d["monto_cop"].fillna(mediana)
        d["ciudad"] = d["ciudad"].fillna(moda)
        out.append(d)
    return out[0], out[1], {"mediana_monto": float(mediana), "moda_ciudad": moda}


# ----------------------------------------------------------------- modelos
def crear_vectorizador():
    """Palabras (1-2 gramas) capturan el significado; caracteres (3-5) toleran errores
    de digitación y abreviaturas ('kiero', 'xq', 'comrpé')."""
    return FeatureUnion([
        ("palabras", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                     strip_accents="unicode", lowercase=True)),
        ("caracteres", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                       sublinear_tf=True, strip_accents="unicode", lowercase=True)),
    ])


def crear_modelos():
    return {
        "Regresión Logística": Pipeline([("tfidf", crear_vectorizador()),
                                         ("clf", LogisticRegression(max_iter=3000, C=5, class_weight="balanced"))]),
        "Red neuronal MLP": Pipeline([("tfidf", crear_vectorizador()),
                                      ("clf", MLPClassifier(hidden_layer_sizes=(128,), activation="relu",
                                                            alpha=1e-3, early_stopping=True, validation_fraction=0.15,
                                                            n_iter_no_change=4, max_iter=60, random_state=SEED))]),
    }


def evaluar(modelo, X, y):
    pred = modelo.predict(X)
    return {"accuracy": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
            "reporte": classification_report(y, pred, labels=CATEGORIAS, output_dict=True, zero_division=0),
            "matriz": confusion_matrix(y, pred, labels=CATEGORIAS).tolist()}


def entrenar_kmeans(textos, ks=range(2, 13), k_elegido=6):
    """Agrupamiento no supervisado: TF-IDF -> SVD (100 dim, análisis semántico latente) -> K-Means.
    La silueta crece casi siempre con k en este dataset (las plantillas forman micro-grupos), por eso
    se fija k = 6 —el número de categorías del negocio— para poder interpretar los grupos."""
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.5, sublinear_tf=True,
                            strip_accents="unicode", stop_words=STOPWORDS_ES)
    lsa = make_pipeline(TruncatedSVD(100, random_state=SEED), Normalizer(copy=False))
    Z = lsa.fit_transform(tfidf.fit_transform(textos))
    tabla = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        tabla.append({"k": k, "inercia": float(km.inertia_),
                      "silueta": float(silhouette_score(Z, km.labels_, random_state=SEED))})
    k_mejor = k_elegido
    km = KMeans(n_clusters=k_mejor, n_init=10, random_state=SEED).fit(Z)
    # términos más representativos de cada clúster (centroide llevado al espacio TF-IDF)
    centros = lsa.named_steps["truncatedsvd"].inverse_transform(km.cluster_centers_)
    vocab = np.array(tfidf.get_feature_names_out())
    terminos = {int(c): vocab[np.argsort(centros[c])[::-1][:8]].tolist() for c in range(k_mejor)}
    return {"tfidf": tfidf, "lsa": lsa, "kmeans": km, "tabla_k": tabla, "k": k_mejor,
            "terminos": terminos, "etiquetas": km.labels_}


def asignar_cluster(km_res, texto):
    Z = km_res["lsa"].transform(km_res["tfidf"].transform([texto]))
    return int(km_res["kmeans"].predict(Z)[0])


STOPWORDS_ES = sorted(set("""a al algo algunas algunos ante antes como con contra cual cuando de del desde donde
durante e el ella ellas ellos en entre era es esa ese eso esta este esto estos fue fueron ha hace hacia hasta
la las le les lo los me mi mis muy nada ni no nos o otra otro para pero poco por porque que quien se sea ser
si sin sobre su sus también te tiene tienen todo tu un una uno unos y ya yo q xq pa pues ve vea aja eche
hola buenas senores señores me permito presentar queja gracias por su atencion atención cordial saludo respetados tambien""".split()))


# ----------------------------------------------------------------- sesgo
def aumentar_con_jerga(df, sustituciones, seed=SEED):
    """Aumento de datos: copia las quejas de train reemplazando expresiones estándar por
    expresiones regionales (diccionario costeño y paisa). No toca los datos de test."""
    rng = np.random.default_rng(seed)
    regiones = list(sustituciones)
    copias = []
    for _, fila in df.iterrows():
        reg = regiones[rng.integers(len(regiones))]
        t, cambio = fila["texto"], False
        for viejo, nuevo in sustituciones[reg]:
            if viejo in t:
                t, cambio = t.replace(viejo, nuevo), True
        if cambio:
            copias.append({**fila.to_dict(), "texto": t, "registro": reg})
    return pd.concat([df, pd.DataFrame(copias)], ignore_index=True)


UMBRAL_REVISION = 0.6   # por debajo de esta confianza, la queja se envía a revisión humana


def analizar_sesgo(modelo_factory, train, test, estres, sustituciones, umbral=UMBRAL_REVISION):
    """Mide el desempeño por registro de lenguaje y en un conjunto de estrés escrito a mano.
    Compara dos mitigaciones:
      A) aumento de datos con un diccionario de regionalismos (re-entrenando el modelo);
      B) umbral de confianza: si la probabilidad máxima < umbral, decide un humano."""
    base = modelo_factory().fit(train["texto"], train["categoria"])
    n_max = train["registro"].value_counts().max()
    balanceado = pd.concat([g.sample(n_max, replace=len(g) < n_max, random_state=SEED)
                            for _, g in train.groupby("registro")])
    aumentado = aumentar_con_jerga(balanceado, sustituciones)
    modelo_aum = modelo_factory().fit(aumentado["texto"], aumentado["categoria"])

    def fila(nombre, d):
        P = base.predict_proba(d["texto"])
        conf, pred = P.max(axis=1), base.classes_[P.argmax(axis=1)]
        ok = pred == d["categoria"].values
        acepta = conf >= umbral
        return {"conjunto": nombre, "n": len(d), "accuracy": ok.mean(), "confianza_media": conf.mean(),
                "pct_a_revision_humana": 1 - acepta.mean(),
                "accuracy_casos_automaticos": ok[acepta].mean() if acepta.any() else np.nan,
                "errores_atrapados": f"{int((~ok & ~acepta).sum())}/{int((~ok).sum())}",
                "accuracy_con_aumento_datos": accuracy_score(d["categoria"], modelo_aum.predict(d["texto"]))}

    filas = [fila(f"test · {reg}", g) for reg, g in test.groupby("registro")]
    filas.append(fila("test · TOTAL", test))
    filas.append(fila("estrés · quejas coloquiales escritas a mano", estres))
    return pd.DataFrame(filas).set_index("conjunto"), train["registro"].value_counts().to_dict()


# ----------------------------------------------------------------- prioridad (reglas transparentes)
PALABRAS_URGENCIA = ["incendi", "explot", "descarga", "quemad", "lastim", "herid", "humo", "peligro",
                     "niño", "nino", "hijo", "adulto mayor", "urgente", "urge", "salud"]


def _a_numero(m):
    """'800.000' o '1,200,000' -> 800000 / 1200000."""
    return int(re.sub(r"[.,]", "", m))


def calcular_prioridad(texto, categoria):
    """Prioridad por reglas explicables (no es un modelo de caja negra)."""
    t = _sin_tildes(texto.lower())
    motivos = []
    if categoria == "seguridad_producto":
        motivos.append("riesgo para la seguridad o la salud")
    if any(p in t for p in PALABRAS_URGENCIA):
        motivos.append("menciona daño físico, menores o urgencia")
    montos = [_a_numero(m) for m in re.findall(r"\$?\s?(\d{1,3}(?:[.,]\d{3})+)", t)]
    if montos and max(montos) >= 1_000_000:
        motivos.append(f"monto alto (${max(montos):,.0f})".replace(",", "."))
    if motivos:
        return "Alta", motivos
    if categoria in ("cobros_indebidos", "incumplimiento_entrega"):
        return "Media", ["afecta el dinero del consumidor"]
    return "Media" if categoria == "garantia" else "Baja", ["sin señales de urgencia"]


# ----------------------------------------------------------------- todo junto
def entrenar_todo(raw, estres, sustituciones, con_cv=True):
    limpio, rep_limpieza = limpiar(raw)
    train, test = dividir(limpio)
    train, test, rep_imput = imputar(train, test)
    resultados, modelos = {}, {}
    for nombre, modelo in crear_modelos().items():
        modelo.fit(train["texto"], train["categoria"])
        resultados[nombre] = evaluar(modelo, test["texto"], test["categoria"])
        if con_cv:
            cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
            f1 = cross_val_score(crear_modelos()[nombre], train["texto"], train["categoria"], cv=cv, scoring="f1_macro")
            resultados[nombre]["f1_cv"] = [float(f1.mean()), float(f1.std())]
        modelos[nombre] = modelo
    mlp = modelos["Red neuronal MLP"].named_steps["clf"]
    resultados["Red neuronal MLP"]["curva_perdida"] = [float(x) for x in mlp.loss_curve_]
    resultados["Red neuronal MLP"]["curva_val"] = [float(x) for x in mlp.validation_scores_]
    km = entrenar_kmeans(train["texto"])
    sesgo, dist_reg = analizar_sesgo(lambda: crear_modelos()["Regresión Logística"], train, test,
                                     estres, sustituciones)
    return {"limpio": limpio, "train": train, "test": test, "modelos": modelos, "resultados": resultados,
            "kmeans": km, "sesgo": sesgo, "dist_registros": dist_reg,
            "reporte_datos": {**rep_limpieza, **rep_imput, "n_train": len(train), "n_test": len(test)}}
