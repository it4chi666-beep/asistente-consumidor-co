"""
Asistente del Consumidor Colombiano — Proyecto Integrador · Inteligencia Artificial 1
Autor: Edwin Jordy Camargo Ramírez · Ingeniería de Software · Institución Universitaria de Colombia

Ejecutar localmente:  streamlit run app.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))
from modelos import (entrenar_todo, asignar_cluster, calcular_prioridad, NOMBRE_CATEGORIA,  # noqa: E402
                     CATEGORIAS, UMBRAL_REVISION)
from generar_datos import SUSTITUCIONES  # noqa: E402
import rag  # noqa: E402
import agente  # noqa: E402

st.set_page_config(page_title="Asistente del Consumidor · Ley 1480", page_icon="⚖️", layout="wide")

EJEMPLOS = [
    "Compré un celular y a los 20 días dejó de funcionar. La tienda dice que fue mal uso y no me responde la garantía.",
    "Pedí unos audífonos por la página web hace 2 días, no los he abierto y ya no los quiero, pero no me aceptan la devolución.",
    "El almacén anunciaba el televisor con 40% de descuento y en la caja me cobraron el precio completo.",
    "Me aparece un cobro de 1.250.000 pesos en la tarjeta que yo no autoricé, compré en una tienda virtual que resultó ser fraude.",
    "Pagué un sofá hace un mes y todavía no me lo entregan, la transportadora no da razón.",
    "El cargador del portátil explotó mientras estaba cargando y mi hijo se quemó la mano.",
    "ajá compadre, la nevera se totió a la semana y en el local dicen que eso fue que yo la golpeé",
]


# ----------------------------------------------------------------- carga (se ejecuta una sola vez)
@st.cache_resource(show_spinner="Entrenando los modelos (≈10 s, solo la primera vez)…")
def cargar_modelos():
    ruta_raw = RAIZ / "data" / "raw" / "quejas_consumidores_raw.csv"
    ruta_estres = RAIZ / "data" / "raw" / "quejas_estres_regional.csv"
    if ruta_raw.exists() and ruta_estres.exists():
        raw, estres = pd.read_csv(ruta_raw), pd.read_csv(ruta_estres)
    else:  # si los CSV no se subieron al repositorio, se regeneran (semilla fija = mismos datos)
        from generar_datos import generar, generar_estres
        raw, estres = generar(), generar_estres()
    return entrenar_todo(raw, estres, SUSTITUCIONES, con_cv=False)


def obtener_api_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:          # no existe secrets.toml (ejecución local sin configurar)
        return ""


@st.cache_resource(show_spinner="Indexando la Ley 1480 de 2011…")
def cargar_rag(api_key):
    cliente = rag.crear_cliente(api_key)
    if not rag.RUTA_ARTICULOS.exists():
        st.error("Falta el archivo data/processed/ley_1480_articulos.json en el repositorio. "
                 "Súbelo a GitHub en esa misma carpeta y reinicia la app.")
        st.stop()
    fragmentos = rag.fragmentar(rag.cargar_articulos())
    return rag.IndiceVectorial(fragmentos, cliente), cliente


def metricas_guardadas():
    ruta = RAIZ / "reports" / "metricas.json"
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}


R = cargar_modelos()
API_KEY = obtener_api_key()
INDICE, CLIENTE = cargar_rag(API_KEY)
LR = R["modelos"]["Regresión Logística"]
MLP = R["modelos"]["Red neuronal MLP"]

# ----------------------------------------------------------------- barra lateral
with st.sidebar:
    st.header("⚖️ Asistente del Consumidor")
    st.write("Clasifica quejas de consumo con *Machine Learning* y orienta al usuario con un "
             "**RAG** sobre la **Ley 1480 de 2011** (Estatuto del Consumidor).")
    st.divider()
    st.subheader("Estado del sistema")
    st.write(f"🧠 Clasificador: **Regresión Logística + Red neuronal MLP**")
    st.write(f"🔎 Índice vectorial: **{'embeddings de Gemini' if INDICE.motor == 'gemini' else 'TF-IDF local'}** "
             f"({len(INDICE.fragmentos)} fragmentos)")
    if INDICE.motor != "gemini" and getattr(INDICE, "error_embedding", None):
        st.caption(f"Embeddings de Gemini no disponibles: {INDICE.error_embedding[:160]}")
    st.write(f"✍️ Generación: **{'Gemini' if CLIENTE else 'modo extractivo (sin clave)'}**")
    st.divider()
    st.caption("Proyecto Integrador · Inteligencia Artificial 1 · Edwin Jordy Camargo Ramírez · "
               "Institución Universitaria de Colombia")
    st.warning("Herramienta educativa de orientación. **No es asesoría legal.** "
               "Para casos concretos, acuda a la Superintendencia de Industria y Comercio (SIC).")
    st.info("🔒 La app no guarda lo que usted escribe, pero el texto se envía a la API de Google Gemini "
            "para generar la respuesta. **No escriba nombres, cédulas, teléfonos ni datos bancarios.**")

st.title("Asistente del Consumidor Colombiano")
tab1, tab2, tab5, tab3, tab4 = st.tabs(["📝 Analizar mi queja", "💬 Pregúntale a la ley", "🤖 Agente ReAct",
                                        "📊 Modelos y datos", "🧭 Sesgo y marco legal"])

# ----------------------------------------------------------------- TAB 1: analizar queja
with tab1:
    st.subheader("Escriba su queja como se la contaría a un amigo")
    ejemplo = st.selectbox("O elija un ejemplo:", ["—"] + EJEMPLOS)
    texto = st.text_area("Queja", value="" if ejemplo == "—" else ejemplo, height=110,
                         placeholder="Ej.: Compré una lavadora y a las dos semanas dejó de centrifugar…")
    if st.button("Analizar queja", type="primary", disabled=len(texto.strip()) < 15):
        proba_lr = LR.predict_proba([texto])[0]
        proba_mlp = MLP.predict_proba([texto])[0]
        clases = LR.classes_
        i = int(np.argmax(proba_lr))
        categoria, confianza = clases[i], float(proba_lr[i])
        prioridad, motivos = calcular_prioridad(texto, categoria)
        cluster = asignar_cluster(R["kmeans"], texto)

        c1, c2, c3 = st.columns(3)
        c1.metric("Categoría", NOMBRE_CATEGORIA[categoria])
        c2.metric("Confianza del modelo", f"{confianza:.0%}")
        c3.metric("Prioridad", prioridad)
        if confianza < UMBRAL_REVISION:
            st.warning(f"Confianza menor a {UMBRAL_REVISION:.0%}: el sistema **no decide solo** y envía "
                       "la queja a **revisión humana** (mitigación de sesgo).")
        st.caption("Motivos de la prioridad: " + "; ".join(motivos))

        g1, g2 = st.columns([3, 2])
        with g1:
            st.markdown("**Probabilidad por categoría**")
            tabla = pd.DataFrame({"Regresión Logística": proba_lr,
                                  "Red neuronal MLP": pd.Series(proba_mlp, index=MLP.classes_).reindex(clases).values},
                                 index=[NOMBRE_CATEGORIA[c] for c in clases])
            st.bar_chart(tabla, horizontal=True, stack=False, height=260)
        with g2:
            st.markdown(f"**Segmento K-Means: grupo {cluster}**")
            st.write("Palabras típicas de las quejas de este grupo:")
            st.write(", ".join(f"`{t}`" for t in R["kmeans"]["terminos"][cluster][:6]))

        st.divider()
        st.subheader("¿Qué dice la ley sobre mi caso?")
        with st.spinner("Buscando en la Ley 1480 y redactando la orientación…"):
            res = rag.responder(f"¿Qué derechos tengo y qué puedo hacer en este caso? {texto}", INDICE, CLIENTE,
                                contexto_extra=f"Categoría detectada: {NOMBRE_CATEGORIA[categoria]}")
        st.markdown(res["respuesta"])
        st.caption(f"Modo: {res['modo']}")
        with st.expander("Ver artículos consultados (fuentes)"):
            for f in res["fuentes"]:
                st.markdown(f"**Art. {f['numero']} — {f['titulo']}**  · similitud {f['similitud']:.2f}")
                st.write(f["texto"])

# ----------------------------------------------------------------- TAB 2: chat RAG
with tab2:
    st.subheader("Pregunte lo que quiera sobre el Estatuto del Consumidor")
    st.caption("Ejemplos: ¿Cuánto dura la garantía si no me dijeron nada? · ¿Puedo devolver una compra por "
               "internet? · ¿Qué es la reversión del pago? · ¿Qué es publicidad engañosa?")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    # La caja de texto va arriba y la conversación debajo, en orden: así cada respuesta nueva
    # queda pegada a las anteriores (en una pestaña, st.chat_input no se fija al fondo de la página).
    pregunta = st.chat_input("Escriba su pregunta…")
    if pregunta:
        with st.spinner("Consultando la ley…"):
            res = rag.responder(pregunta, INDICE, CLIENTE)
        st.session_state.chat += [{"rol": "user", "texto": pregunta},
                                  {"rol": "assistant", "texto": res["respuesta"], "fuentes": res["fuentes"],
                                   "modo": res["modo"]}]
    for m in st.session_state.chat:
        with st.chat_message(m["rol"]):
            st.markdown(m["texto"])
            if m.get("fuentes"):
                st.caption("Fuentes: " + ", ".join(f"Art. {f['numero']}" for f in m["fuentes"])
                           + (f" · {m['modo']}" if m.get("modo") else ""))
    if st.session_state.chat and st.button("Borrar conversación", key="borrar_chat"):
        st.session_state.chat = []
        st.rerun()

# ----------------------------------------------------------------- TAB 5: agente ReAct
with tab5:
    st.subheader("Agente autónomo (patrón ReAct): piensa, usa herramientas y observa")
    st.caption("Herramientas: `clasificar_queja` (modelo de ML) · `buscar_en_ley` (recuperación del RAG) · "
               "`calcular_fecha_limite` (plazos legales en días hábiles, con festivos de Colombia). "
               f"Memoria: últimos {agente.VENTANA_MEMORIA} turnos. Máximo {agente.MAX_PASOS} pasos.")
    st.caption("Pruebe: *Compré unos tenis por internet hace dos días y ya no los quiero, ¿hasta cuándo puedo devolverlos?*")
    herramientas = agente.crear_herramientas(INDICE, LR, NOMBRE_CATEGORIA, calcular_prioridad)
    llm_respaldo = agente.crear_llm_respaldo(LR, NOMBRE_CATEGORIA)
    if "memoria_agente" not in st.session_state:
        st.session_state.memoria_agente = []

    def mostrar_traza(traza):
        with st.expander(f"Ver razonamiento del agente ({len(traza)} pasos)"):
            for i, p in enumerate(traza, 1):
                st.markdown(f"**Paso {i} · Pensamiento:** {p['pensamiento']}")
                if p["accion"]:
                    st.markdown(f"**Acción:** `{p['accion']}`")
                    st.text(f"Observación: {p['observacion'][:700]}")

    consulta = st.chat_input("Cuéntele su caso al agente…", key="chat_agente")
    if consulta:
        with st.spinner("El agente está razonando…"):
            motor = "Gemini"
            try:
                if CLIENTE is None:
                    raise RuntimeError("sin clave")
                res = agente.ejecutar_agente(consulta, agente.crear_llm_gemini(CLIENTE, rag.MODELOS_GENERACION),
                                             herramientas, st.session_state.memoria_agente)
            except Exception:
                motor = "planificador de respaldo (sin LLM)"
                res = agente.ejecutar_agente(consulta, llm_respaldo, herramientas, st.session_state.memoria_agente)
        st.session_state.memoria_agente.append({"pregunta": consulta, "respuesta": res["respuesta"],
                                                "traza": res["traza"], "motor": motor})
    for t in st.session_state.memoria_agente:          # conversación completa, en orden
        with st.chat_message("user"):
            st.markdown(t["pregunta"])
        with st.chat_message("assistant"):
            st.markdown(t["respuesta"])
            if t.get("motor"):
                st.caption(f"Razonamiento: {t['motor']}")
            mostrar_traza(t["traza"])
    if st.session_state.memoria_agente and st.button("Borrar memoria del agente"):
        st.session_state.memoria_agente = []
        st.rerun()

# ----------------------------------------------------------------- TAB 3: modelos y datos
with tab3:
    rep = R["reporte_datos"]
    st.subheader("1. Datos y limpieza (sin fuga de datos)")
    c = st.columns(5)
    c[0].metric("Quejas crudas", rep["filas_iniciales"])
    c[1].metric("Duplicados eliminados", rep["duplicados"])
    c[2].metric("Textos vacíos eliminados", rep["textos_vacios"])
    c[3].metric("Entrenamiento", rep["n_train"])
    c[4].metric("Prueba", rep["n_test"])
    st.caption(f"Imputación aprendida solo con train: mediana del monto = ${rep['mediana_monto']:,.0f} · "
               f"moda de ciudad = {rep['moda_ciudad']}".replace(",", "."))

    st.subheader("2. Clasificación supervisada")
    guard = metricas_guardadas().get("modelos", {})
    filas = []
    for nombre, v in R["resultados"].items():
        cv = guard.get(nombre, {}).get("f1_cv")
        filas.append({"Modelo": nombre, "Accuracy (test)": round(v["accuracy"], 3),
                      "F1 macro (test)": round(v["f1_macro"], 3),
                      "F1 macro CV-5 (train)": f"{cv[0]:.3f} ± {cv[1]:.3f}" if cv else "ver reports/"})
    st.dataframe(pd.DataFrame(filas).set_index("Modelo"))
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Matriz de confusión — Regresión Logística (test)**")
        mat = pd.DataFrame(R["resultados"]["Regresión Logística"]["matriz"],
                           index=[f"real: {c}" for c in CATEGORIAS], columns=CATEGORIAS)
        st.dataframe(mat.style.background_gradient(cmap="Blues"))
    with col2:
        st.markdown("**Red neuronal MLP: pérdida de entrenamiento y exactitud de validación**")
        h = R["resultados"]["Red neuronal MLP"]
        st.line_chart(pd.DataFrame({"pérdida (train)": h["curva_perdida"],
                                    "exactitud (validación)": h["curva_val"]}), height=230)
        st.caption("Early stopping: el entrenamiento se detiene cuando la exactitud de validación deja de mejorar.")

    st.subheader("3. Agrupamiento no supervisado (K-Means)")
    km = R["kmeans"]
    k1, k2 = st.columns([2, 3])
    with k1:
        st.dataframe(pd.DataFrame(km["tabla_k"]).set_index("k").round(3))
        st.caption(f"k = {km['k']}: igual al número de categorías del negocio. La silueta crece con k porque "
                   "las quejas forman muchos micro-grupos, así que no se usó como único criterio.")
    with k2:
        cruce = pd.crosstab(pd.Series(km["etiquetas"], name="grupo"),
                            R["train"]["categoria"].reset_index(drop=True))
        st.dataframe(cruce)
        st.caption("Cruce grupos K-Means vs. categorías reales (el modelo no vio las etiquetas).")

# ----------------------------------------------------------------- TAB 4: sesgo y marco legal
with tab4:
    st.subheader("Análisis de sesgo: ¿el modelo entiende igual a todos los colombianos?")
    st.write("Los datos de entrenamiento tienen mayoría de quejas en lenguaje **formal** o **rolo**; las "
             "quejas en registro **costeño**, **paisa** o **abreviado** están subrepresentadas. Además se evaluó "
             "un conjunto de **36 quejas coloquiales escritas a mano** que no siguen las plantillas del dataset.")
    s = R["sesgo"].copy()
    st.dataframe(s.style.format({"accuracy": "{:.1%}", "confianza_media": "{:.1%}", "pct_a_revision_humana": "{:.1%}",
                                 "accuracy_casos_automaticos": "{:.1%}", "accuracy_con_aumento_datos": "{:.1%}"}))
    st.markdown(f"""
- **Hallazgo:** la exactitud cae del ~96 % (test) a ~86 % en quejas coloquiales: el modelo favorece a quien escribe "formal".
- **Mitigación A — aumento de datos con regionalismos:** no mejoró (columna *accuracy_con_aumento_datos*); un diccionario no captura la variedad real del habla.
- **Mitigación B — humano en el circuito:** con confianza < {UMBRAL_REVISION:.0%} la queja pasa a revisión humana. En el conjunto coloquial se atrapan **todos** los errores, y en el test normal solo ~1 % de las quejas requiere revisión.
- **Siguiente paso:** recolectar quejas reales de distintas regiones (con consentimiento y anonimizadas).
""")
    st.subheader("Marco legal y ético")
    st.markdown("""
- **Ley 1480 de 2011 (Estatuto del Consumidor):** fuente única del RAG; las respuestas citan el artículo usado.
- **Ley 1581 de 2012 (protección de datos personales):** la app **no almacena** las quejas escritas y el dataset es sintético. Como el texto se envía a la API de Gemini, se advierte al usuario que no incluya datos personales (minimización de datos).
- **CONPES 4144 de 2025 (Política Nacional de IA):** ética, gobernanza y mitigación de riesgos como ejes; este proyecto aplica transparencia (fuentes visibles) y supervisión humana.
- **Proyecto de Ley 025 de 2026 Cámara (regulación de la IA):** en trámite; Colombia aún no tiene una ley específica de IA aprobada. Este sistema sería de riesgo limitado: exige **transparencia** (el usuario sabe que habla con una IA) y **no** toma decisiones con efectos legales.
- **Limitaciones:** datos sintéticos; el LLM puede equivocarse aunque se le restrinja al contexto; no reemplaza a la SIC ni a un abogado.
""")
