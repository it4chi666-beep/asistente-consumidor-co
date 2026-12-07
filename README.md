# ⚖️ Asistente del Consumidor Colombiano

**Clasificación de quejas de consumo con Machine Learning + asistente RAG sobre la Ley 1480 de 2011 (Estatuto del Consumidor).**

Proyecto Integrador de Aula · Inteligencia Artificial 1 · Institución Universitaria de Colombia
**Autor:** Edwin Jordy Camargo Ramírez (Ingeniería de Software) · **Docente:** Amaury Giovanni Méndez Aguirre

🔗 **App en línea:** https://asistente-consumidor-co-ecdluhocp5x6gtbsucunhe.streamlit.app
🎥 **Video de sustentación:** `[PEGAR AQUÍ EL ENLACE, si aplica]`

---

## 1. Problema e impacto

Cada año miles de consumidores colombianos tienen problemas con garantías, cobros que no reconocen, compras por internet que no llegan o publicidad que no se cumple. La mayoría **no conoce sus derechos** ni sabe qué artículo de la ley lo protege, y las entidades que reciben las quejas deben **clasificarlas y priorizarlas** a mano.

Este proyecto ofrece una aplicación web que:

1. **Clasifica** la queja escrita en lenguaje natural en una de 6 categorías del Estatuto del Consumidor.
2. **Prioriza** el caso con reglas transparentes (riesgo para la salud, menores, montos altos).
3. **Agrupa** quejas similares con aprendizaje no supervisado (K-Means).
4. **Orienta** al consumidor con un asistente **RAG** que responde **citando el artículo** de la Ley 1480 de 2011 de donde sale cada afirmación.
5. **Razona con un agente autónomo ReAct** que decide qué herramientas usar (clasificar la queja, buscar en la ley, calcular el plazo legal en días hábiles) y muestra su ciclo Pensamiento → Acción → Observación.
6. **Envía a revisión humana** las quejas en las que el modelo tiene poca confianza (mitigación de sesgo).

| Categoría | Ejemplo |
|---|---|
| Garantía | "El celular dejó de funcionar a los 20 días y no me lo reparan" |
| Derecho de retracto | "Compré por internet, no lo he abierto y no me aceptan la devolución" |
| Publicidad engañosa | "Anunciaban 40 % de descuento y me cobraron el precio completo" |
| Cobros indebidos / reversión del pago | "Me aparece un cobro que no autoricé" |
| Incumplimiento en la entrega | "Pagué hace un mes y no me han entregado" |
| Seguridad del producto | "El cargador explotó y mi hijo se quemó" |

## 2. Arquitectura

```mermaid
flowchart LR
    U[Usuario escribe su queja] --> A[App web Streamlit]
    A --> C[Clasificador<br/>TF-IDF palabras + caracteres]
    C --> LR[Regresión Logística]
    C --> MLP[Red neuronal MLP]
    LR --> P{Confianza ≥ 0,6?}
    P -- Sí --> R1[Categoría + prioridad]
    P -- No --> H[Revisión humana]
    A --> K[K-Means<br/>TF-IDF → SVD → grupos]
    A --> Q[Pregunta / queja]
    Q --> E[Embeddings Gemini<br/>respaldo: TF-IDF]
    E --> V[(Índice vectorial<br/>Ley 1480 por artículos)]
    V -->|Top-4 artículos| G[Gemini genera respuesta<br/>citando artículos]
    G --> A
    A --> AG[Agente ReAct<br/>Pensamiento → Acción → Observación]
    AG -->|clasificar_queja| LR
    AG -->|buscar_en_ley| V
    AG -->|calcular_fecha_limite| F[Plazos legales<br/>días hábiles + festivos]
    AG -.memoria 3 turnos.-> AG
```

| Componente | Técnica | Archivo |
|---|---|---|
| Datos | Dataset sintético de 3 340 quejas con ruido controlado | `src/generar_datos.py` |
| Limpieza | Duplicados, textos vacíos, ciudades; imputación mediana/moda **solo con train** | `src/modelos.py` |
| Supervisado | TF-IDF (1-2 gramas de palabras + 3-5 gramas de caracteres) + Regresión Logística | `src/modelos.py` |
| Deep Learning | Red neuronal MLP (128 neuronas ReLU, Softmax, regularización L2, *early stopping*) | `src/modelos.py` |
| No supervisado | K-Means sobre TF-IDF reducido con SVD (análisis semántico latente) | `src/modelos.py` |
| RAG | Fragmentación por artículos → embeddings → similitud coseno → Gemini | `src/rag.py` |
| Agente autónomo | Patrón ReAct con 3 herramientas, memoria de ventana (3 turnos), máximo 5 pasos y planificador de respaldo sin LLM | `src/agente.py` |
| Interfaz | Streamlit (5 pestañas) | `app.py` |

## 3. Datos

- **`data/raw/quejas_consumidores_raw.csv`**: 3 340 quejas **sintéticas** (no contienen datos de personas reales), escritas en 5 registros de lenguaje: formal, rolo, costeño, paisa y abreviado (tipo chat). Incluye ruido intencional: 140 duplicados, 25 textos vacíos, errores de digitación, ciudades mal escritas, valores faltantes y 4 % de etiquetas erróneas.
- **`data/raw/quejas_estres_regional.csv`**: 36 quejas coloquiales **escritas a mano** que no siguen las plantillas del dataset. Se usan solo para evaluar el sesgo.
- **`data/processed/quejas_limpias.csv`**: datos depurados (3 175 quejas).
- **`data/processed/ley_1480_articulos.json`**: texto de la Ley 1480 de 2011 dividido en **82 artículos vigentes** (133 fragmentos al indexar). Se generó con `src/preparar_ley.py` a partir del PDF del normograma de la Cancillería ([enlace](https://www.cancilleria.gov.co/sites/default/files/Normograma/docs/pdf/ley_1480_2011.pdf)): se conserva solo el texto legal vigente, se eliminan las anotaciones editoriales (notas de vigencia, jurisprudencia, textos derogados) y se excluyen los artículos 66 (inexequible) y 80 (derogado). El PDF no se incluye en el repositorio.

### Evaluación del recuperador (RAG)
Con 11 preguntas de prueba y el índice TF-IDF de respaldo (con expansión de consulta: un diccionario que traduce expresiones cotidianas como "¿cuánto dura?" al vocabulario de la ley, "término"), el artículo esperado aparece entre los 4 primeros en **10 de 11** casos (p. ej., "¿cuánto dura la garantía?" → Art. 8; "compré por internet y quiero devolverlo" → Art. 47; "cobro fraudulento con tarjeta" → Art. 51). Con los embeddings de Gemini la búsqueda es semántica y no depende de que coincidan las palabras.

### Pipeline sin fuga de datos (*data leakage*)
1. Operaciones fila a fila **antes** de dividir: eliminar duplicados (evita que la misma queja quede en train y test), eliminar textos vacíos y normalizar ciudades.
2. División **estratificada 80/20** por categoría.
3. Todo lo que **aprende** de los datos (mediana, moda, vocabulario TF-IDF, pesos de los modelos, centroides) se ajusta **solo con train** y se aplica al test.

## 4. Resultados

| Modelo | Accuracy (test) | F1 macro (test) | F1 macro CV-5 (train) |
|---|---|---|---|
| Regresión Logística | 0,959 | 0,959 | 0,957 ± 0,009 |
| Red neuronal MLP | 0,961 | 0,960 | 0,957 ± 0,009 |

- Ambos modelos tienen un desempeño equivalente (la diferencia está dentro de la desviación de la validación cruzada). La app usa la **Regresión Logística** como modelo principal porque es más interpretable y sus probabilidades permiten aplicar el umbral de revisión humana; la red neuronal se muestra como comparación.
- La red MLP usa **early stopping**: se detiene cuando la exactitud de validación deja de mejorar (≈ 7 épocas).
- Los n-gramas de **caracteres** hacen al modelo tolerante a errores de digitación y abreviaturas ("kiero", "xq", "comrpé").
- **K-Means (k = 6)** encuentra grupos interpretables sin ver las etiquetas: cobros y reversión del pago; pedidos no entregados; garantía y reparación; fallas de fábrica y servicio técnico; publicidad y precios. La silueta crece casi siempre con k porque las quejas forman micro-grupos, por eso se fijó k igual al número de categorías.

<p align="center">
<img src="reports/figuras/matriz_confusion.png" width="48%"> <img src="reports/figuras/curva_mlp.png" width="48%">
</p>

### Agente ReAct
El LLM (Gemini) solo **razona y decide**; el código **ejecuta** la herramienta y le devuelve el resultado como *Observación*. La generación se corta en la palabra `Observación:` para que el modelo no pueda inventar resultados.

| Herramienta | Qué hace | Base |
|---|---|---|
| `clasificar_queja[texto]` | Categoría, confianza y prioridad | Regresión Logística del proyecto |
| `buscar_en_ley[consulta]` | Los 3 artículos más relevantes | Índice vectorial del RAG |
| `calcular_fecha_limite[tipo; fecha]` | Vencimiento del retracto (Art. 47), de la reversión del pago (Art. 51) o de la garantía legal (Art. 8) | Días hábiles con festivos de Colombia (Ley 51 de 1983) |

Ejemplo de traza: *"Compré unos tenis por internet y ya no los quiero"* → `clasificar_queja` (retracto, 96 %) → `buscar_en_ley` (Art. 47) → `calcular_fecha_limite[retracto; 2026-12-06]` (vence el 2026-12-14, salta el festivo del 8 de diciembre) → respuesta final citando el Art. 47.

## 5. Análisis de sesgo

**Pregunta:** ¿el modelo entiende igual a quien escribe formal que a quien escribe con regionalismos?

| Conjunto | n | Exactitud | A revisión humana | Exactitud de casos automáticos | Errores atrapados |
|---|---|---|---|---|---|
| Test · formal | 254 | 95,7 % | 1,6 % | 96,0 % | 1/11 |
| Test · rolo | 201 | 96,0 % | 0,5 % | 96,5 % | 1/8 |
| Test · costeño | 75 | 93,3 % | 2,7 % | 94,5 % | 1/5 |
| Test · paisa | 54 | 98,1 % | 0,0 % | 98,1 % | 0/1 |
| Test · abreviado | 51 | 98,0 % | 2,0 % | 98,0 % | 0/1 |
| **Estrés · quejas coloquiales escritas a mano** | 36 | **86,1 %** | 38,9 % | **100 %** | **5/5** |

<p align="center"><img src="reports/figuras/sesgo.png" width="70%"></p>

- **Hallazgo:** con quejas reales y coloquiales que no se parecen a los datos de entrenamiento, la exactitud cae 10 puntos (de ~96 % a ~86 %). El sistema favorece a quien escribe de forma estándar.
- **Mitigación A: aumento de datos** con un diccionario de regionalismos (sobremuestreo de registros minoritarios y copias con jerga). **No mejoró** (83,3 % en el conjunto de estrés): un diccionario no captura la variedad real del habla.
- **Mitigación B: humano en el circuito.** Si la confianza del modelo es menor a 0,6, la queja no se clasifica automáticamente y pasa a revisión humana. En el conjunto coloquial esto atrapa **los 5 errores**; en el test normal solo el 1,3 % de las quejas requiere revisión.
- **Recomendación:** antes de un uso real, entrenar con quejas reales de distintas regiones, con consentimiento y anonimizadas.

## 6. Marco legal y ético

- **Ley 1480 de 2011 (Estatuto del Consumidor):** única fuente del RAG; cada respuesta muestra los artículos consultados.
- **Ley 1581 de 2012 (protección de datos personales):** la app **no guarda** las quejas que escriben los usuarios y el dataset es sintético. Como el texto se envía a la API de Google Gemini para generar la respuesta, la app advierte que no se escriban nombres, cédulas, teléfonos ni datos bancarios (principio de minimización). La clave de la API se maneja como *secret* y no está en el repositorio.
- **CONPES 4144 de 2025 (Política Nacional de Inteligencia Artificial):** el proyecto aplica sus principios de ética, transparencia y mitigación de riesgos.
- **Regulación de la IA en Colombia:** a diciembre de 2026 no hay una ley específica de IA aprobada. El Proyecto de Ley 025 de 2026 Cámara ("por medio de la cual se regula la inteligencia artificial en Colombia para garantizar su desarrollo ético y responsable") tuvo ponencia positiva para primer debate en septiembre de 2026 (Gaceta del Congreso 1445 de 2026). Bajo un enfoque basado en riesgos, este sistema sería de **riesgo limitado**: debe ser transparente (el usuario sabe que interactúa con una IA y ve las fuentes) y **no toma decisiones con efectos legales**; la decisión final es de la persona o de la autoridad.
- **Limitaciones:** datos sintéticos; el modelo de lenguaje puede equivocarse aunque se le restrinja al contexto recuperado; la herramienta **no es asesoría legal** y no reemplaza a la Superintendencia de Industria y Comercio (SIC).

## 7. Cómo ejecutar

### Local
```bash
git clone https://github.com/it4chi666-beep/asistente-consumidor-co.git
cd asistente-consumidor-co
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py                  # opcional: regenera datos depurados, métricas y figuras
# opcional: regenerar el corpus de la ley (requiere pdftotext/poppler y el PDF en data/raw/)
python src/preparar_ley.py
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # y pegue su clave de Gemini
streamlit run app.py
```
Sin clave de Gemini la app funciona igual: el índice usa TF-IDF y el asistente responde en modo extractivo (muestra los artículos recuperados).

### Despliegue en Streamlit Community Cloud
1. Suba este repositorio a GitHub (público).
2. En [share.streamlit.io](https://share.streamlit.io) → **Create app** → elija el repositorio, rama `main` y archivo `app.py`.
3. En **Advanced settings**: Python **3.12** y en *Secrets* pegue `GEMINI_API_KEY = "su-clave"`.
4. **Deploy**. La primera carga entrena los modelos (≈ 10 s).

## 8. Estructura del repositorio
```
├── app.py                         # Aplicación Streamlit
├── train.py                       # Entrenamiento, métricas y figuras
├── requirements.txt
├── src/
│   ├── generar_datos.py           # Dataset sintético y conjunto de estrés
│   ├── modelos.py                 # Limpieza, modelos, K-Means, sesgo, prioridad
│   ├── preparar_ley.py            # Convierte el texto oficial de la ley en artículos (JSON)
│   └── rag.py                     # Índice vectorial y generación con Gemini
├── data/
│   ├── raw/                       # Datos crudos (sintéticos) y conjunto de estrés
│   └── processed/                 # Datos depurados y corpus de la ley
├── reports/
│   ├── metricas.json
│   └── figuras/
└── .streamlit/                    # Tema y plantilla de secrets
```

## 9. Referencias
- Congreso de la República de Colombia. (2011). *Ley 1480 de 2011, por medio de la cual se expide el Estatuto del Consumidor*. Diario Oficial 48.220.
- Congreso de la República de Colombia. (2012). *Ley Estatutaria 1581 de 2012, por la cual se dictan disposiciones generales para la protección de datos personales*.
- Departamento Nacional de Planeación. (2025). *Documento CONPES 4144: Política Nacional de Inteligencia Artificial*.
- Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems, 33*, 9459–9474.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
