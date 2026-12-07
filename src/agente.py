"""
Agente autónomo con el patrón ReAct (Reason + Act) — Asistente del Consumidor.

Ciclo:  Pensamiento -> Acción (herramienta[argumento]) -> Observación -> ... -> Respuesta final
- El LLM (Gemini) solo RAZONA y DECIDE qué herramienta usar; el código EJECUTA la herramienta
  y le devuelve el resultado como Observación (el modelo no puede inventar observaciones porque
  la generación se corta en "Observación:").
- Memoria conversacional de ventana: se envían los últimos N turnos del chat.
- Límite de pasos para evitar ciclos infinitos.

Herramientas:
  clasificar_queja[texto]          -> categoría, confianza y prioridad (modelo de ML del proyecto)
  buscar_en_ley[consulta]          -> artículos de la Ley 1480 más relevantes (recuperación del RAG)
  calcular_fecha_limite[tipo; fecha] -> plazo legal (retracto, reversión del pago, garantía)
"""
import re
from datetime import date, datetime, timedelta

MAX_PASOS = 5
VENTANA_MEMORIA = 3   # turnos anteriores (pregunta + respuesta) que recuerda el agente

PLAZOS = {  # tipo -> (cantidad, unidad, artículo, descripción)
    "retracto": (5, "habiles", 47, "plazo máximo para ejercer el derecho de retracto, desde la entrega del bien"),
    "reversion": (5, "habiles", 51, "plazo para solicitar la reversión del pago, desde que se tuvo noticia de la "
                                    "operación fraudulenta o no solicitada o desde que debió recibirse el producto"),
    "garantia": (365, "calendario", 8, "garantía legal de un año para productos nuevos cuando no se indicó otro "
                                       "término, desde la entrega del producto"),
}

PROMPT_AGENTE = """Eres un agente de orientación al consumidor en Colombia que sigue el patrón ReAct.
Tienes estas herramientas:
- clasificar_queja[texto]: clasifica la queja del usuario (categoría, confianza y prioridad).
- buscar_en_ley[consulta]: busca los artículos de la Ley 1480 de 2011 más relacionados con la consulta.
- calcular_fecha_limite[tipo; fecha]: calcula un plazo legal. tipo = retracto | reversion | garantia;
  fecha = AAAA-MM-DD (fecha de entrega o de la operación). Si el usuario no dio la fecha, usa la de hoy: {hoy}.

Responde SIEMPRE con este formato, un paso a la vez:
Pensamiento: <razonas qué necesitas saber>
Acción: <herramienta>[<argumento>]

Después de cada Acción recibirás una línea "Observación:" con el resultado. Repite el ciclo las veces
necesarias (máximo {max_pasos}). Cuando tengas información suficiente escribe:
Pensamiento: <conclusión>
Respuesta final: <respuesta breve en español, citando (Ley 1480, Art. N)>

Reglas: usa buscar_en_ley antes de afirmar cualquier derecho; no inventes artículos, plazos ni cifras;
no es asesoría legal (recomienda la SIC si el caso lo amerita).

{memoria}Pregunta del usuario: {pregunta}
"""

RE_ACCION = re.compile(r"Acci[oó]n\s*:\s*([a-z_]+)\s*\[(.*?)\]\s*$", re.S | re.M | re.I)
RE_FINAL = re.compile(r"Respuesta final\s*:\s*(.*)", re.S | re.I)
RE_PENSAMIENTO = re.compile(r"Pensamiento\s*:\s*(.*?)(?=\n\s*(Acci[oó]n|Respuesta final)\s*:|\Z)", re.S | re.I)


# ----------------------------------------------------------------- herramientas
def _pascua(anio):
    """Domingo de Pascua (algoritmo de Meeus/Jones/Butcher, calendario gregoriano)."""
    a, b, c = anio % 19, anio // 100, anio % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    j, k = c // 4, c % 4
    m = (a + 11 * h) // 319
    r = (2 * e + 2 * j - k - h + m + 32) % 7
    n = (h - m + r + 90) // 25
    return date(anio, n, (h - m + r + n + 19) % 32)


def festivos_colombia(anio):
    """Festivos nacionales de Colombia (Ley 51 de 1983, 'Ley Emiliani')."""
    lunes = lambda d: d + timedelta(days=(7 - d.weekday()) % 7)      # traslada al lunes siguiente
    fijos = {date(anio, 1, 1), date(anio, 5, 1), date(anio, 7, 20), date(anio, 8, 7),
             date(anio, 12, 8), date(anio, 12, 25)}
    trasladables = {lunes(date(anio, m, d)) for m, d in
                    [(1, 6), (3, 19), (6, 29), (8, 15), (10, 12), (11, 1), (11, 11)]}
    p = _pascua(anio)
    semana_santa = {p - timedelta(days=3), p - timedelta(days=2)}            # jueves y viernes santo
    moviles = {p + timedelta(days=43), p + timedelta(days=64), p + timedelta(days=71)}  # Ascensión, Corpus, S. Corazón
    return fijos | trasladables | semana_santa | moviles


def sumar_dias_habiles(inicio, dias):
    """Suma días hábiles: excluye sábados, domingos y festivos de Colombia."""
    d, n = inicio, 0
    while n < dias:
        d += timedelta(days=1)
        if d.weekday() < 5 and d not in festivos_colombia(d.year):
            n += 1
    return d


def calcular_fecha_limite(argumento, hoy=None):
    hoy = hoy or date.today()
    partes = [p.strip() for p in re.split(r"[;,]", argumento) if p.strip()]
    tipo = partes[0].lower() if partes else ""
    tipo = {"reversión": "reversion", "reversion del pago": "reversion", "garantía": "garantia"}.get(tipo, tipo)
    if tipo not in PLAZOS:
        return f"Tipo de plazo no reconocido: '{tipo}'. Use retracto, reversion o garantia."
    try:
        inicio = datetime.strptime(partes[1], "%Y-%m-%d").date() if len(partes) > 1 else hoy
    except ValueError:
        return f"Fecha inválida: '{partes[1]}'. Use el formato AAAA-MM-DD."
    cant, unidad, art, desc = PLAZOS[tipo]
    fin = sumar_dias_habiles(inicio, cant) if unidad == "habiles" else inicio + timedelta(days=cant)
    estado = "VENCIDO" if fin < hoy else f"vigente, quedan {(fin - hoy).days} días calendario"
    nota = " (se excluyen fines de semana y festivos de Colombia)" if unidad == "habiles" else ""
    return (f"{desc.capitalize()}: {cant} días {'hábiles' if unidad == 'habiles' else 'calendario'} "
            f"(Ley 1480, Art. {art}). Desde {inicio.isoformat()} vence el {fin.isoformat()}{nota}. "
            f"Estado a {hoy.isoformat()}: {estado}.")


def crear_herramientas(indice, clasificador, nombres_categoria, fn_prioridad, hoy=None):
    def clasificar_queja(texto):
        proba = clasificador.predict_proba([texto])[0]
        i = proba.argmax()
        cat = clasificador.classes_[i]
        prioridad, motivos = fn_prioridad(texto, cat)
        return (f"Categoría: {nombres_categoria[cat]} (confianza {proba[i]:.0%}). "
                f"Prioridad: {prioridad} ({'; '.join(motivos)}).")

    def buscar_en_ley(consulta):
        res = indice.buscar(consulta, k=3)
        return "\n".join(f"[Art. {f['numero']} — {f['titulo']}] {f['texto'][:600]}" for f in res)

    return {"clasificar_queja": clasificar_queja, "buscar_en_ley": buscar_en_ley,
            "calcular_fecha_limite": lambda a: calcular_fecha_limite(a, hoy)}


# ----------------------------------------------------------------- ciclo ReAct
def formatear_memoria(historial):
    turnos = historial[-VENTANA_MEMORIA:]
    if not turnos:
        return ""
    lineas = "\n".join(f"Usuario: {t['pregunta']}\nAgente: {t['respuesta']}" for t in turnos)
    return f"Conversación previa (memoria):\n{lineas}\n\n"


def ejecutar_agente(pregunta, llm, herramientas, historial=(), hoy=None):
    """llm: función (prompt) -> texto, que detiene la generación en 'Observación:'.
    Devuelve dict con la respuesta final y la traza de pasos (pensamiento, acción, observación)."""
    hoy = hoy or date.today()
    prompt = PROMPT_AGENTE.format(hoy=hoy.isoformat(), max_pasos=MAX_PASOS,
                                  memoria=formatear_memoria(list(historial)), pregunta=pregunta)
    traza = []
    for _ in range(MAX_PASOS):
        salida = llm(prompt).split("Observación:")[0].strip()
        pens = RE_PENSAMIENTO.search(salida)
        pensamiento = pens.group(1).strip() if pens else ""
        final = RE_FINAL.search(salida)
        if final:
            traza.append({"pensamiento": pensamiento, "accion": None, "observacion": None})
            return {"respuesta": final.group(1).strip(), "traza": traza, "terminado": True}
        accion = RE_ACCION.search(salida)
        if not accion:
            observacion = ("Formato inválido. Responde con 'Acción: herramienta[argumento]' "
                           "o con 'Respuesta final: ...'.")
            nombre, argumento = None, None
        else:
            nombre, argumento = accion.group(1).strip(), accion.group(2).strip()
            if nombre in herramientas:
                try:
                    observacion = herramientas[nombre](argumento)
                except Exception as e:              # la herramienta falló: el agente lo observa y se adapta
                    observacion = f"Error al ejecutar {nombre}: {e}"
            else:
                observacion = f"La herramienta '{nombre}' no existe. Opciones: {', '.join(herramientas)}."
        traza.append({"pensamiento": pensamiento,
                      "accion": f"{nombre}[{argumento}]" if nombre else salida[:200],
                      "observacion": observacion})
        prompt += f"{salida}\nObservación: {observacion}\n"
    return {"respuesta": "No logré completar el análisis en el número máximo de pasos. "
                         "Intente reformular la pregunta.", "traza": traza, "terminado": False}


def crear_llm_gemini(cliente, modelos):
    """Envuelve Gemini como función prompt -> texto, cortando la generación en 'Observación:'."""
    from google.genai import types

    def llm(prompt):
        ultimo = None
        for modelo in list(modelos):
            try:
                r = cliente.models.generate_content(
                    model=modelo, contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.1, stop_sequences=["Observación:"]))
                if modelos and modelos[0] != modelo:      # el que respondió queda de primero
                    modelos.remove(modelo)
                    modelos.insert(0, modelo)
                return r.text or ""
            except Exception as e:
                ultimo = e
        raise RuntimeError(f"Gemini no respondió: {ultimo}")
    return llm


def crear_llm_respaldo(clasificador, nombres_categoria, hoy=None):
    """Planificador de RESPALDO sin LLM (si no hay clave de Gemini o falla el servicio).
    Sigue el mismo protocolo ReAct con reglas fijas: clasificar -> buscar -> (calcular plazo) -> responder."""
    hoy = hoy or date.today()
    tipo_plazo = {"retracto": "retracto", "cobros_indebidos": "reversion", "incumplimiento_entrega": "reversion",
                  "garantia": "garantia"}

    def llm(prompt):
        pregunta = prompt.rsplit("Pregunta del usuario:", 1)[1].split("\n")[0].strip()
        trabajo = prompt.rsplit("Pregunta del usuario:", 1)[1]
        pasos = trabajo.count("Observación:")
        cat = clasificador.predict([pregunta])[0]
        if pasos == 0:
            return f"Pensamiento: Primero debo entender qué tipo de problema tiene el usuario.\nAcción: clasificar_queja[{pregunta}]"
        if pasos == 1:
            return (f"Pensamiento: Es un caso de {nombres_categoria[cat]}; busco qué dice la ley.\n"
                    f"Acción: buscar_en_ley[{nombres_categoria[cat]}: {pregunta}]")
        if pasos == 2 and cat in tipo_plazo:
            return (f"Pensamiento: Este caso tiene un plazo legal; lo calculo desde hoy.\n"
                    f"Acción: calcular_fecha_limite[{tipo_plazo[cat]}; {hoy.isoformat()}]")
        arts = re.findall(r"\[Art\. (\d+) — ([^\]]+)\]", trabajo)
        plazo = re.findall(r"Observación: ([^\n]*vence el[^\n]*)", trabajo)
        texto = (f"Su caso corresponde a **{nombres_categoria[cat]}**. Los artículos más relacionados son: "
                 + ", ".join(f"Art. {n} ({t})" for n, t in arts[:3]) + " de la Ley 1480 de 2011.")
        if plazo:
            texto += f" {plazo[0]}"
        texto += " Primero presente la reclamación directamente al proveedor; si no responde, puede acudir a la SIC."
        return f"Pensamiento: Tengo información suficiente para orientar al usuario.\nRespuesta final: {texto}"
    return llm
