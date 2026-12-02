"""
Genera un dataset SINTÉTICO de quejas de consumidores en Colombia.

Cada queja tiene:
- texto: la queja escrita por el consumidor (con ruido realista)
- categoria: tipo de problema según el Estatuto del Consumidor (Ley 1480 de 2011)
- registro: forma de escribir (formal, rolo, costeño, paisa, abreviado)
- ciudad, canal_compra, monto_cop

El ruido inyectado (duplicados, textos vacíos, mayúsculas, errores de digitación,
ciudades mal escritas) permite demostrar el pipeline de limpieza.
Los registros "costeño", "paisa" y "abreviado" quedan SUBREPRESENTADOS a propósito
para poder medir y mitigar el sesgo del clasificador.

Uso:  python src/generar_datos.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "data" / "raw" / "quejas_consumidores_raw.csv"

CATEGORIAS = ["garantia", "retracto", "publicidad_enganosa",
              "cobros_indebidos", "incumplimiento_entrega", "seguridad_producto"]

PRODUCTOS = [  # (nombre, rango de precio en COP)
    ("un celular", (600_000, 3_500_000)), ("un televisor", (900_000, 4_000_000)),
    ("una nevera", (1_200_000, 3_800_000)), ("una lavadora", (1_000_000, 2_900_000)),
    ("un portátil", (1_500_000, 5_000_000)), ("unos audífonos", (60_000, 600_000)),
    ("una licuadora", (90_000, 400_000)), ("unos tenis", (120_000, 650_000)),
    ("una bicicleta", (500_000, 2_500_000)), ("un colchón", (700_000, 2_800_000)),
    ("una estufa", (400_000, 1_800_000)), ("una tablet", (500_000, 2_200_000)),
    ("una plancha para el pelo", (80_000, 350_000)), ("un juguete para mi hijo", (40_000, 300_000)),
    ("un sofá", (900_000, 3_500_000)), ("una moto eléctrica", (2_500_000, 7_000_000)),
]
VENDEDORES = ["la tienda", "el almacén", "la plataforma de compras en línea", "el vendedor",
              "la cadena de electrodomésticos", "el centro comercial", "la tienda virtual",
              "el distribuidor", "el local del barrio", "la página web"]
CIUDADES = ["Bogotá", "Medellín", "Cali", "Barranquilla", "Cartagena", "Bucaramanga",
            "Pereira", "Santa Marta", "Cúcuta", "Ibagué", "Villavicencio", "Manizales"]
CANALES = ["tienda física", "página web", "aplicación móvil", "redes sociales", "llamada telefónica"]

# --- Núcleo semántico de cada categoría: (frases de hecho, frases de reclamo) ---
NUCLEO = {
    "garantia": (
        ["compré {p} y a los {d} días dejó de funcionar",
         "{p} que compré salió defectuoso, no prende",
         "llevé {p} a garantía y me dijeron que el daño era por mal uso, pero yo lo usé normal",
         "{p} se dañó dentro del año de garantía y no me lo quieren reparar",
         "ya van tres veces que reparan {p} y sigue fallando",
         "{v} se niega a hacer efectiva la garantía de {p}",
         "{p} llegó con una falla de fábrica y en el servicio técnico no responden"],
        ["quiero que me lo cambien o me devuelvan la plata",
         "exijo la reparación gratis o el cambio del producto",
         "necesito que respondan por la garantía",
         "pido la devolución del dinero porque la falla se repite"]),
    "retracto": (
        ["compré {p} por internet hace {d2} días y ya no lo quiero",
         "pedí {p} por la aplicación y me arrepentí de la compra",
         "hice una compra en línea de {p}, no lo he usado y quiero devolverlo",
         "me ofrecieron {p} por teléfono, lo compré y al otro día me arrepentí",
         "quiero ejercer el derecho de retracto por {p} comprado a distancia",
         "compré {p} por redes sociales y quiero devolverlo sin usar"],
        ["pero {v} no me acepta la devolución",
         "y me dicen que no hay devoluciones",
         "y no me quieren reembolsar el dinero",
         "pido que me devuelvan el pago completo"]),
    "publicidad_enganosa": (
        ["{v} anunciaba {p} con {pct}% de descuento y en la caja me cobraron el precio completo",
         "la publicidad decía que {p} incluía accesorios y llegó sin nada",
         "la promoción de {p} decía dos por uno y no la respetaron",
         "el anuncio mostraba {p} con unas características que no tiene",
         "{p} se publicitó como original y resultó ser una imitación",
         "el precio que aparecía en la vitrina de {p} era menor al que me cobraron"],
        ["eso es publicidad engañosa",
         "quiero que respeten el precio anunciado",
         "exijo que cumplan lo que prometieron en el anuncio",
         "me sentí engañado con la oferta"]),
    "cobros_indebidos": (
        ["me aparece un cobro de {m} pesos en la tarjeta que yo no autoricé",
         "me cobraron dos veces la compra de {p}",
         "en la factura me incluyeron un seguro que nunca pedí",
         "me siguen cobrando una suscripción que ya cancelé",
         "el contrato tenía una cláusula que me obliga a pagar una multa por cancelar",
         "me descontaron {m} pesos por un servicio que no contraté",
         "pagué {p} con tarjeta, fue un fraude y quiero la reversión del pago"],
        ["necesito que me devuelvan ese dinero",
         "exijo que anulen el cobro",
         "pido la reversión del pago",
         "quiero que corrijan la factura"]),
    "incumplimiento_entrega": (
        ["pagué {p} hace {d} días y todavía no me lo entregan",
         "el pedido de {p} nunca llegó y la transportadora no da razón",
         "me prometieron entregar {p} en tres días y ya pasó un mes",
         "{v} canceló mi pedido de {p} sin explicación y no devuelve la plata",
         "me entregaron un producto distinto al {p} que pedí",
         "el envío de {p} aparece como entregado pero nunca lo recibí"],
        ["quiero que me entreguen el pedido o me devuelvan el dinero",
         "exijo una fecha de entrega real",
         "pido el reembolso porque no cumplieron",
         "nadie me responde en servicio al cliente"]),
    "seguridad_producto": (
        ["{p} se recalentó y casi se incendia",
         "{p} me dio una descarga eléctrica",
         "{p} explotó mientras estaba cargando",
         "{p} tenía piezas sueltas y mi hijo se lastimó",
         "{p} soltó humo y un olor a quemado",
         "la batería de {p} se infló y es peligroso",
         "por un defecto de {p} sufrí una quemadura"],
        ["es un riesgo para la salud de mi familia",
         "exijo que retiren ese producto del mercado y respondan por los daños",
         "quiero una indemnización por el daño que me causó",
         "esto es peligroso y nadie responde"]),
}

# Vocabulario ambiguo que se mezcla entre categorías (hace el problema realista)
RUIDO_COMUN = ["y nadie me da solución", "llevo semanas llamando", "ya puse una petición y nada",
               "el servicio al cliente es pésimo", "me tienen dando vueltas",
               "necesito una respuesta pronto", "radiqué el reclamo y no contestan"]

REGISTROS = {
    # (probabilidad, prefijos, sufijos, transformador)
    "formal":    (0.42, ["Buenas tardes, me permito presentar una queja:", "Señores, por medio de la presente informo que",
                         "Respetados señores:", "Cordial saludo. Presento la siguiente reclamación:"],
                        ["Agradezco su pronta respuesta.", "Quedo atento a una solución.", "Gracias por su atención."]),
    "rolo":      (0.30, ["Hola, qué pena pero", "Buenas, les cuento que", "Uy no, qué boleta,", "Vea, sumercé,"],
                        ["Qué falta de seriedad.", "Esto es el colmo, la verdad.", "Les agradezco, pues."]),
    "costeno":   (0.10, ["Ajá, compadre,", "Eche, miren que", "Oye, mi llave,", "Qué vaina,"],
                        ["Eso es una vaina seria.", "Ajá y entonces qué.", "No joda, respondan."]),
    "paisa":     (0.10, ["Ve, qué pena con ustedes pero", "Pues vea,", "Hola pues,", "Hágame un favor,"],
                        ["Qué pereza, pues.", "Les agradezco mucho, pues.", "Qué falta de respeto, oís."]),
    "abreviado": (0.08, ["hola", "buenas", "", "ayuda"],
                        ["xfa respondan", "urge", "q hago?", "gracias"]),
}

# Expresiones regionales: el modelo las ve poco porque esos registros están subrepresentados
SUSTITUCIONES = {
    "costeno": [("dejó de funcionar", "se totió"), ("explotó", "se totió"), ("se dañó", "se jodió"),
                ("la plata", "los cuartos"), ("se recalentó", "se calentó full"), ("defectuoso", "malo malo"),
                ("todavía no me lo entregan", "no me han llevado nada"), ("me arrepentí", "ya no lo quise"),
                ("publicidad engañosa", "un tumbe"), ("no prende", "no da señal de vida"),
                ("me cobraron dos veces", "me clavaron dos cobros"), ("nunca llegó", "nunca apareció")],
    "paisa": [("dejó de funcionar", "se tiró"), ("se dañó", "se tiró"), ("la plata", "la platica"),
              ("me arrepentí", "me eché para atrás"), ("defectuoso", "malito"), ("no prende", "no arranca"),
              ("todavía no me lo entregan", "no me han mandado nada"), ("publicidad engañosa", "una tumbada"),
              ("me cobraron dos veces", "me cascaron doble cobro"), ("nunca llegó", "nunca me llegó, qué pecado"),
              ("se recalentó", "se puso hirviendo"), ("explotó", "estalló")],
}

ABREV = {"que": "q", "porque": "xq", "por favor": "xfa", "también": "tmb", "para": "pa",
         "días": "dias", "está": "esta", "más": "mas", "pesos": "$", "quiero": "kiero"}


def _digitacion(texto, rng, p=0.04):
    """Errores de digitación: intercambia letras adyacentes con probabilidad p por palabra."""
    palabras = texto.split()
    for i, w in enumerate(palabras):
        if len(w) > 4 and rng.random() < p:
            j = rng.integers(1, len(w) - 2)
            palabras[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(palabras)


def _abreviar(texto):
    t = " " + texto.lower() + " "
    for largo, corto in ABREV.items():
        t = t.replace(f" {largo} ", f" {corto} ")
    return " ".join(t.split()).replace(".", "").replace(",", "")


def generar(n=3200, seed=SEED, p_jerga=0.3, registros=None, ruido=True):
    """p_jerga: probabilidad de usar cada expresión regional. registros: limita los registros generados."""
    rng = np.random.default_rng(seed)
    nombres_reg = registros or list(REGISTROS)
    p_reg = np.array([REGISTROS[r][0] for r in nombres_reg])
    filas = []
    for _ in range(n):
        cat = rng.choice(CATEGORIAS, p=[0.26, 0.12, 0.16, 0.18, 0.18, 0.10])
        reg = rng.choice(nombres_reg, p=p_reg / p_reg.sum())
        prod, (pmin, pmax) = PRODUCTOS[rng.integers(len(PRODUCTOS))]
        monto = int(round(rng.uniform(pmin, pmax), -3))
        hechos, reclamos = NUCLEO[cat]
        hecho = rng.choice(hechos).format(
            p=prod, d=int(rng.integers(3, 120)), d2=int(rng.integers(1, 5)), v=rng.choice(VENDEDORES),
            pct=int(rng.choice([20, 30, 40, 50, 60])), m=f"{int(rng.integers(20, 900)) * 1000:,}".replace(",", "."))
        partes = [hecho]
        if rng.random() < 0.85:
            partes.append(rng.choice(reclamos).format(v=rng.choice(VENDEDORES)))
        if rng.random() < 0.45:
            partes.append(rng.choice(RUIDO_COMUN))
        _, prefijos, sufijos = REGISTROS[reg]
        if rng.random() < 0.12:   # quejas mixtas: mencionan algo típico de otra categoría
            otra = rng.choice([c for c in CATEGORIAS if c != cat])
            partes.append(rng.choice(NUCLEO[otra][1]).format(v=rng.choice(VENDEDORES)))
        cuerpo = ", ".join(partes)
        for viejo, nuevo in SUSTITUCIONES.get(reg, []):
            if viejo in cuerpo and rng.random() < p_jerga:
                cuerpo = cuerpo.replace(viejo, nuevo)
        texto = f"{rng.choice(prefijos)} {cuerpo}. {rng.choice(sufijos)}".strip()
        if reg == "abreviado":
            texto = _abreviar(texto)
        texto = _digitacion(texto, rng)
        if rng.random() < 0.05:
            texto = texto.upper()
        filas.append({"texto": texto, "categoria": cat, "registro": reg,
                      "ciudad": rng.choice(CIUDADES), "canal_compra": rng.choice(CANALES), "monto_cop": monto})

    df = pd.DataFrame(filas)
    if not ruido:
        return df
    # Ruido de etiquetado (4 %): quejas mal clasificadas por el agente que las radicó
    m = rng.random(len(df)) < 0.04
    df.loc[m, "categoria"] = rng.choice(CATEGORIAS, m.sum())
    # Ciudades mal escritas, nulos y textos vacíos
    variantes = {"Bogotá": ["BOGOTA", "bogota", "Bogota D.C."], "Medellín": ["MEDELLIN", "medellin"],
                 "Barranquilla": ["B/quilla", "barranquilla"]}
    for i in rng.choice(len(df), 260, replace=False):
        c = df.at[i, "ciudad"]
        if c in variantes:
            df.at[i, "ciudad"] = rng.choice(variantes[c])
    df.loc[rng.random(len(df)) < 0.04, "ciudad"] = np.nan
    df.loc[rng.random(len(df)) < 0.03, "monto_cop"] = np.nan
    df.loc[rng.choice(len(df), 25, replace=False), "texto"] = rng.choice(["", "   ", "N/A", "."], 25)
    df.insert(0, "id_queja", np.arange(1, len(df) + 1))
    # Duplicados exactos (doble radicación de la misma queja)
    df = pd.concat([df, df.sample(140, random_state=seed)], ignore_index=True)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


# Conjunto de ESTRÉS escrito a mano: quejas muy coloquiales que NO siguen las plantillas.
# Sirve para medir el sesgo del clasificador frente a usuarios que escriben con regionalismos.
ESTRES_MANUAL = [
    # garantía
    ("garantia", "costeno", "ajá y el celular que me vendieron se totió a la semana y en el local me dicen que eso fue que yo lo mojé, mentira"),
    ("garantia", "paisa", "pues vea, la nevera se tiró a los dos meses y los del servicio técnico me tienen pa arriba y pa abajo"),
    ("garantia", "abreviado", "el tv no da señal de vida y lo compre hace 3 meses, en el almacen dicen q no cubre"),
    ("garantia", "costeno", "eche, la lavadora suena como una carcacha y ya la han arreglado tres veces, quiero otra nueva"),
    ("garantia", "paisa", "el portátil quedó malito desde que lo saqué de la caja y no me lo quieren recibir"),
    ("garantia", "rolo", "sumercé, la licuadora se murió a los quince días y me salen con que fue mal uso"),
    # retracto
    ("retracto", "paisa", "me eché para atrás con unos tenis que pedí por la app y no me reciben la devolución, ni los he estrenado"),
    ("retracto", "costeno", "compadre, pedí un colchón por internet, ya no lo quise y no me quieren devolver los cuartos"),
    ("retracto", "abreviado", "pedi unos audifonos x la pag y ya no los kiero, estan sellados, me dicen q no hay devolucion"),
    ("retracto", "rolo", "me llamaron a ofrecerme una tablet, dije que sí y al rato me arrepentí, pero no me dejan cancelar"),
    ("retracto", "paisa", "compré por Instagram una plancha, no la he destapado y ya no la quiero, me dicen que de malas"),
    ("retracto", "costeno", "eso lo pedí por la web ayer y hoy ya no lo quiero, ni lo he abierto y que no se puede"),
    # publicidad engañosa
    ("publicidad_enganosa", "costeno", "eso fue un tumbe, en el volante decía que el televisor costaba la mitad y en caja me lo cobraron full"),
    ("publicidad_enganosa", "paisa", "una tumbada, decían que el celular traía cargador y forro y venía pelado"),
    ("publicidad_enganosa", "abreviado", "anunciaron 2x1 en tenis y en la caja no lo aplicaron, puro cuento"),
    ("publicidad_enganosa", "rolo", "en el aviso salía la bicicleta con cambios shimano y la que me dieron es una chimbita genérica"),
    ("publicidad_enganosa", "costeno", "pusieron que los audífonos eran originales y son chiviados, se ve a leguas"),
    ("publicidad_enganosa", "paisa", "el precio de la vitrina era uno y me cascaron otro más caro en la caja"),
    # cobros indebidos
    ("cobros_indebidos", "costeno", "me clavaron dos cobros por el mismo pedido y el banco dice que hable con el almacén"),
    ("cobros_indebidos", "paisa", "me cascaron doble cobro en la tarjeta y nadie me devuelve la platica"),
    ("cobros_indebidos", "abreviado", "me sale un cobro de 89 mil q yo no hice, no reconozco esa compra"),
    ("cobros_indebidos", "rolo", "cancelé el plan hace dos meses y me lo siguen descontando de la cuenta"),
    ("cobros_indebidos", "costeno", "en el recibo me metieron un seguro que yo nunca firmé, eso es robado"),
    ("cobros_indebidos", "paisa", "me hicieron un fraude con la tarjeta comprando en esa página y necesito que me reversen la plata"),
    # incumplimiento de entrega
    ("incumplimiento_entrega", "costeno", "pagué el sofá hace un mes y no me han llevado nada, la transportadora ni contesta"),
    ("incumplimiento_entrega", "paisa", "no me han mandado nada y ya les pagué hace rato, qué pecado"),
    ("incumplimiento_entrega", "abreviado", "el pedido dice entregado y aca no llego nada, nadie responde"),
    ("incumplimiento_entrega", "rolo", "me mandaron una estufa que no era, yo pedí otra referencia y no la cambian"),
    ("incumplimiento_entrega", "costeno", "dijeron que en tres días me llegaba la nevera y llevo tres semanas esperando"),
    ("incumplimiento_entrega", "paisa", "me cancelaron la compra sin decir nada y la plata no aparece"),
    # seguridad del producto
    ("seguridad_producto", "costeno", "el cargador se calentó full y casi me quema la casa, eso es un peligro"),
    ("seguridad_producto", "paisa", "la batería de la tablet estalló en la mesa, gracias a Dios no había nadie"),
    ("seguridad_producto", "abreviado", "la plancha me dio corriente y me quemo la mano, es peligrosa"),
    ("seguridad_producto", "rolo", "al juguete se le salieron unas piezas y el niño casi se las traga"),
    ("seguridad_producto", "costeno", "la estufa bota gas por un lado y huele horrible, nos podemos intoxicar"),
    ("seguridad_producto", "paisa", "la moto eléctrica se puso hirviendo y salió humo de la batería"),
]


def generar_estres():
    return pd.DataFrame(ESTRES_MANUAL, columns=["categoria", "registro", "texto"])


if __name__ == "__main__":
    df = generar()
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SALIDA, index=False, encoding="utf-8")
    generar_estres().to_csv(SALIDA.with_name("quejas_estres_regional.csv"), index=False, encoding="utf-8")
    print(f"Dataset generado: {SALIDA}  {df.shape}")
    print(df.categoria.value_counts(), "\n", df.registro.value_counts())
