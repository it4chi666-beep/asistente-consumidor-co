"""
Entrena y evalúa todos los modelos y guarda los artefactos de documentación:
  data/processed/quejas_limpias.csv   -> datos depurados
  reports/metricas.json               -> métricas (incluye validación cruzada)
  reports/figuras/*.png               -> figuras para el README y la sustentación

Uso:  python train.py
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))
from generar_datos import generar, generar_estres, SUSTITUCIONES  # noqa: E402
from modelos import entrenar_todo, CATEGORIAS  # noqa: E402

warnings.filterwarnings("ignore")
RAW = RAIZ / "data" / "raw" / "quejas_consumidores_raw.csv"
ESTRES = RAIZ / "data" / "raw" / "quejas_estres_regional.csv"
FIG = RAIZ / "reports" / "figuras"


def main():
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        generar().to_csv(RAW, index=False, encoding="utf-8")
        generar_estres().to_csv(ESTRES, index=False, encoding="utf-8")
    raw, estres = pd.read_csv(RAW), pd.read_csv(ESTRES)
    R = entrenar_todo(raw, estres, SUSTITUCIONES, con_cv=True)

    (RAIZ / "data" / "processed").mkdir(parents=True, exist_ok=True)
    R["limpio"].to_csv(RAIZ / "data" / "processed" / "quejas_limpias.csv", index=False, encoding="utf-8")

    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10})
    # 1. Matriz de confusión
    m = np.array(R["resultados"]["Regresión Logística"]["matriz"])
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(6), CATEGORIAS, rotation=40, ha="right"); ax.set_yticks(range(6), CATEGORIAS)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, m[i, j], ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xlabel("Predicha"); ax.set_ylabel("Real"); ax.set_title("Matriz de confusión — Regresión Logística (test)")
    fig.tight_layout(); fig.savefig(FIG / "matriz_confusion.png", dpi=150); plt.close(fig)
    # 2. Curvas de la red neuronal
    h = R["resultados"]["Red neuronal MLP"]
    fig, ax1 = plt.subplots(figsize=(6.5, 3.6))
    ax1.plot(h["curva_perdida"], "o-", label="pérdida (train)"); ax1.set_xlabel("época"); ax1.set_ylabel("pérdida")
    ax2 = ax1.twinx(); ax2.plot(h["curva_val"], "s--", color="tab:orange", label="exactitud (validación)")
    ax2.set_ylabel("exactitud")
    l1, e1 = ax1.get_legend_handles_labels(); l2, e2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, e1 + e2, loc="center", frameon=True); ax1.set_title("Red neuronal MLP con early stopping")
    fig.tight_layout(); fig.savefig(FIG / "curva_mlp.png", dpi=150); plt.close(fig)
    # 3. K-Means
    t = pd.DataFrame(R["kmeans"]["tabla_k"])
    fig, ax1 = plt.subplots(figsize=(6.5, 3.6))
    ax1.plot(t.k, t.inercia, "o-"); ax1.set_xlabel("k"); ax1.set_ylabel("inercia")
    ax2 = ax1.twinx(); ax2.plot(t.k, t.silueta, "s--", color="tab:orange"); ax2.set_ylabel("silueta")
    ax1.axvline(R["kmeans"]["k"], ls=":", c="gray")
    ax1.set_title("K-Means: método del codo y silueta (k elegido = 6)"); fig.tight_layout()
    fig.savefig(FIG / "kmeans.png", dpi=150); plt.close(fig)
    # 4. Sesgo
    s = R["sesgo"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(s)); w = 0.38
    ax.bar(x - w / 2, s["accuracy"], w, label="exactitud (todas las quejas)")
    ax.bar(x + w / 2, s["accuracy_casos_automaticos"], w, label=f"exactitud casos automáticos (confianza ≥ 0,6)")
    ax.set_xticks(x, [i.replace("estrés · quejas coloquiales escritas a mano", "estrés coloquial") for i in s.index],
                  rotation=25, ha="right")
    ax.set_ylim(0.7, 1.02); ax.legend(loc="lower left"); ax.set_title("Desempeño por registro de lenguaje")
    fig.tight_layout(); fig.savefig(FIG / "sesgo.png", dpi=150); plt.close(fig)

    salida = {"datos": R["reporte_datos"], "distribucion_registros_train": R["dist_registros"],
              "modelos": {n: {k: v[k] for k in ("accuracy", "f1_macro", "f1_cv") if k in v}
                          for n, v in R["resultados"].items()},
              "reporte_por_clase_LR": R["resultados"]["Regresión Logística"]["reporte"],
              "kmeans": {"k": R["kmeans"]["k"], "tabla_k": R["kmeans"]["tabla_k"],
                         "terminos": R["kmeans"]["terminos"]},
              "sesgo": R["sesgo"].reset_index().to_dict(orient="records")}
    (RAIZ / "reports").mkdir(exist_ok=True)
    (RAIZ / "reports" / "metricas.json").write_text(json.dumps(salida, ensure_ascii=False, indent=1, default=float),
                                                    encoding="utf-8")
    print(json.dumps(salida["modelos"], indent=1, ensure_ascii=False))
    print(R["sesgo"].round(3).to_string())


if __name__ == "__main__":
    main()
    
