"""
Reto 2 · Salud de pago: modelo supervisado de probabilidad de mora por hogar.

Pregunta que responde
---------------------
Dado lo que EPM sabe de un hogar el día que emite una factura (historial de
pago ya conocido, monto, consumo AMI previo), ¿cuál es la probabilidad de que
esa factura termine en mora?

Definición de la variable objetivo (supuesto del equipo, documentado)
--------------------------------------------------------------------
Unidad: una factura de `facturas.csv`.

    mora = 1  si la factura se pagó con MÁS de UMBRAL_DIAS_MORA días de atraso
              respecto a `date_expiration`, o si a la fecha de corte sigue
              sin pagarse y ya venció hace más de UMBRAL_DIAS_MORA días.
    mora = 0  si se pagó a tiempo o con a lo sumo UMBRAL_DIAS_MORA días de atraso.

Filas que NO entran al modelo (y por qué):
  * state == "Cancelada": se tratan como facturas reemplazadas (evita contar
    dos veces la original y su reemplazo). Es una regla del análisis.
  * state == "Pendiente" con `date_payment` informada: contradicción
    estado/fecha que no se puede resolver con los datos; se excluyen en vez de
    elegir en silencio cuál campo prevalece.
  * Facturas cuyo resultado aún no está "maduro" a la fecha de corte
    (vencimiento + UMBRAL_DIAS_MORA > corte): su desenlace es desconocido.

Prevención de fuga de información (point-in-time)
-------------------------------------------------
Todas las variables se calculan con lo que se sabía en `date` (emisión de la
factura): solo pagos con fecha anterior a la emisión, solo consumo AMI previo
a la emisión. Nunca se usa `date_payment` de la propia factura como variable.

Validación
----------
1. Partición temporal: entrena con facturas emitidas antes de FECHA_SPLIT cuyo
   resultado ya era conocido en esa fecha; prueba con las posteriores.
2. Validación cruzada agrupada por hogar (GroupKFold): mide generalización a
   hogares que el modelo nunca vio.
Con 22 hogares el error de estimación es grande: se reporta IC 95 % por
bootstrap por hogar y se evita afirmar más de lo que los datos sostienen.

Salidas (solo agregados: no se publican facturas individuales)
-------------------------------------------------------------
outputs/tablas/pago_modelo_metricas.csv
outputs/tablas/pago_modelo_coeficientes.csv
outputs/tablas/pago_probabilidad_mora_por_hogar.csv
outputs/graficas/16_salud_pago_modelo.png

Uso:
    python src/modelo_salud_pago.py --datos data
"""
from __future__ import annotations

import argparse
import ast
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parent.parent
FECHA_CORTE = pd.Timestamp("2026-09-14")  # corte inferido de dias_mora.csv (due_date + days)
UMBRAL_DIAS_MORA = 5
FECHA_SPLIT = pd.Timestamp("2026-03-01")
VENTANA_AMI_DIAS = 60
SEMILLA = 42

# Modelo final (parsimonioso, solo comportamiento de pago ya conocido).
# Se probaron y descartaron: n_facturas_previas, max_dias_abierta y prom_atraso_previo
# (casi colineales; n_facturas_previas actúa como proxy del calendario y daba signo
# inestable) y el monto de la factura (en esta muestra correlaciona NEGATIVAMENTE con
# la mora, r = -0,16: no es una relación causal y no mejora la validación).
FEATURES = [
    "tasa_tarde_previa",
    "n_abiertas_vencidas",
    "tiene_intereses_mora",
]
# Ablación: ¿el monto, el consumo AMI y la reactiva mejoran la predicción?
FEATURES_AMI = FEATURES + ["log_valor_factura", "cons_prom_h_60d", "pct_pico_18_21_60d", "pct_reactiva_factura"]


# --------------------------------------------------------------------------
# 1. Carga y limpieza
# --------------------------------------------------------------------------
def _parsear_conceptos(texto: str) -> list[dict]:
    try:
        return ast.literal_eval(texto) if isinstance(texto, str) and texto else []
    except (ValueError, SyntaxError):
        return []


def cargar_facturas(datos: Path) -> pd.DataFrame:
    f = pd.read_csv(datos / "facturas.csv", parse_dates=["date", "date_expiration", "date_payment"])
    conceptos = f["concepts"].map(_parsear_conceptos)

    def total(c: list[dict], nombre: str, campo: str = "total") -> float:
        return float(sum(x.get(campo, 0.0) for x in c if x.get("concept", "").startswith(nombre)))

    f["kwh_factura"] = conceptos.map(lambda c: total(c, "Energía activa", "quantity"))
    f["cop_reactiva"] = conceptos.map(lambda c: total(c, "Energía reactiva en exceso"))
    f["cop_intereses"] = conceptos.map(lambda c: total(c, "Intereses mora"))
    f["tiene_subsidio"] = conceptos.map(lambda c: float(total(c, "Subsidios") < 0))
    f["pct_reactiva_factura"] = 100.0 * f["cop_reactiva"] / f["payment_value"].clip(lower=1.0)
    f["tiene_intereses_mora"] = (f["cop_intereses"] > 0).astype(float)
    f["log_valor_factura"] = np.log1p(f["payment_value"].clip(lower=0))
    f["plazo_dias"] = (f["date_expiration"] - f["date"]).dt.days
    return f.drop(columns=["concepts", "platform_payments"])


def filtrar_elegibles(f: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n0 = len(f)
    sin_cancel = f[f["state"] != "Cancelada"]
    contradict = (sin_cancel["state"] == "Pendiente") & sin_cancel["date_payment"].notna()
    base = sin_cancel[~contradict]
    madura = base["date_expiration"] + pd.Timedelta(days=UMBRAL_DIAS_MORA) <= FECHA_CORTE
    elegibles = base[madura].copy()
    resumen = {
        "facturas_totales": n0,
        "excluidas_canceladas": int((f["state"] == "Cancelada").sum()),
        "excluidas_pendiente_con_fecha_pago": int(contradict.sum()),
        "excluidas_no_maduras_a_fecha_corte": int((~madura).sum()),
        "facturas_modelables": len(elegibles),
    }
    return elegibles, resumen


def etiquetar(f: pd.DataFrame) -> pd.Series:
    atraso = (f["date_payment"] - f["date_expiration"]).dt.days
    pagada_tarde = f["date_payment"].notna() & (atraso > UMBRAL_DIAS_MORA)
    impaga = f["date_payment"].isna()  # ya madura: vencida hace > umbral a la fecha de corte
    return (pagada_tarde | impaga).astype(int)


# --------------------------------------------------------------------------
# 2. Variables point-in-time
# --------------------------------------------------------------------------
def cargar_ami(datos: Path) -> pd.DataFrame:
    c = pd.read_csv(datos / "consumos.csv", parse_dates=["date"], usecols=["id_service", "date", "cons", "va", "vb", "vc"])
    # Lecturas con tensión 0 en las tres fases = medidor sin energía/sin dato: se tratan como faltantes.
    c = c[~((c["va"] == 0) & (c["vb"] == 0) & (c["vc"] == 0))].copy()
    c["pico"] = c["date"].dt.hour.between(18, 21)
    return c.sort_values(["id_service", "date"])


def historial_pago_a_fecha(hist: pd.DataFrame, t: pd.Timestamp) -> dict:
    """Lo que se sabía del historial de pago del hogar en la fecha t (sin mirar el futuro)."""
    previas = hist[hist["date"] < t]
    n = len(previas)
    if n == 0:
        return dict(n_facturas_previas=0, tasa_tarde_previa=np.nan, prom_atraso_previo=np.nan,
                    n_abiertas_vencidas=0, max_dias_abierta=0)
    pagada_conocida = previas["date_payment"].notna() & (previas["date_payment"] < t)
    atraso = (previas["date_payment"] - previas["date_expiration"]).dt.days
    conocidas = previas[pagada_conocida]
    tasa = float((atraso[pagada_conocida] > UMBRAL_DIAS_MORA).mean()) if len(conocidas) else np.nan
    prom = float(atraso[pagada_conocida].clip(lower=0).mean()) if len(conocidas) else np.nan
    abiertas = previas[(~pagada_conocida) & (previas["date_expiration"] < t) & (previas["state"] != "Cancelada")]
    dias_abierta = (t - abiertas["date_expiration"]).dt.days
    return dict(
        n_facturas_previas=n,
        tasa_tarde_previa=tasa,
        prom_atraso_previo=prom,
        n_abiertas_vencidas=len(abiertas),
        max_dias_abierta=int(dias_abierta.max()) if len(abiertas) else 0,
    )


def ami_a_fecha(ami_h: pd.DataFrame, t: pd.Timestamp) -> dict:
    ventana = ami_h[(ami_h["date"] < t) & (ami_h["date"] >= t - pd.Timedelta(days=VENTANA_AMI_DIAS))]
    if len(ventana) < 24 * 15:  # menos de ~15 días de datos válidos: no se confía
        return dict(cons_prom_h_60d=np.nan, base_p10_60d=np.nan, pct_pico_18_21_60d=np.nan)
    total = ventana["cons"].sum()
    return dict(
        cons_prom_h_60d=float(ventana["cons"].mean()),
        base_p10_60d=float(ventana["cons"].quantile(0.10)),
        pct_pico_18_21_60d=float(100 * ventana.loc[ventana["pico"], "cons"].sum() / total) if total > 0 else np.nan,
    )


def construir_dataset(f_todas: pd.DataFrame, f_elegibles: pd.DataFrame, ami: pd.DataFrame) -> pd.DataFrame:
    filas = []
    ami_por_hogar = {h: g for h, g in ami.groupby("id_service")}
    hist_por_hogar = {h: g[g["state"] != "Cancelada"] for h, g in f_todas.groupby("id_service")}
    for _, fila in f_elegibles.iterrows():
        h, t = fila["id_service"], fila["date"]
        reg = {"id_service": h, "date": t, "date_expiration": fila["date_expiration"],
               "mora": int(fila["mora"])}
        reg.update(historial_pago_a_fecha(hist_por_hogar[h], t))
        reg.update(ami_a_fecha(ami_por_hogar[h], t))
        for c in ("log_valor_factura", "plazo_dias", "tiene_intereses_mora", "pct_reactiva_factura", "tiene_subsidio"):
            reg[c] = fila[c]
        filas.append(reg)
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------
# 3. Modelos
# --------------------------------------------------------------------------
def modelo_logistico() -> make_pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))


def modelo_gbm() -> GradientBoostingClassifier:
    return GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05,
                                      subsample=0.8, random_state=SEMILLA)


def imputar(train: pd.DataFrame, otros: list[pd.DataFrame], feats: list[str] | None = None):
    """Imputa con la mediana del ENTRENAMIENTO (nunca de la prueba) para evitar fuga."""
    feats = feats or FEATURES
    med = train[feats].median()
    return train[feats].fillna(med), [o[feats].fillna(med) for o in otros], med


def metricas(y: np.ndarray, p: np.ndarray) -> dict:
    if len(np.unique(y)) < 2:
        return dict(AUC=np.nan, PR_AUC=np.nan, Brier=float(brier_score_loss(y, p)))
    return dict(AUC=float(roc_auc_score(y, p)), PR_AUC=float(average_precision_score(y, p)),
                Brier=float(brier_score_loss(y, p)))


def bootstrap_por_hogar(df: pd.DataFrame, y: str, p: str, n: int = 500) -> dict:
    """IC 95 % remuestreando hogares completos (las facturas de un hogar no son independientes)."""
    rng = np.random.default_rng(SEMILLA)
    hogares = df["id_service"].unique()
    grupos = {h: g for h, g in df.groupby("id_service")}
    aucs = []
    for _ in range(n):
        muestra = pd.concat([grupos[h] for h in rng.choice(hogares, len(hogares), replace=True)])
        if muestra[y].nunique() == 2:
            aucs.append(roc_auc_score(muestra[y], muestra[p]))
    return dict(AUC_IC95_inf=float(np.percentile(aucs, 2.5)), AUC_IC95_sup=float(np.percentile(aucs, 97.5)))


def evaluar(ds: pd.DataFrame, feats: list[str] | None = None, etiqueta: str = "") -> tuple[pd.DataFrame, dict]:
    feats = feats or FEATURES
    filas = []
    base_cfg = {"n_facturas": len(ds), "tasa_mora": float(ds["mora"].mean())}

    # (a) Partición temporal: entrena solo con desenlaces ya conocidos en FECHA_SPLIT
    conocido = ds["date_expiration"] + pd.Timedelta(days=UMBRAL_DIAS_MORA) <= FECHA_SPLIT
    tr = ds[(ds["date"] < FECHA_SPLIT) & conocido]
    te = ds[ds["date"] >= FECHA_SPLIT]
    Xtr, (Xte,), _ = imputar(tr, [te], feats)
    preds_temporal = {}
    for nombre, mod in (("Regresión logística", modelo_logistico()), ("Gradient boosting", modelo_gbm())):
        mod.fit(Xtr, tr["mora"])
        preds_temporal[nombre] = mod.predict_proba(Xte)[:, 1]
    # baseline: nº de facturas abiertas vencidas + tasa previa de atraso (regla simple, sin aprendizaje)
    preds_temporal["Baseline regla (abiertas + tasa previa)"] = (
        te["n_abiertas_vencidas"].clip(upper=5) / 5 * 0.6 + te["tasa_tarde_previa"].fillna(0.3) * 0.4
    ).values
    te = te.assign(**{f"p_{k}": v for k, v in preds_temporal.items()})
    for nombre, p in preds_temporal.items():
        m = metricas(te["mora"].values, p)
        ic = bootstrap_por_hogar(te.assign(_p=p), "mora", "_p")
        filas.append({"validacion": "Temporal (entrena < 2026-03, prueba >= 2026-03)", "modelo": nombre + etiqueta,
                      "n_prueba": len(te), "tasa_mora_prueba": float(te["mora"].mean()), **m, **ic})

    # (b) Validación cruzada agrupada por hogar (hogares nuevos para el modelo)
    gkf = GroupKFold(n_splits=5)
    oof = {k: np.zeros(len(ds)) for k in ("Regresión logística", "Gradient boosting")}
    for i_tr, i_te in gkf.split(ds, ds["mora"], groups=ds["id_service"]):
        a, b = ds.iloc[i_tr], ds.iloc[i_te]
        Xa, (Xb,), _ = imputar(a, [b], feats)
        for nombre, fabrica in (("Regresión logística", modelo_logistico), ("Gradient boosting", modelo_gbm)):
            mod = fabrica().fit(Xa, a["mora"])
            oof[nombre][i_te] = mod.predict_proba(Xb)[:, 1]
    base_oof = (ds["n_abiertas_vencidas"].clip(upper=5) / 5 * 0.6 + ds["tasa_tarde_previa"].fillna(0.3) * 0.4).values
    oof["Baseline regla (abiertas + tasa previa)"] = base_oof
    for nombre, p in oof.items():
        m = metricas(ds["mora"].values, p)
        ic = bootstrap_por_hogar(ds.assign(_p=p), "mora", "_p")
        filas.append({"validacion": "CV agrupada por hogar (5 folds)", "modelo": nombre + etiqueta,
                      "n_prueba": len(ds), "tasa_mora_prueba": float(ds["mora"].mean()), **m, **ic})
    return pd.DataFrame(filas), {"oof": oof, "te": te, **base_cfg}


# --------------------------------------------------------------------------
# 4. Puntuación actual por hogar
# --------------------------------------------------------------------------
def puntuar_hogares(f_todas: pd.DataFrame, ami: pd.DataFrame, modelo, mediana: pd.Series) -> pd.DataFrame:
    """Probabilidad de mora de la PRÓXIMA factura de cada hogar, con información a la fecha de corte."""
    filas = []
    for h, hist in f_todas[f_todas["state"] != "Cancelada"].groupby("id_service"):
        t = FECHA_CORTE
        ultimas = hist.sort_values("date").tail(3)
        reg = {"id_service": h}
        reg.update(historial_pago_a_fecha(hist, t))
        reg.update(ami_a_fecha(ami[ami["id_service"] == h], t))
        reg["log_valor_factura"] = float(ultimas["log_valor_factura"].mean())
        reg["plazo_dias"] = float(hist["plazo_dias"].median())
        reg["tiene_intereses_mora"] = float(ultimas["tiene_intereses_mora"].max())
        reg["pct_reactiva_factura"] = float(ultimas["pct_reactiva_factura"].mean())
        reg["tiene_subsidio"] = float(ultimas["tiene_subsidio"].max())
        filas.append(reg)
    x = pd.DataFrame(filas)
    x["prob_mora"] = modelo.predict_proba(x[FEATURES].fillna(mediana))[:, 1]
    return x


# --------------------------------------------------------------------------
# 5. Gráfica y salida
# --------------------------------------------------------------------------
def graficar(res: pd.DataFrame, coef: pd.DataFrame, por_hogar: pd.DataFrame, ruta: Path) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    cv = res[res["validacion"].str.startswith("CV")].set_index("modelo")
    cv = cv[~cv.index.str.contains("AMI")]
    ax[0].barh(cv.index, cv["AUC"], xerr=[cv["AUC"] - cv["AUC_IC95_inf"], cv["AUC_IC95_sup"] - cv["AUC"]], color="#2E7D32")
    ax[0].axvline(0.5, color="gray", ls="--")
    ax[0].set_xlim(0.3, 1.0)
    ax[0].set_title("AUC en hogares no vistos (CV agrupada)\nbarras = IC 95 % por hogar")
    c = coef.sort_values("coef_estandarizado")
    ax[1].barh(c["variable"], c["coef_estandarizado"], color=np.where(c["coef_estandarizado"] > 0, "#C62828", "#1565C0"))
    ax[1].set_title("Regresión logística: efecto de cada variable\n(rojo = sube la probabilidad de mora)")
    p = por_hogar.sort_values("prob_mora")
    ax[2].barh(p["id_service"], p["prob_mora"], color=np.where(p["prob_mora"] >= 0.5, "#C62828", "#F9A825"))
    ax[2].axvline(0.5, color="gray", ls="--")
    ax[2].set_title("Probabilidad de mora de la próxima factura\npor hogar (a fecha de corte)")
    plt.tight_layout()
    fig.savefig(ruta, dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", type=Path, default=RAIZ / "data")
    ap.add_argument("--salida", type=Path, default=RAIZ / "outputs")
    a = ap.parse_args()
    (a.salida / "tablas").mkdir(parents=True, exist_ok=True)
    (a.salida / "graficas").mkdir(parents=True, exist_ok=True)

    f = cargar_facturas(a.datos)
    elegibles, resumen = filtrar_elegibles(f)
    elegibles["mora"] = etiquetar(elegibles)
    ami = cargar_ami(a.datos)
    ds = construir_dataset(f, elegibles, ami)
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    print(f"Tasa de mora (objetivo): {ds['mora'].mean():.1%}  ·  positivos {ds['mora'].sum()} / {len(ds)}")

    res, info = evaluar(ds)
    res_ami, _ = evaluar(ds, FEATURES_AMI, " + monto, AMI y reactiva")
    res = pd.concat([res, res_ami[res_ami["modelo"].str.startswith("Regresión")]], ignore_index=True)
    res.insert(0, "umbral_dias_mora", UMBRAL_DIAS_MORA)
    pd.set_option("display.width", 200)
    print(res[["validacion", "modelo", "n_prueba", "AUC", "AUC_IC95_inf", "AUC_IC95_sup", "PR_AUC", "Brier"]].round(3).to_string(index=False))

    # Modelo final interpretable (logística) ajustado con todas las facturas modelables
    X, _, mediana = imputar(ds, [])
    final = modelo_logistico().fit(X, ds["mora"])
    coef = pd.DataFrame({"variable": FEATURES, "coef_estandarizado": final[-1].coef_[0]})
    coef["odds_ratio_por_1sd"] = np.exp(coef["coef_estandarizado"])

    por_hogar = puntuar_hogares(f, ami, final, mediana)
    por_hogar["pilar_pago_modelo"] = (100 * (1 - por_hogar["prob_mora"])).round(1)
    por_hogar["nivel_riesgo_mora"] = pd.cut(por_hogar["prob_mora"], [-0.01, 0.33, 0.66, 1.0],
                                            labels=["Bajo", "Medio", "Alto"])
    por_hogar["prob_mora"] = por_hogar["prob_mora"].round(3)
    cols = ["id_service", "prob_mora", "nivel_riesgo_mora", "pilar_pago_modelo", "n_facturas_previas",
            "tasa_tarde_previa", "n_abiertas_vencidas", "max_dias_abierta"]
    por_hogar[cols].sort_values("prob_mora", ascending=False).to_csv(
        a.salida / "tablas" / "pago_probabilidad_mora_por_hogar.csv", index=False)
    res.to_csv(a.salida / "tablas" / "pago_modelo_metricas.csv", index=False)
    coef.to_csv(a.salida / "tablas" / "pago_modelo_coeficientes.csv", index=False)
    pd.Series(resumen).to_csv(a.salida / "tablas" / "pago_modelo_filtrado.csv", header=["valor"])
    graficar(res, coef, por_hogar, a.salida / "graficas" / "16_salud_pago_modelo.png")
    # Guardamos mediana y coeficientes para reutilizar el modelo en la simulación de El Niño
    (a.salida / "modelos").mkdir(parents=True, exist_ok=True)
    json.dump({"features": FEATURES, "mediana": mediana.to_dict(),
               "scaler_mean": final[0].mean_.tolist(), "scaler_scale": final[0].scale_.tolist(),
               "coef": final[-1].coef_[0].tolist(), "intercept": float(final[-1].intercept_[0]),
               "umbral_dias_mora": UMBRAL_DIAS_MORA, "fecha_corte": str(FECHA_CORTE.date())},
              open(a.salida / "modelos" / "salud_pago_logit.json", "w"), indent=2)
    print("\nCoeficientes:\n", coef.round(3).to_string(index=False))
    print("\nPor hogar:\n", por_hogar[cols].sort_values("prob_mora", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
