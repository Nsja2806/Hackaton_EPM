"""
Reto 5 · Aporte ante El Niño: MW evitados en punta, GWh ahorrados y clientes en
riesgo por alza tarifaria.

Cierra los tres indicadores del entregable 4 del reto. Se apoya en:
  * `consumos.csv`                       -> perfil horario real por hogar (24 h)
  * `rutas_nino_y_portafolio_hogares.csv`-> ruta asignada, kWh y factura sin/con ruta
  * `pago_probabilidad_mora_por_hogar.csv` (de `modelo_salud_pago.py`)
  * parámetros de ruta de `rutas_nino_y_portafolio.CATALOGO_RUTAS`

Supuestos (todos explícitos, ninguno es una medición de intervención)
--------------------------------------------------------------------
S1. Escenario El Niño "sin ruta": la demanda de cada hora sube `alza_demanda_nino`
    (+8 %, supuesto ya usado en la simulación del equipo).
S2. Escenario "con ruta": en cada hora la demanda baja `red_consumo` de la ruta; en
    las horas 18–21 baja además `red_pico_rel` (reducción relativa de la
    participación en pico). No se mueve energía a otras horas (no hay
    desplazamiento de carga modelado): es una cota razonable para "evitada",
    pero no una medición.
S3. La hora de punta NO se asume: se calcula como la hora de mayor demanda
    coincidente del conjunto de hogares (los jurados indicaron que la punta no es
    única ni siempre 19–22 h). También se reporta la hora pico de cada hogar.
S4. Lecturas con tensión 0 en las tres fases se tratan como faltantes (medidor sin
    energía), no como consumo cero.
S5. Escalamiento a EPM: los 22 hogares no son una muestra aleatoria. Se reporta una
    SENSIBILIDAD (adopción × representatividad), no una cifra única. Total de
    usuarios de energía de EPM: 2.835.290 (cierre 2023; energiaestrategica.com,
    nota sobre cifras de EPM, consultada 2-dic-2026). Incluye todos los tipos de
    usuario, así que es una cota superior de los hogares residenciales.
S6. "En riesgo por alza tarifaria" = hogares con probabilidad de mora >= UMBRAL_RIESGO
    (modelo supervisado) a los que el +25 % de tarifa encarece la factura. El modelo
    no usa el monto de la factura (no mejoró la validación), así que NO se simula
    cómo cambia la probabilidad con el alza: se mide quién ya es vulnerable y qué
    parte del alza compensaría su ruta.

Uso:
    python src/aporte_nino_punta_y_riesgo.py --datos data
Requiere haber corrido antes: modelo_salud_pago.py y rutas_nino_y_portafolio.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rutas_nino_y_portafolio import CATALOGO_RUTAS, ConfigSimulacionNino, calcular_factura_estrato3

RAIZ = Path(__file__).resolve().parent.parent
UMBRAL_RIESGO = 0.50
HORAS_PICO_RUTA = range(18, 22)  # ventana sobre la que la ruta declara su reducción de pico
USUARIOS_EPM = 2_835_290
ADOPCIONES = (0.01, 0.05, 0.10, 0.25)
FACTOR_REPRESENTATIVIDAD = (0.5, 1.0)  # 22 hogares de bajo consumo: ¿representan a la base?


# --------------------------------------------------------------------------
# Perfil horario
# --------------------------------------------------------------------------
def perfil_horario_por_hogar(datos: Path) -> pd.DataFrame:
    """kW medio por hora del día y hogar (kWh/h == kW promedio de esa hora)."""
    c = pd.read_csv(datos / "consumos.csv", parse_dates=["date"], usecols=["id_service", "date", "cons", "va", "vb", "vc"])
    c = c[~((c["va"] == 0) & (c["vb"] == 0) & (c["vc"] == 0))]
    c["hora"] = c["date"].dt.hour
    return c.groupby(["id_service", "hora"])["cons"].mean().unstack("hora")  # filas: hogares, columnas: 0..23


def escenarios_horarios(perfil: pd.DataFrame, rutas: pd.DataFrame, cfg: ConfigSimulacionNino) -> tuple[pd.DataFrame, pd.DataFrame]:
    sin = perfil * (1.0 + cfg.alza_demanda_nino)
    con = sin.copy()
    for h in con.index:
        r = CATALOGO_RUTAS[rutas.loc[rutas["id_service"] == h, "codigo_ruta"].iloc[0]]
        factor = np.full(24, 1.0 - r.red_consumo)
        for t in HORAS_PICO_RUTA:
            factor[t] *= 1.0 - r.red_pico_rel
        con.loc[h] = sin.loc[h].values * factor
    return sin, con


# --------------------------------------------------------------------------
# Clientes en riesgo por alza tarifaria
# --------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    den = 1 + z**2 / n
    centro = (p + z**2 / (2 * n)) / den
    mar = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(centro - mar), float(centro + mar)


def alza_tarifaria(rutas: pd.DataFrame, cfg: ConfigSimulacionNino) -> pd.DataFrame:
    """Separa el efecto del +25 % de tarifa: misma energía, tarifa actual vs tarifa El Niño."""
    t_n = cfg.tarifa_base_cop_kwh * (1 + cfg.alza_tarifa_nino)
    tr_n = cfg.tarifa_reactiva_base_cop * (1 + cfg.alza_tarifa_nino)
    filas = []
    for _, f in rutas.iterrows():
        kwh = float(f["kwh_nino_sin_ruta"])
        sin_react, _ = calcular_factura_estrato3(kwh, 0.0, t_n, tr_n, cfg)
        react_kvarh = max(float(f["factura_nino_sin_ruta_cop"]) - sin_react, 0.0) / tr_n
        fac_tarifa_actual, _ = calcular_factura_estrato3(kwh, react_kvarh, cfg.tarifa_base_cop_kwh,
                                                         cfg.tarifa_reactiva_base_cop, cfg)
        fac_nino = float(f["factura_nino_sin_ruta_cop"])
        filas.append({"id_service": f["id_service"],
                      "factura_tarifa_actual_cop": round(fac_tarifa_actual),
                      "factura_nino_sin_ruta_cop": round(fac_nino),
                      "alza_tarifaria_cop_mes": round(fac_nino - fac_tarifa_actual),
                      "alza_tarifaria_pct": round(100 * (fac_nino / fac_tarifa_actual - 1), 1),
                      "ahorro_ruta_cop_mes": round(float(f["ahorro_mensual_cop"]))})
    out = pd.DataFrame(filas)
    out["pct_alza_compensada_por_ruta"] = (100 * out["ahorro_ruta_cop_mes"] / out["alza_tarifaria_cop_mes"].clip(lower=1)).round(1)
    return out


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", type=Path, default=RAIZ / "data")
    ap.add_argument("--salida", type=Path, default=RAIZ / "outputs")
    a = ap.parse_args()
    tablas, graficas = a.salida / "tablas", a.salida / "graficas"
    graficas.mkdir(parents=True, exist_ok=True)
    cfg = ConfigSimulacionNino()

    rutas = pd.read_csv(tablas / "rutas_nino_y_portafolio_hogares.csv")
    pago = pd.read_csv(tablas / "pago_probabilidad_mora_por_hogar.csv")[["id_service", "prob_mora", "nivel_riesgo_mora"]]
    perfil = perfil_horario_por_hogar(a.datos).loc[sorted(rutas["id_service"])]
    sin, con = escenarios_horarios(perfil, rutas, cfg)
    n = len(perfil)

    # ---- MW evitados en punta (agregado de los 22 hogares, kW -> MW) ----
    agg_sin, agg_con = sin.sum(), con.sum()
    hora_punta = int(agg_sin.idxmax())
    kw_evitado_punta = float(agg_sin[hora_punta] - agg_con[hora_punta])
    evitado_por_hora = (agg_sin - agg_con)
    hora_max_evitado = int(evitado_por_hora.idxmax())
    suma_picos_individuales = float(sin.max(axis=1).sum())
    coincidencia = float(agg_sin.max() / suma_picos_individuales)

    perfil_agregado = pd.DataFrame({"hora": range(24), "kW_sin_ruta": agg_sin.values.round(3),
                                    "kW_con_ruta": agg_con.values.round(3),
                                    "kW_evitado": evitado_por_hora.values.round(3)})
    perfil_agregado.to_csv(tablas / "nino_perfil_horario_agregado.csv", index=False)

    # ---- Por hogar ----
    alza = alza_tarifaria(rutas, cfg)
    hog = rutas[["id_service", "codigo_ruta", "kwh_nino_sin_ruta", "kwh_nino_con_ruta"]].merge(pago, on="id_service").merge(alza, on="id_service")
    hog["ahorro_kwh_mes"] = (hog["kwh_nino_sin_ruta"] - hog["kwh_nino_con_ruta"]).round(1)
    hog["hora_pico_propia"] = hog["id_service"].map(sin.idxmax(axis=1))
    hog["kw_pico_propio_sin_ruta"] = hog["id_service"].map(sin.max(axis=1)).round(3)
    hog["kw_pico_propio_con_ruta"] = [round(float(con.loc[h].max()), 3) for h in hog["id_service"]]
    hog["kw_evitado_en_punta_sistema"] = [round(float(sin.loc[h, hora_punta] - con.loc[h, hora_punta]), 4) for h in hog["id_service"]]
    hog["en_riesgo_alza_tarifaria"] = hog["prob_mora"] >= UMBRAL_RIESGO
    hog.to_csv(tablas / "nino_aporte_por_hogar.csv", index=False)

    riesgo = hog[hog["en_riesgo_alza_tarifaria"]]
    k = len(riesgo)
    lo, hi = wilson(k, n)

    # ---- Global (22 hogares) ----
    ahorro_kwh_mes = float(hog["ahorro_kwh_mes"].sum())
    g = {
        "hogares": n,
        "hora_punta_coincidente": hora_punta,
        "demanda_punta_sin_ruta_kW": round(float(agg_sin[hora_punta]), 3),
        "demanda_punta_con_ruta_kW": round(float(agg_con[hora_punta]), 3),
        "kW_evitados_en_punta": round(kw_evitado_punta, 3),
        "pct_reduccion_en_punta": round(100 * kw_evitado_punta / float(agg_sin[hora_punta]), 1),
        "hora_de_mayor_kW_evitado": hora_max_evitado,
        "factor_coincidencia_punta": round(coincidencia, 3),
        "kW_evitado_en_punta_por_hogar": round(kw_evitado_punta / n, 4),
        "ahorro_kwh_mes": round(ahorro_kwh_mes, 1),
        "ahorro_gwh_6_meses": round(ahorro_kwh_mes * cfg.meses_nino / 1e6, 7),
        "ahorro_kwh_mes_por_hogar": round(ahorro_kwh_mes / n, 2),
        "clientes_en_riesgo_alza_tarifaria": k,
        "pct_clientes_en_riesgo": round(100 * k / n, 1),
        "pct_en_riesgo_IC95_inf": round(100 * lo, 1),
        "pct_en_riesgo_IC95_sup": round(100 * hi, 1),
        "alza_tarifaria_prom_pct": round(float(hog["alza_tarifaria_pct"].mean()), 1),
        "alza_tarifaria_cop_mes_prom_en_riesgo": round(float(riesgo["alza_tarifaria_cop_mes"].mean())) if k else 0,
        "pct_alza_compensada_ruta_en_riesgo": round(float(100 * riesgo["ahorro_ruta_cop_mes"].sum() / riesgo["alza_tarifaria_cop_mes"].sum()), 1) if k else 0,
    }
    pd.DataFrame([g]).to_csv(tablas / "nino_aporte_global.csv", index=False)

    # ---- Sensibilidad de escalamiento a EPM ----
    filas = []
    kw_hogar = kw_evitado_punta / n
    kwh_hogar = ahorro_kwh_mes / n
    for adop in ADOPCIONES:
        for rep in FACTOR_REPRESENTATIVIDAD:
            clientes = USUARIOS_EPM * adop
            filas.append({"adopcion": adop, "factor_representatividad": rep, "clientes_con_ruta": int(clientes),
                          "MW_evitados_en_punta": round(clientes * kw_hogar * rep / 1000, 2),
                          "GWh_ahorrados_6_meses": round(clientes * kwh_hogar * cfg.meses_nino * rep / 1e6, 2),
                          "clientes_en_riesgo_central": int(USUARIOS_EPM * k / n),
                          "clientes_en_riesgo_IC95_inf": int(USUARIOS_EPM * lo),
                          "clientes_en_riesgo_IC95_sup": int(USUARIOS_EPM * hi)})
    sens = pd.DataFrame(filas)
    sens.to_csv(tablas / "nino_escalamiento_sensibilidad.csv", index=False)

    # ---- Gráfica ----
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].plot(range(24), agg_sin.values, label="Niño sin ruta", color="#C62828", lw=2)
    ax[0].plot(range(24), agg_con.values, label="Niño con ruta", color="#2E7D32", lw=2)
    ax[0].fill_between(range(24), agg_con.values, agg_sin.values, color="#A5D6A7", alpha=0.5)
    ax[0].axvline(hora_punta, color="gray", ls="--")
    ax[0].set_title(f"Demanda coincidente de los {n} hogares\npunta = {hora_punta}:00 · evita {kw_evitado_punta:.2f} kW ({g['pct_reduccion_en_punta']} %)")
    ax[0].set_xlabel("hora del día"); ax[0].set_ylabel("kW"); ax[0].legend()
    ax[1].hist(hog["hora_pico_propia"], bins=range(0, 25), color="#1565C0")
    ax[1].set_title("Hora pico propia de cada hogar\n(no todos coinciden con la punta del sistema)")
    ax[1].set_xlabel("hora del día"); ax[1].set_ylabel("nº hogares")
    h = hog.sort_values("prob_mora")
    ax[2].barh(h["id_service"], h["alza_tarifaria_cop_mes"], color=np.where(h["en_riesgo_alza_tarifaria"], "#C62828", "#90A4AE"), label="alza (COP/mes)")
    ax[2].barh(h["id_service"], h["ahorro_ruta_cop_mes"], color="#2E7D32", height=0.35, label="ahorro de la ruta")
    ax[2].set_title(f"Alza tarifaria por hogar (rojo = en riesgo, P(mora) ≥ {UMBRAL_RIESGO})")
    ax[2].set_xlabel("COP por mes"); ax[2].legend()
    plt.tight_layout(); fig.savefig(graficas / "17_aporte_nino_punta_y_riesgo.png", dpi=140); plt.close(fig)

    pd.set_option("display.width", 220)
    print(pd.Series(g).to_string())
    print("\nSensibilidad escalamiento:\n", sens.to_string(index=False))
    print("\nEn riesgo:\n", riesgo[["id_service", "codigo_ruta", "prob_mora", "alza_tarifaria_cop_mes", "ahorro_ruta_cop_mes", "pct_alza_compensada_por_ruta"]].to_string(index=False))
    print("\nHora pico propia por hogar:", sorted(hog['hora_pico_propia'].tolist()))


if __name__ == "__main__":
    main()
