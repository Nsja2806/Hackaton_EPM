"""
Cálculo del Índice de Consumo Energético (ICE: 0 a 100) - Hackatón EPM
======================================================================
Implementa el ICE consolidado por hogar y su evolución mensual (panel hogar-mes)
a partir de los 4 pilares y pesos definidos por el equipo:

    1. Eficiencia del consumo (30%): consumo vs. umbral de subsistencia (130 kWh/mes)
       y consumo base / vampiro (p10).
    2. Perfil horario (20%): concentración en hora pico (18:00–21:00) y factor de carga.
    3. Eficiencia reactiva (15%): razón de reactiva en exceso y % de multa CREG en factura.
    4. Salud de pago (35%): puntualidad histórica, severidad de atraso, intereses de mora
       y cartera vencida activa.

Categorías fijas del ICE:
    - Crítico (Riesgo Alto):       0.0  a 49.9
    - En Transición (Riesgo Medio): 50.0 a 74.9
    - Resiliente (Saludable):      75.0 a 100.0

Metodología técnica:
    - Consultas base con SQL (SQLite en memoria, nivel medio-básico).
    - Normalización por umbrales de negocio con acotamiento (winsorizing) en Python
      para evitar que outliers extremos (como H15) distorsionen la escala.
    - Cálculo mensual sin fuga de datos (el pilar de salud de pago en el mes t usa
      únicamente el historial acumulado hasta ese mes).
"""

from __future__ import annotations

import ast
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------------------------
# 1. Configuración de pesos, umbrales y rutas
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ConfigICE:
    """Parámetros oficiales del ICE (pesos y cortes de categoría)."""

    peso_eficiencia: float = 0.30
    peso_horario: float = 0.20
    peso_reactiva: float = 0.15
    peso_pago: float = 0.35

    umbral_critico: float = 50.0
    umbral_resiliente: float = 75.0

    fecha_corte_mora: str = "2026-09-14"


@dataclass(frozen=True)
class RutasProyecto:
    raiz: Path = Path(__file__).resolve().parent.parent
    datos: Path = raiz / "data"
    tablas: Path = raiz / "outputs" / "tablas"
    graficas: Path = raiz / "outputs" / "graficas"

    def preparar_carpetas(self) -> None:
        self.tablas.mkdir(parents=True, exist_ok=True)
        self.graficas.mkdir(parents=True, exist_ok=True)


def configurar_estilo() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


# ---------------------------------------------------------------------------
# 2. Utilidades de normalización acotada y limpieza de facturas
# ---------------------------------------------------------------------------
def puntaje_menor_es_mejor(valor: pd.Series | float, optimo: float, critico: float) -> pd.Series | float:
    """
    Convierte una métrica donde valores menores son mejores (ej. kWh, días de atraso,
    % multa reactiva) a una escala acotada [0, 100].
      - valor <= optimo  -> 100 pts
      - valor >= critico -> 0 pts
    """
    puntaje = 100.0 * (critico - valor) / (critico - optimo)
    return np.clip(puntaje, 0.0, 100.0)


def puntaje_mayor_es_mejor(valor: pd.Series | float, critico: float, optimo: float) -> pd.Series | float:
    """
    Convierte una métrica donde valores mayores son mejores (ej. factor de carga,
    puntualidad) a una escala acotada [0, 100].
      - valor >= optimo  -> 100 pts
      - valor <= critico -> 0 pts
    """
    puntaje = 100.0 * (valor - critico) / (optimo - critico)
    return np.clip(puntaje, 0.0, 100.0)


def clasificar_categoria_ice(ice: float, cfg: ConfigICE) -> str:
    """Asigna una de las 3 categorías fijas del ICE."""
    if ice < cfg.umbral_critico:
        return "Crítico"
    if ice < cfg.umbral_resiliente:
        return "En Transición"
    return "Resiliente"


def deduplicar_conceptos(cadena_concepts: str) -> list[dict[str, Any]]:
    """Elimina la triplicación detectada en la columna concepts de facturas.csv."""
    if pd.isna(cadena_concepts):
        return []
    lista = ast.literal_eval(cadena_concepts)
    n = len(lista)
    if n >= 3 and n % 3 == 0:
        tercio = n // 3
        if lista[:tercio] == lista[tercio : 2 * tercio] == lista[2 * tercio :]:
            return lista[:tercio]
    return lista


def cargar_datos_en_sqlite(rutas: RutasProyecto) -> tuple[sqlite3.Connection, pd.DataFrame, pd.DataFrame]:
    """
    Carga y limpia los CSVs del reto y crea las tablas en SQLite en memoria
    para hacer las agregaciones base con SQL.
    """
    cuentas = pd.read_csv(rutas.datos / "cuentas.csv")
    consumos = pd.read_csv(rutas.datos / "consumos.csv")
    facturas = pd.read_csv(rutas.datos / "facturas.csv")
    dias_mora = pd.read_csv(rutas.datos / "dias_mora.csv")
    fecha_pago = pd.read_csv(rutas.datos / "fecha_pago.csv")

    # Variables de tiempo para consumos
    consumos["dt"] = pd.to_datetime(consumos["date"])
    consumos["hora"] = consumos["dt"].dt.hour
    consumos["anio_mes"] = consumos["dt"].dt.strftime("%Y-%m")

    # Limpieza de facturas (excluimos Cancelada más adelante vía SQL)
    facturas["dt_emision"] = pd.to_datetime(facturas["date"])
    facturas["dt_vencimiento"] = pd.to_datetime(facturas["date_expiration"])
    facturas["dt_pago"] = pd.to_datetime(facturas["date_payment"])
    facturas["anio_mes"] = facturas["dt_emision"].dt.strftime("%Y-%m")
    facturas["dias_atraso_pago"] = (facturas["dt_pago"] - facturas["dt_vencimiento"]).dt.days

    # Extraemos los conceptos relevantes (deduplicados)
    extra = []
    for _, fila in facturas.iterrows():
        conceptos = deduplicar_conceptos(fila["concepts"])
        kwh_act = sum(float(c.get("quantity") or 0) for c in conceptos if c.get("concept") == "Energía activa")
        cop_react = sum(float(c.get("total") or 0) for c in conceptos if c.get("concept") == "Energía reactiva en exceso")
        cop_mora = sum(float(c.get("total") or 0) for c in conceptos if c.get("concept") == "Intereses mora")
        extra.append(
            {
                "kwh_facturado": kwh_act,
                "cop_reactiva_exceso": cop_react,
                "cop_intereses_mora": cop_mora,
                "tiene_interes_mora": 1 if cop_mora > 0 else 0,
            }
        )
    facturas = pd.concat([facturas, pd.DataFrame(extra, index=facturas.index)], axis=1)
    facturas["pct_multa_reactiva"] = np.where(
        facturas["payment_value"] > 0,
        (facturas["cop_reactiva_exceso"] / facturas["payment_value"]) * 100.0,
        0.0,
    )

    # Guardamos en SQLite en memoria
    conn = sqlite3.connect(":memory:")
    cuentas.to_sql("cuentas", conn, index=False, if_exists="replace")
    consumos.drop(columns=["dt"]).to_sql("consumos", conn, index=False, if_exists="replace")
    facturas.drop(
        columns=["concepts", "platform_payments", "dt_emision", "dt_vencimiento", "dt_pago"]
    ).to_sql("facturas", conn, index=False, if_exists="replace")
    dias_mora.to_sql("dias_mora", conn, index=False, if_exists="replace")
    fecha_pago.to_sql("fecha_pago", conn, index=False, if_exists="replace")

    return conn, consumos, facturas


# ---------------------------------------------------------------------------
# 3. Cálculo de los 4 pilares y el ICE (consolidado por hogar)
# ---------------------------------------------------------------------------
def calcular_ice_consolidado(
    conn: sqlite3.Connection, consumos: pd.DataFrame, cfg: ConfigICE
) -> pd.DataFrame:
    """
    Calcula el ICE consolidado (0–100) para cada uno de los 22 hogares combinando
    consultas SQL base con percentiles y normalización acotada en Python.
    """
    # Consulta SQL 1: Métricas eléctricas agregadas por hogar
    sql_energia = """
        SELECT
            id_service,
            COUNT(*) AS horas_totales,
            AVG(cons) AS cons_prom_h,
            AVG(cons) * 720.0 AS cons_mensual_est_kwh,
            SUM(CASE WHEN hora BETWEEN 18 AND 21 THEN cons ELSE 0 END) * 100.0 / SUM(cons) AS pct_pico_18_21,
            SUM(reactive_ex) * 100.0 / SUM(cons) AS ratio_reactiva_ex_pct
        FROM consumos
        GROUP BY id_service;
    """
    df_en = pd.read_sql_query(sql_energia, conn)

    # Percentiles p10 (carga base/vampiro) y p95 (picos típicos) en Python
    perc = consumos.groupby("id_service")["cons"].agg(
        p10_base=lambda s: float(np.percentile(s, 10)),
        p95_pico=lambda s: float(np.percentile(s, 95)),
    ).reset_index()
    df_en = df_en.merge(perc, on="id_service", how="left")
    df_en["factor_carga_p95"] = np.where(df_en["p95_pico"] > 0, df_en["cons_prom_h"] / df_en["p95_pico"], 0.0)

    # Consulta SQL 2: Resumen de facturación y pago histórico (sin Cancelada)
    sql_facturas = """
        SELECT
            id_service,
            COUNT(*) AS facturas_validas,
            SUM(CASE WHEN state = 'Pagada' THEN 1 ELSE 0 END) AS facturas_pagadas,
            SUM(CASE WHEN state = 'Pagada' AND dias_atraso_pago <= 0 THEN 1 ELSE 0 END) AS pagadas_a_tiempo,
            AVG(CASE WHEN state = 'Pagada' AND dias_atraso_pago > 0 THEN dias_atraso_pago
                     WHEN state = 'Pagada' THEN 0.0 END) AS prom_atraso_pagadas,
            AVG(pct_multa_reactiva) AS pct_multa_reactiva_prom,
            AVG(tiene_interes_mora) * 100.0 AS pct_facturas_con_intereses_mora
        FROM facturas
        WHERE state != 'Cancelada'
        GROUP BY id_service;
    """
    df_fac = pd.read_sql_query(sql_facturas, conn)

    # Consulta SQL 3: Cartera vencida activa al corte (dias_mora JOIN fecha_pago)
    sql_mora = """
        SELECT
            fp.id_service,
            COUNT(dm.id_bill) AS facturas_vencidas,
            AVG(dm.days) AS prom_dias_vencidas,
            MAX(dm.days) AS max_dias_vencidas
        FROM dias_mora dm
        INNER JOIN fecha_pago fp ON dm.id_bill = fp.id_bill
        GROUP BY fp.id_service;
    """
    df_mora = pd.read_sql_query(sql_mora, conn)

    # Unimos todo en una sola tabla maestra por hogar
    df = (
        df_en.merge(df_fac, on="id_service", how="left")
        .merge(df_mora, on="id_service", how="left")
        .fillna({"facturas_vencidas": 0, "prom_dias_vencidas": 0.0, "max_dias_vencidas": 0})
    )
    df["facturas_vencidas"] = df["facturas_vencidas"].astype(int)

    # Facturas exigibles = pagadas + vencidas impagas (no penaliza facturas por vencer)
    df["facturas_exigibles"] = df["facturas_pagadas"] + df["facturas_vencidas"]
    df["pct_puntualidad_real"] = np.where(
        df["facturas_exigibles"] > 0,
        (df["pagadas_a_tiempo"] / df["facturas_exigibles"]) * 100.0,
        100.0,
    )
    # Días promedio de atraso ponderando pagadas y vencidas impagas
    df["dias_atraso_ponderado"] = np.where(
        df["facturas_exigibles"] > 0,
        (df["facturas_pagadas"] * df["prom_atraso_pagadas"].fillna(0) + df["facturas_vencidas"] * df["prom_dias_vencidas"])
        / df["facturas_exigibles"],
        0.0,
    )

    # --- Cálculo de los 4 pilares (escala 0 a 100) ---
    # Pilar 1: Eficiencia del consumo (30%)
    s_subsistencia = puntaje_menor_es_mejor(df["cons_mensual_est_kwh"], optimo=130.0, critico=260.0)
    s_vampiro = puntaje_menor_es_mejor(df["p10_base"], optimo=0.05, critico=0.20)
    df["pilar_eficiencia"] = 0.65 * s_subsistencia + 0.35 * s_vampiro

    # Pilar 2: Perfil horario (20%)
    s_pico = puntaje_menor_es_mejor(df["pct_pico_18_21"], optimo=16.7, critico=32.0)
    s_carga = puntaje_mayor_es_mejor(df["factor_carga_p95"], critico=0.20, optimo=0.55)
    df["pilar_horario"] = 0.60 * s_pico + 0.40 * s_carga

    # Pilar 3: Eficiencia reactiva (15%)
    s_ratio_react = puntaje_menor_es_mejor(df["ratio_reactiva_ex_pct"], optimo=5.0, critico=40.0)
    s_multa_react = puntaje_menor_es_mejor(df["pct_multa_reactiva_prom"], optimo=2.0, critico=30.0)
    df["pilar_reactiva"] = 0.50 * s_ratio_react + 0.50 * s_multa_react

    # Pilar 4: Salud de pago (35%)
    s_puntualidad = df["pct_puntualidad_real"]
    s_severidad = puntaje_menor_es_mejor(df["dias_atraso_ponderado"], optimo=0.0, critico=60.0)
    s_cartera = 0.50 * np.clip(100.0 - 25.0 * df["facturas_vencidas"], 0.0, 100.0) + 0.50 * (
        100.0 - df["pct_facturas_con_intereses_mora"]
    )
    df["pilar_pago"] = 0.40 * s_puntualidad + 0.35 * s_severidad + 0.25 * s_cartera

    # --- ICE Total ponderado (0–100) ---
    df["ICE"] = (
        cfg.peso_eficiencia * df["pilar_eficiencia"]
        + cfg.peso_horario * df["pilar_horario"]
        + cfg.peso_reactiva * df["pilar_reactiva"]
        + cfg.peso_pago * df["pilar_pago"]
    )
    df["categoria_ICE"] = df["ICE"].apply(lambda x: clasificar_categoria_ice(x, cfg))

    # Identificamos el pilar más débil de cada hogar para guiar su ruta
    mapa_nombres = {
        "pilar_eficiencia": "Eficiencia de consumo",
        "pilar_horario": "Perfil horario (picos)",
        "pilar_reactiva": "Eficiencia reactiva",
        "pilar_pago": "Salud de pago",
    }
    cols_pilares = list(mapa_nombres.keys())
    df["pilar_mas_debil"] = df[cols_pilares].idxmin(axis=1).map(mapa_nombres)
    df["puntaje_pilar_debil"] = df[cols_pilares].min(axis=1)

    # Ordenamos de mayor a menor ICE
    df = df.sort_values("ICE", ascending=False).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 4. Cálculo del ICE mensual (panel hogar-mes sin fuga de datos)
# ---------------------------------------------------------------------------
def calcular_ice_mensual(
    conn: sqlite3.Connection, consumos: pd.DataFrame, facturas: pd.DataFrame, cfg: ConfigICE
) -> pd.DataFrame:
    """
    Construye la serie mensual del ICE por hogar.
    Para evitar fuga de datos (data leakage), en cada mes `anio_mes`:
      - Los pilares energéticos (1, 2, 3) usan el consumo y factura de ese mes.
      - El pilar de salud de pago (4) usa únicamente el historial acumulado de
        facturas emitidas hasta ese mes inclusive, evaluado al cierre de ese mes.
    """
    # Consulta SQL: Métricas eléctricas mensuales por hogar (filtrando meses con >= 15 días de datos)
    sql_mensual_en = """
        SELECT
            id_service,
            anio_mes,
            COUNT(*) AS horas_mes,
            AVG(cons) AS cons_prom_h,
            AVG(cons) * 720.0 AS cons_mensual_est_kwh,
            SUM(CASE WHEN hora BETWEEN 18 AND 21 THEN cons ELSE 0 END) * 100.0 / SUM(cons) AS pct_pico_18_21,
            SUM(reactive_ex) * 100.0 / SUM(cons) AS ratio_reactiva_ex_pct
        FROM consumos
        GROUP BY id_service, anio_mes
        HAVING COUNT(*) >= 360
        ORDER BY id_service, anio_mes;
    """
    df_en_m = pd.read_sql_query(sql_mensual_en, conn)

    # Percentiles p10 y p95 por hogar-mes
    perc_m = consumos.groupby(["id_service", "anio_mes"])["cons"].agg(
        p10_base=lambda s: float(np.percentile(s, 10)),
        p95_pico=lambda s: float(np.percentile(s, 95)),
    ).reset_index()
    df_en_m = df_en_m.merge(perc_m, on=["id_service", "anio_mes"], how="left")
    df_en_m["factor_carga_p95"] = np.where(df_en_m["p95_pico"] > 0, df_en_m["cons_prom_h"] / df_en_m["p95_pico"], 0.0)

    # Facturas válidas para el cálculo mensual de multa reactiva y salud de pago acumulada
    f_val = facturas[facturas["state"] != "Cancelada"].copy()
    multa_mes = (
        f_val.groupby(["id_service", "anio_mes"])["pct_multa_reactiva"]
        .mean()
        .reset_index()
        .rename(columns={"pct_multa_reactiva": "pct_multa_reactiva_mes"})
    )
    panel = df_en_m.merge(multa_mes, on=["id_service", "anio_mes"], how="left")
    # Si un mes no tiene factura emitida todavía, arrastramos la última multa conocida del hogar
    panel["pct_multa_reactiva_mes"] = (
        panel.groupby("id_service")["pct_multa_reactiva_mes"].ffill().bfill().fillna(0.0)
    )

    # Calculamos el pilar de pago acumulado al cierre de cada mes (sin mirar al futuro)
    registros_pago = []
    for _, fila in panel.iterrows():
        h = fila["id_service"]
        ym = fila["anio_mes"]
        cierre_mes = pd.Period(ym, freq="M").end_time

        # Solo facturas emitidas hasta el cierre de este mes
        hist = f_val[(f_val["id_service"] == h) & (f_val["dt_emision"] <= cierre_mes)]
        if hist.empty:
            registros_pago.append(
                {"pct_puntualidad_acum": 100.0, "dias_atraso_acum_prom": 0.0, "vencidas_al_mes": 0, "pct_mora_int_acum": 0.0}
            )
            continue

        # Facturas ya pagadas a la fecha de cierre del mes
        pagadas_a_cierre = hist[hist["dt_pago"].notna() & (hist["dt_pago"] <= cierre_mes)]
        # Facturas que al cierre de este mes ya estaban vencidas y aún no habían sido pagadas
        vencidas_a_cierre = hist[
            (hist["dt_vencimiento"] <= cierre_mes)
            & (hist["dt_pago"].isna() | (hist["dt_pago"] > cierre_mes))
        ]

        n_pag = len(pagadas_a_cierre)
        n_venc = len(vencidas_a_cierre)
        n_exig = n_pag + n_venc

        if n_exig == 0:
            pct_punt = 100.0
            atraso_prom = 0.0
        else:
            a_tiempo = int((pagadas_a_cierre["dias_atraso_pago"] <= 0).sum())
            pct_punt = (a_tiempo / n_exig) * 100.0
            dias_pag = pagadas_a_cierre["dias_atraso_pago"].clip(lower=0).sum()
            dias_venc = (cierre_mes - vencidas_a_cierre["dt_vencimiento"]).dt.days.clip(lower=0).sum()
            atraso_prom = float((dias_pag + dias_venc) / n_exig)

        pct_int = float(hist["tiene_interes_mora"].mean() * 100.0)
        registros_pago.append(
            {
                "pct_puntualidad_acum": pct_punt,
                "dias_atraso_acum_prom": atraso_prom,
                "vencidas_al_mes": n_venc,
                "pct_mora_int_acum": pct_int,
            }
        )

    panel = pd.concat([panel, pd.DataFrame(registros_pago, index=panel.index)], axis=1)

    # Pilares mensuales con exactamente las mismas fórmulas del consolidado
    panel["pilar_eficiencia"] = (
        0.65 * puntaje_menor_es_mejor(panel["cons_mensual_est_kwh"], optimo=130.0, critico=260.0)
        + 0.35 * puntaje_menor_es_mejor(panel["p10_base"], optimo=0.05, critico=0.20)
    )
    panel["pilar_horario"] = (
        0.60 * puntaje_menor_es_mejor(panel["pct_pico_18_21"], optimo=16.7, critico=32.0)
        + 0.40 * puntaje_mayor_es_mejor(panel["factor_carga_p95"], critico=0.20, optimo=0.55)
    )
    panel["pilar_reactiva"] = (
        0.50 * puntaje_menor_es_mejor(panel["ratio_reactiva_ex_pct"], optimo=5.0, critico=40.0)
        + 0.50 * puntaje_menor_es_mejor(panel["pct_multa_reactiva_mes"], optimo=2.0, critico=30.0)
    )
    s_cart_m = 0.50 * np.clip(100.0 - 25.0 * panel["vencidas_al_mes"], 0.0, 100.0) + 0.50 * (
        100.0 - panel["pct_mora_int_acum"]
    )
    panel["pilar_pago"] = (
        0.40 * panel["pct_puntualidad_acum"]
        + 0.35 * puntaje_menor_es_mejor(panel["dias_atraso_acum_prom"], optimo=0.0, critico=60.0)
        + 0.25 * s_cart_m
    )

    panel["ICE"] = (
        cfg.peso_eficiencia * panel["pilar_eficiencia"]
        + cfg.peso_horario * panel["pilar_horario"]
        + cfg.peso_reactiva * panel["pilar_reactiva"]
        + cfg.peso_pago * panel["pilar_pago"]
    )
    panel["categoria_ICE"] = panel["ICE"].apply(lambda x: clasificar_categoria_ice(x, cfg))
    return panel


# ---------------------------------------------------------------------------
# 5. Visualizaciones del ICE (Ranking, Desglose por pilares y Evolución)
# ---------------------------------------------------------------------------
def graficar_ice(df_cons: pd.DataFrame, df_mensual: pd.DataFrame, cfg: ConfigICE, rutas: RutasProyecto) -> None:
    colores_cat = {
        "Resiliente": "#27ae60",
        "En Transición": "#f39c12",
        "Crítico": "#c0392b",
    }

    # --- Gráfica 6: Ranking ICE (0-100) + Contribución ponderada de los 4 pilares ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), sharey=True)

    y_pos = np.arange(len(df_cons))
    colores_barra = [colores_cat[c] for c in df_cons["categoria_ICE"]]

    # Panel A: Puntaje ICE total y umbrales de las 3 categorías
    ax1.barh(y_pos, df_cons["ICE"], color=colores_barra, edgecolor="#2c3e50", linewidth=0.5)
    ax1.axvline(cfg.umbral_critico, color="#c0392b", linestyle="--", linewidth=1.3, label="Corte Crítico (50)")
    ax1.axvline(cfg.umbral_resiliente, color="#27ae60", linestyle="--", linewidth=1.3, label="Corte Resiliente (75)")
    for i, fila in df_cons.iterrows():
        ax1.text(
            fila["ICE"] + 1.2,
            i,
            f"{fila['ICE']:.1f} ({fila['categoria_ICE']})",
            va="center",
            fontsize=8.3,
            fontweight="bold",
        )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_cons["id_service"])
    ax1.invert_yaxis()
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Puntaje ICE (0 a 100)")
    ax1.set_ylabel("Hogar")
    ax1.set_title("A. Ranking ICE y clasificación en 3 categorías", pad=34)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)

    # Panel B: Aporte ponderado de cada pilar al ICE
    a_ef = cfg.peso_eficiencia * df_cons["pilar_eficiencia"]
    a_ho = cfg.peso_horario * df_cons["pilar_horario"]
    a_re = cfg.peso_reactiva * df_cons["pilar_reactiva"]
    a_pa = cfg.peso_pago * df_cons["pilar_pago"]

    ax2.barh(y_pos, a_ef, color="#2980b9", label="Eficiencia consumo (30%)")
    ax2.barh(y_pos, a_ho, left=a_ef, color="#8e44ad", label="Perfil horario (20%)")
    ax2.barh(y_pos, a_re, left=a_ef + a_ho, color="#16a085", label="Eficiencia reactiva (15%)")
    ax2.barh(y_pos, a_pa, left=a_ef + a_ho + a_re, color="#e67e22", label="Salud de pago (35%)")
    ax2.axvline(cfg.umbral_critico, color="#c0392b", linestyle="--", linewidth=1.0, alpha=0.6)
    ax2.axvline(cfg.umbral_resiliente, color="#27ae60", linestyle="--", linewidth=1.0, alpha=0.6)
    ax2.set_xlim(0, 102)
    ax2.set_xlabel("Puntos aportados por pilar")
    ax2.set_title("B. Composición ponderada del ICE por hogar", pad=34)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.5)

    fig.suptitle("Índice de Consumo Energético (ICE) — Ranking consolidado y desglose por pilares", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(rutas.graficas / "06_ice_ranking_y_pilares.png", bbox_inches="tight")
    plt.close(fig)

    # --- Gráfica 7: Evolución mensual del ICE (ventana común 2025-11 a 2026-09) ---
    m_comun = df_mensual[df_mensual["anio_mes"] >= "2025-11"].copy()
    m_comun = m_comun.merge(df_cons[["id_service", "categoria_ICE"]], on="id_service", suffixes=("", "_final"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Panel A: Promedio mensual del ICE por categoría final
    prom_cat = m_comun.groupby(["anio_mes", "categoria_ICE_final"])["ICE"].mean().reset_index()
    for cat in ["Resiliente", "En Transición", "Crítico"]:
        sub = prom_cat[prom_cat["categoria_ICE_final"] == cat]
        if not sub.empty:
            ax1.plot(sub["anio_mes"], sub["ICE"], marker="o", linewidth=2.4, label=cat, color=colores_cat[cat])
    ax1.axhspan(0, cfg.umbral_critico, color="#c0392b", alpha=0.07)
    ax1.axhspan(cfg.umbral_critico, cfg.umbral_resiliente, color="#f39c12", alpha=0.07)
    ax1.axhspan(cfg.umbral_resiliente, 100, color="#27ae60", alpha=0.07)
    ax1.set_ylim(0, 100)
    ax1.tick_params(axis="x", rotation=45)
    ax1.set_title("A. Trayectoria promedio del ICE por categoría (22 hogares)")
    ax1.set_xlabel("Mes")
    ax1.set_ylabel("ICE promedio (0–100)")
    ax1.legend(title="Categoría consolidada", loc="lower left")

    # Panel B: Casos representativos (mejor, transición, deterioro y crítico)
    casos = [
        df_cons.iloc[0]["id_service"],          # Mejor ICE
        df_cons.iloc[len(df_cons) // 2]["id_service"],  # Mediana (En Transición)
        "H16",                                  # Mora oculta
        "H02",                                  # Crítico nocturno + mora
        "H15",                                  # Crítico prosumer + mora extrema
    ]
    casos = list(dict.fromkeys(casos))  # Sin duplicados preservando orden
    paleta_casos = sns.color_palette("tab10", n_colors=len(casos))
    for idx, h in enumerate(casos):
        sub = m_comun[m_comun["id_service"] == h]
        cat_h = df_cons.loc[df_cons["id_service"] == h, "categoria_ICE"].values[0]
        ax2.plot(sub["anio_mes"], sub["ICE"], marker="o", linewidth=2.1, label=f"{h} ({cat_h})", color=paleta_casos[idx])
    ax2.axhline(cfg.umbral_critico, color="#c0392b", linestyle="--", linewidth=1.1, alpha=0.7)
    ax2.axhline(cfg.umbral_resiliente, color="#27ae60", linestyle="--", linewidth=1.1, alpha=0.7)
    ax2.set_ylim(0, 100)
    ax2.tick_params(axis="x", rotation=45)
    ax2.set_title("B. Evolución mensual de hogares representativos (base para pronóstico)")
    ax2.set_xlabel("Mes")
    ax2.set_ylabel("ICE mensual (0–100)")
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.suptitle("Evolución mensual del ICE (sin fuga de datos) — Ventana común de los 22 hogares", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(rutas.graficas / "07_ice_evolucion_mensual.png", bbox_inches="tight")
    plt.close(fig)

    # --- Gráfica 8: Heatmap diagnóstico de los 4 pilares por hogar ---
    mat = df_cons.set_index("id_service")[["pilar_eficiencia", "pilar_horario", "pilar_reactiva", "pilar_pago", "ICE"]]
    mat.columns = ["Eficiencia\n(30%)", "Horario\n(20%)", "Reactiva\n(15%)", "Salud Pago\n(35%)", "ICE Total"]

    fig, ax = plt.subplots(figsize=(9.5, 9.2))
    sns.heatmap(
        mat,
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        annot=True,
        fmt=".1f",
        linewidths=0.5,
        cbar_kws={"label": "Puntaje (0 = Crítico, 100 = Óptimo)"},
        ax=ax,
    )
    ax.set_title("Diagnóstico ICE por pilar: ¿qué frena exactamente a cada hogar?", pad=14)
    ax.set_ylabel("Hogar (ordenado por ICE)")
    plt.tight_layout()
    plt.savefig(rutas.graficas / "08_ice_diagnostico_pilares.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Ejecución principal
# ---------------------------------------------------------------------------
def main() -> None:
    cfg = ConfigICE()
    rutas = RutasProyecto()
    rutas.preparar_carpetas()
    configurar_estilo()

    conn, consumos, facturas = cargar_datos_en_sqlite(rutas)
    try:
        df_cons = calcular_ice_consolidado(conn, consumos, cfg)
        df_mensual = calcular_ice_mensual(conn, consumos, facturas, cfg)
    finally:
        conn.close()

    # Cruzamos con los grupos de firma eléctrica generados previamente (si existe el CSV)
    ruta_firmas = rutas.tablas / "05_firmas_electricas_grupos.csv"
    if ruta_firmas.exists():
        firmas = pd.read_csv(ruta_firmas)[["id_service", "grupo_firma"]]
        df_cons = df_cons.merge(firmas, on="id_service", how="left")

    # Guardamos las dos tablas oficiales del ICE
    df_cons.round(2).to_csv(rutas.tablas / "ice_consolidado_hogares.csv", index=False)
    df_mensual.round(2).to_csv(rutas.tablas / "ice_evolucion_mensual.csv", index=False)

    # Generamos las 3 gráficas del ICE
    graficar_ice(df_cons, df_mensual, cfg, rutas)

    # Imprimimos resumen limpio en consola
    print("=== DISTRIBUCIÓN DE CATEGORÍAS ICE (N = 22 HOGARES) ===")
    print(df_cons["categoria_ICE"].value_counts().to_string())
    print("\n=== TABLA CONSOLIDADA ICE POR HOGAR ===")
    cols_ver = [
        "id_service",
        "pilar_eficiencia",
        "pilar_horario",
        "pilar_reactiva",
        "pilar_pago",
        "ICE",
        "categoria_ICE",
        "pilar_mas_debil",
    ]
    print(df_cons[cols_ver].round(1).to_string(index=False))
    print(f"\nPanel mensual generado: {len(df_mensual)} filas hogar-mes ({df_mensual['anio_mes'].min()} a {df_mensual['anio_mes'].max()})")


if __name__ == "__main__":
    main()
