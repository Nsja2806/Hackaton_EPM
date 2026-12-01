"""
Análisis Exploratorio de Datos Energéticos - Hackatón EPM
=========================================================
Este script carga los datos del reto en una base de datos SQLite en memoria para
hacer las consultas base con SQL (nivel medio-básico: SELECT, JOIN, GROUP BY,
CASE WHEN) y luego utiliza Python avanzado (pandas, numpy, scikit-learn,
matplotlib/seaborn) para limpiar campos JSON anidados, detectar outliers,
agrupar hogares por firmas eléctricas y generar las tablas y gráficas finales.

Salidas generadas:
    - outputs/tablas/01_top_consumo_hora_pico.csv
    - outputs/tablas/02_top_mora_acumulada.csv
    - outputs/tablas/03_hogares_sin_facturas_vencidas.csv
    - outputs/tablas/04_outliers_importantes.csv
    - outputs/tablas/05_firmas_electricas_grupos.csv
    - outputs/graficas/01_top_consumo_hora_pico.png
    - outputs/graficas/02_top_mora_acumulada.png
    - outputs/graficas/03_hogares_sin_facturas_vencidas.png
    - outputs/graficas/04_outliers_importantes.png
    - outputs/graficas/05_firmas_electricas_grupos.png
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
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. Configuración general de rutas y estilo de gráficas
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RutasProyecto:
    """Centraliza las rutas de entrada y salida del proyecto."""

    raiz: Path = Path(__file__).resolve().parent.parent
    datos: Path = raiz / "data"
    tablas: Path = raiz / "outputs" / "tablas"
    graficas: Path = raiz / "outputs" / "graficas"

    def preparar_carpetas(self) -> None:
        self.tablas.mkdir(parents=True, exist_ok=True)
        self.graficas.mkdir(parents=True, exist_ok=True)


def configurar_estilo_graficas() -> None:
    """Define una paleta sobria y legible para presentaciones de hackatón."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


# ---------------------------------------------------------------------------
# 2. Carga de CSVs, limpieza de JSON y creación de base SQLite en memoria
# ---------------------------------------------------------------------------
def deduplicar_conceptos(cadena_concepts: str) -> list[dict[str, Any]]:
    """
    Limpia la columna `concepts` de facturas.csv.

    Hallazgo previo: en el 100% de las filas la lista de conceptos viene
    repetida exactamente 3 veces seguidas. Si se cumple esa triplicación,
    nos quedamos únicamente con el primer tercio.
    """
    if pd.isna(cadena_concepts):
        return []
    lista = ast.literal_eval(cadena_concepts)
    n = len(lista)
    if n >= 3 and n % 3 == 0:
        tercio = n // 3
        if lista[:tercio] == lista[tercio : 2 * tercio] == lista[2 * tercio :]:
            return lista[:tercio]
    return lista


def extraer_resumen_facturas(df_facturas: pd.DataFrame) -> pd.DataFrame:
    """
    Desempaqueta los conceptos clave de cada factura y calcula días de atraso
    entre la fecha de pago y la fecha de vencimiento.
    """
    df = df_facturas.copy()
    df["dt_emision"] = pd.to_datetime(df["date"])
    df["dt_vencimiento"] = pd.to_datetime(df["date_expiration"])
    df["dt_pago"] = pd.to_datetime(df["date_payment"])
    df["dias_atraso_pago"] = (df["dt_pago"] - df["dt_vencimiento"]).dt.days

    # Extraemos métricas relevantes desde la lista de conceptos ya deduplicada
    registros = []
    for _, fila in df.iterrows():
        conceptos = deduplicar_conceptos(fila["concepts"])
        kwh_activo = 0.0
        cop_activo = 0.0
        cop_reactiva_ex = 0.0
        cop_subsidio = 0.0
        cop_mora = 0.0

        for item in conceptos:
            nombre = item.get("concept", "")
            total = float(item.get("total") or 0.0)
            cantidad = float(item.get("quantity") or 0.0)

            if nombre == "Energía activa":
                kwh_activo += cantidad
                cop_activo += total
            elif nombre == "Energía reactiva en exceso":
                cop_reactiva_ex += total
            elif nombre == "Subsidios":
                cop_subsidio += total
            elif nombre == "Intereses mora":
                cop_mora += total

        # También revisamos el valor máximo reportado en platform_payments (para detectar outliers)
        max_pago_plataforma = np.nan
        if pd.notna(fila["platform_payments"]):
            pagos = ast.literal_eval(fila["platform_payments"])
            if pagos:
                max_pago_plataforma = max(float(p.get("payment_Value") or 0.0) for p in pagos)

        registros.append(
            {
                "kwh_facturado": kwh_activo,
                "cop_energia_activa": cop_activo,
                "cop_reactiva_exceso": cop_reactiva_ex,
                "cop_subsidio": cop_subsidio,
                "cop_intereses_mora": cop_mora,
                "max_pago_plataforma": max_pago_plataforma,
            }
        )

    df_extra = pd.DataFrame(registros, index=df.index)
    df = pd.concat([df, df_extra], axis=1)

    # Porcentaje de la factura que corresponde a multa por reactiva en exceso
    df["pct_multa_reactiva"] = np.where(
        df["payment_value"] > 0,
        (df["cop_reactiva_exceso"] / df["payment_value"]) * 100.0,
        0.0,
    )
    return df


def crear_conexion_sqlite(rutas: RutasProyecto) -> tuple[sqlite3.Connection, dict[str, pd.DataFrame]]:
    """
    Lee los 5 archivos CSV y los registra como tablas en SQLite en memoria
    para poder consultarlos con SQL estándar.
    """
    cuentas = pd.read_csv(rutas.datos / "cuentas.csv")
    consumos = pd.read_csv(rutas.datos / "consumos.csv")
    facturas_raw = pd.read_csv(rutas.datos / "facturas.csv")
    dias_mora = pd.read_csv(rutas.datos / "dias_mora.csv")
    fecha_pago = pd.read_csv(rutas.datos / "fecha_pago.csv")

    # Agregamos columna de hora (0-23) en consumos para facilitar los GROUP BY en SQL
    consumos["dt"] = pd.to_datetime(consumos["date"])
    consumos["hora"] = consumos["dt"].dt.hour

    facturas_limpias = extraer_resumen_facturas(facturas_raw)

    conn = sqlite3.connect(":memory:")
    cuentas.to_sql("cuentas", conn, index=False, if_exists="replace")
    consumos.drop(columns=["dt"]).to_sql("consumos", conn, index=False, if_exists="replace")
    facturas_limpias.drop(
        columns=["concepts", "platform_payments", "dt_emision", "dt_vencimiento", "dt_pago"]
    ).to_sql("facturas", conn, index=False, if_exists="replace")
    dias_mora.to_sql("dias_mora", conn, index=False, if_exists="replace")
    fecha_pago.to_sql("fecha_pago", conn, index=False, if_exists="replace")

    tablas_df = {
        "cuentas": cuentas,
        "consumos": consumos,
        "facturas": facturas_limpias,
        "dias_mora": dias_mora,
        "fecha_pago": fecha_pago,
    }
    return conn, tablas_df


# ---------------------------------------------------------------------------
# 3. Punto 1: Top hogares con más consumo y su hora pico
# ---------------------------------------------------------------------------
def analizar_top_consumo(
    conn: sqlite3.Connection, consumos: pd.DataFrame, rutas: RutasProyecto
) -> pd.DataFrame:
    """
    Usa SQL para calcular el consumo promedio/total por hogar y el perfil por hora,
    luego identifica la hora pico de cada hogar y grafica el Top 10.
    """
    # Consulta SQL 1A: Consumo general por hogar
    sql_consumo_hogar = """
        SELECT
            c.id_service,
            cu.id_account,
            COUNT(*) AS horas_registradas,
            ROUND(AVG(c.cons), 4) AS cons_promedio_kwh_h,
            ROUND(AVG(c.cons) * 720, 2) AS cons_mensual_est_kwh,
            ROUND(SUM(c.cons), 2) AS cons_total_kwh,
            ROUND(MAX(c.cons), 3) AS cons_maximo_puntual_kwh
        FROM consumos c
        INNER JOIN cuentas cu ON c.id_service = cu.id_service
        GROUP BY c.id_service, cu.id_account
        ORDER BY cons_promedio_kwh_h DESC;
    """
    df_resumen = pd.read_sql_query(sql_consumo_hogar, conn)

    # Consulta SQL 1B: Promedio de consumo por hogar y hora del día (0 a 23)
    sql_por_hora = """
        SELECT
            id_service,
            hora,
            ROUND(AVG(cons), 4) AS cons_hora_promedio
        FROM consumos
        GROUP BY id_service, hora
        ORDER BY id_service, hora;
    """
    df_horas = pd.read_sql_query(sql_por_hora, conn)

    # En Python ubicamos exactamente la hora con mayor consumo promedio por hogar
    idx_pico = df_horas.groupby("id_service")["cons_hora_promedio"].idxmax()
    df_pico = df_horas.loc[idx_pico, ["id_service", "hora", "cons_hora_promedio"]].rename(
        columns={"hora": "hora_pico", "cons_hora_promedio": "cons_en_hora_pico_kwh"}
    )

    tabla = (
        df_resumen.merge(df_pico, on="id_service", how="left")
        .sort_values("cons_mensual_est_kwh", ascending=False)
        .reset_index(drop=True)
    )
    tabla["hora_pico_formato"] = tabla["hora_pico"].apply(lambda h: f"{int(h):02d}:00")
    tabla.to_csv(rutas.tablas / "01_top_consumo_hora_pico.csv", index=False)

    # --- Gráfica 1: Top 10 hogares + Heatmap horario ---
    top10 = tabla.head(10).copy()
    matriz_horas = (
        df_horas[df_horas["id_service"].isin(top10["id_service"])]
        .pivot(index="id_service", columns="hora", values="cons_hora_promedio")
        .loc[top10["id_service"]]
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.05, 1.35]}
    )

    # Panel izquierdo: Barras horizontales con etiqueta de hora pico
    colores = sns.color_palette("YlOrRd_r", n_colors=len(top10))
    sns.barplot(
        data=top10,
        y="id_service",
        x="cons_mensual_est_kwh",
        palette=colores,
        hue="id_service",
        legend=False,
        ax=ax1,
    )
    ax1.axvline(130, color="#1f77b4", linestyle="--", linewidth=1.4, label="Umbral subsidio (130 kWh/mes)")
    for i, fila in top10.iterrows():
        ax1.text(
            fila["cons_mensual_est_kwh"] + 3,
            i,
            f"{fila['cons_mensual_est_kwh']:.0f} kWh | Pico {fila['hora_pico_formato']}",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xlim(0, top10["cons_mensual_est_kwh"].max() * 1.46)
    ax1.set_title("Top 10 hogares por consumo mensual estimado", pad=22)
    ax1.set_xlabel("Consumo mensual estimado (kWh/mes)")
    ax1.set_ylabel("Hogar")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)

    # Panel derecho: Mapa de calor por hora del día (00h a 23h)
    sns.heatmap(
        matriz_horas,
        cmap="YlOrRd",
        ax=ax2,
        cbar_kws={"label": "Consumo promedio (kWh/h)"},
        linewidths=0.3,
        linecolor="#f0f0f0",
    )
    ax2.set_title("Perfil horario del Top 10 (¿a qué hora consumen más?)")
    ax2.set_xlabel("Hora del día (0–23h)")
    ax2.set_ylabel("")

    fig.suptitle("1. Top hogares con mayor consumo energético y su hora pico", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(rutas.graficas / "01_top_consumo_hora_pico.png", bbox_inches="tight")
    plt.close(fig)
    return tabla


# ---------------------------------------------------------------------------
# 4. Punto 2: Top hogares con mayor mora acumulada
# ---------------------------------------------------------------------------
def analizar_top_mora(conn: sqlite3.Connection, rutas: RutasProyecto) -> pd.DataFrame:
    """
    Combina dos vistas complementarias usando SQL:
      - Mora activa vencida (dias_mora JOIN fecha_pago, foto al 2026-09-14).
      - Mora histórica acumulada en facturas ya pagadas tarde + intereses de mora.
    """
    sql_mora_activa = """
        SELECT
            fp.id_service,
            COUNT(dm.id_bill) AS facturas_vencidas,
            SUM(dm.days) AS dias_mora_vencida_acum,
            MAX(dm.days) AS max_dias_mora_vencida
        FROM dias_mora dm
        INNER JOIN fecha_pago fp ON dm.id_bill = fp.id_bill
        GROUP BY fp.id_service;
    """
    df_activa = pd.read_sql_query(sql_mora_activa, conn)

    sql_mora_historica = """
        SELECT
            id_service,
            COUNT(*) AS facturas_validas,
            SUM(CASE WHEN state = 'Pagada' AND dias_atraso_pago > 0 THEN 1 ELSE 0 END) AS facturas_pagadas_tarde,
            SUM(CASE WHEN state = 'Pagada' AND dias_atraso_pago > 0 THEN dias_atraso_pago ELSE 0 END) AS dias_atraso_historico_acum,
            ROUND(SUM(cop_intereses_mora), 0) AS total_intereses_mora_cop,
            ROUND(SUM(CASE WHEN state = 'Pendiente' THEN payment_value ELSE 0 END), 0) AS saldo_pendiente_cop
        FROM facturas
        WHERE state != 'Cancelada'
        GROUP BY id_service;
    """
    df_hist = pd.read_sql_query(sql_mora_historica, conn)

    tabla = (
        df_hist.merge(df_activa, on="id_service", how="left")
        .fillna({"facturas_vencidas": 0, "dias_mora_vencida_acum": 0, "max_dias_mora_vencida": 0})
    )
    cols_int = ["facturas_vencidas", "dias_mora_vencida_acum", "max_dias_mora_vencida", "dias_atraso_historico_acum"]
    tabla[cols_int] = tabla[cols_int].astype(int)
    tabla["dias_mora_total_combinado"] = tabla["dias_mora_vencida_acum"] + tabla["dias_atraso_historico_acum"]

    tabla = tabla.sort_values(
        ["dias_mora_vencida_acum", "dias_atraso_historico_acum"], ascending=False
    ).reset_index(drop=True)
    tabla.to_csv(rutas.tablas / "02_top_mora_acumulada.csv", index=False)

    # --- Gráfica 2: Mora vencida actual vs Mora histórica en pagos tardíos ---
    top_vencida = tabla[tabla["dias_mora_vencida_acum"] > 0].head(10).copy()
    top_hist = tabla.sort_values("dias_atraso_historico_acum", ascending=False).head(10).copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Panel A: Días de mora vencida acumulada (dias_mora.csv)
    sns.barplot(
        data=top_vencida,
        y="id_service",
        x="dias_mora_vencida_acum",
        color="#c0392b",
        ax=ax1,
    )
    for i, (_, fila) in enumerate(top_vencida.iterrows()):
        ax1.text(
            fila["dias_mora_vencida_acum"] + 45,
            i,
            f"{fila['dias_mora_vencida_acum']} d ({fila['facturas_vencidas']} fact. | máx {fila['max_dias_mora_vencida']}d)",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xlim(0, top_vencida["dias_mora_vencida_acum"].max() * 1.48)
    ax1.set_title("Top hogares por mora vencida activa (dias_mora.csv)")
    ax1.set_xlabel("Suma acumulada de días vencidos al 2026-09-14")
    ax1.set_ylabel("Hogar")

    # Panel B: Días de atraso acumulados en facturas ya pagadas (facturas.csv)
    sns.barplot(
        data=top_hist,
        y="id_service",
        x="dias_atraso_historico_acum",
        color="#e67e22",
        ax=ax2,
    )
    for i, (_, fila) in enumerate(top_hist.iterrows()):
        ax2.text(
            fila["dias_atraso_historico_acum"] + 8,
            i,
            f"{fila['dias_atraso_historico_acum']} d ({fila['facturas_pagadas_tarde']} pagos tarde | ${fila['total_intereses_mora_cop']:,.0f})",
            va="center",
            fontsize=8.2,
        )
    ax2.set_xlim(0, top_hist["dias_atraso_historico_acum"].max() * 1.55)
    ax2.set_title("Top hogares por atraso histórico acumulado (facturas pagadas tarde)")
    ax2.set_xlabel("Días de atraso acumulados en pagos realizados")
    ax2.set_ylabel("")

    fig.suptitle("2. Diagnóstico de mora acumulada: cartera vencida actual vs. historial de pago tardío", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(rutas.graficas / "02_top_mora_acumulada.png", bbox_inches="tight")
    plt.close(fig)
    return tabla


# ---------------------------------------------------------------------------
# 5. Punto 3: Hogares sin facturas vencidas (al corte) + puntualidad real
# ---------------------------------------------------------------------------
def analizar_sin_vencidas(conn: sqlite3.Connection, rutas: RutasProyecto) -> pd.DataFrame:
    """
    Usa SQL con subconsulta NOT IN para listar los hogares que NO aparecen en
    dias_mora.csv y contrasta ese dato con su historial real de puntualidad.
    """
    sql_sin_vencidas = """
        SELECT
            f.id_service,
            COUNT(*) AS facturas_validas,
            SUM(CASE WHEN f.state = 'Pagada' THEN 1 ELSE 0 END) AS facturas_pagadas,
            SUM(CASE WHEN f.state = 'Pendiente' THEN 1 ELSE 0 END) AS facturas_por_vencer,
            SUM(CASE WHEN f.state = 'Pagada' AND f.dias_atraso_pago <= 0 THEN 1 ELSE 0 END) AS pagadas_a_tiempo,
            SUM(CASE WHEN f.state = 'Pagada' AND f.dias_atraso_pago > 0 THEN 1 ELSE 0 END) AS pagadas_tarde,
            ROUND(AVG(CASE WHEN f.state = 'Pagada' THEN f.dias_atraso_pago END), 1) AS prom_dias_vs_vencimiento,
            ROUND(MAX(CASE WHEN f.state = 'Pagada' THEN f.dias_atraso_pago END), 0) AS max_dias_atraso_hist,
            ROUND(SUM(f.cop_intereses_mora), 0) AS intereses_mora_hist_cop
        FROM facturas f
        WHERE f.state != 'Cancelada'
          AND f.id_service NOT IN (
              SELECT DISTINCT fp.id_service
              FROM dias_mora dm
              INNER JOIN fecha_pago fp ON dm.id_bill = fp.id_bill
          )
        GROUP BY f.id_service
        ORDER BY pagadas_tarde ASC, prom_dias_vs_vencimiento ASC;
    """
    tabla = pd.read_sql_query(sql_sin_vencidas, conn)
    tabla["pct_puntualidad"] = np.round((tabla["pagadas_a_tiempo"] / tabla["facturas_pagadas"]) * 100, 1)
    tabla["pct_tarde"] = np.round(100.0 - tabla["pct_puntualidad"], 1)
    tabla["perfil_real"] = np.where(
        tabla["pct_puntualidad"] >= 70,
        "Buen pagador real",
        np.where(tabla["pct_puntualidad"] >= 45, "Puntualidad mixta", "Mora oculta (paga tarde pero al día hoy)"),
    )
    tabla = tabla.sort_values("pct_puntualidad", ascending=False).reset_index(drop=True)
    tabla.to_csv(rutas.tablas / "03_hogares_sin_facturas_vencidas.csv", index=False)

    # --- Gráfica 3: Barras apiladas de puntualidad histórica en hogares sin vencidas ---
    fig, ax = plt.subplots(figsize=(11, 5.8))
    y_pos = np.arange(len(tabla))

    ax.barh(y_pos, tabla["pct_puntualidad"], color="#27ae60", label="Pagadas a tiempo (<= 0 días)")
    ax.barh(
        y_pos,
        tabla["pct_tarde"],
        left=tabla["pct_puntualidad"],
        color="#f39c12",
        label="Pagadas tarde (> 0 días)",
    )

    for i, fila in tabla.iterrows():
        etiqueta = f"{fila['pct_puntualidad']:.0f}% puntual | prom {fila['prom_dias_vs_vencimiento']:+.1f} d"
        ax.text(101.5, i, etiqueta, va="center", fontsize=8.8, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(tabla["id_service"])
    ax.invert_yaxis()
    ax.set_xlim(0, 142)
    ax.set_xlabel("Porcentaje de facturas pagadas (%)")
    ax.set_ylabel("Hogar (0 facturas vencidas en dias_mora.csv)")
    ax.set_title("3. Hogares sin facturas vencidas al corte: ¿son realmente buenos pagadores?", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)

    plt.tight_layout()
    plt.savefig(rutas.graficas / "03_hogares_sin_facturas_vencidas.png", bbox_inches="tight")
    plt.close(fig)
    return tabla


# ---------------------------------------------------------------------------
# 6. Punto 4: Detección de outliers importantes
# ---------------------------------------------------------------------------
def analizar_outliers(
    consumos: pd.DataFrame, facturas: pd.DataFrame, tabla_mora: pd.DataFrame, rutas: RutasProyecto
) -> pd.DataFrame:
    """
    Construye un tablero de métricas por hogar y detecta anomalías estadísticas
    (regla IQR / Z-score) y de dominio eléctrico/financiero.
    """
    # Métricas eléctricas por hogar
    c = consumos.copy()
    c["es_noche"] = c["hora"].between(0, 5)
    c["es_pico"] = c["hora"].between(18, 21)

    resumen_c = c.groupby("id_service").agg(
        cons_prom=("cons", "mean"),
        cons_max=("cons", "max"),
        ia_max=("ia", "max"),
        injec_total=("injec", "sum"),
        react_ex_pct=("reactive_ex", lambda s: (s.sum() / c.loc[s.index, "cons"].sum()) * 100),
        pct_noche=("cons", lambda s: (s[c.loc[s.index, "es_noche"]].sum() / s.sum()) * 100),
        pct_pico=("cons", lambda s: (s[c.loc[s.index, "es_pico"]].sum() / s.sum()) * 100),
        vb_prom=("vb", "mean"),
        va_prom=("va", "mean"),
    )

    # Métricas de facturación por hogar (sin Cancelada)
    f_val = facturas[facturas["state"] != "Cancelada"]
    resumen_f = f_val.groupby("id_service").agg(
        pct_multa_reactiva=("pct_multa_reactiva", "mean"),
        max_pago_plataforma=("max_pago_plataforma", "max"),
    )

    base = resumen_c.join(resumen_f).join(
        tabla_mora.set_index("id_service")[["facturas_vencidas", "dias_mora_vencida_acum", "max_dias_mora_vencida"]]
    )

    # Catálogo estructurado de outliers detectados (regla IQR + dominio)
    outliers_lista = []

    def registrar(hogar: str, categoria: str, metrica: str, valor: str, referencia: str, impacto: str) -> None:
        outliers_lista.append(
            {
                "id_service": hogar,
                "categoria": categoria,
                "metrica_atipica": metrica,
                "valor_observado": valor,
                "mediana_grupo": referencia,
                "interpretacion_negocio": impacto,
            }
        )

    # 1) Prosumer solar único + mora crónica (H15)
    registrar(
        "H15",
        "Generación + Mora extrema",
        "injec_total / facturas_vencidas",
        f"{base.loc['H15', 'injec_total']:.1f} kWh iny. | {int(base.loc['H15', 'facturas_vencidas'])} fact. venc. ({int(base.loc['H15', 'max_dias_mora_vencida'])}d)",
        "0.0 kWh iny. | 1 fact. venc.",
        "Único autogenerador solar del dataset; acumula 14 facturas vencidas y 85.4% de exceso reactivo.",
    )

    # 2) Multa por energía reactiva en exceso (IQR superior)
    q1, q3 = base["pct_multa_reactiva"].quantile([0.25, 0.75])
    lim_react = q3 + 1.5 * (q3 - q1)
    med_react = base["pct_multa_reactiva"].median()
    for h, fila in base[base["pct_multa_reactiva"] > lim_react].sort_values("pct_multa_reactiva", ascending=False).iterrows():
        registrar(
            h,
            "Penalización reactiva (CREG)",
            "pct_multa_reactiva en factura",
            f"{fila['pct_multa_reactiva']:.1f}% de la factura",
            f"{med_react:.1f}%",
            "Sobrecosto severo por factor multiplicador M en energía reactiva; palanca inmediata de ahorro.",
        )

    # 3) Picos extremos de consumo horario / corriente
    q1_m, q3_m = base["cons_max"].quantile([0.25, 0.75])
    lim_max = q3_m + 1.0 * (q3_m - q1_m)  # Umbral moderado para destacar top picos extremos
    med_max = base["cons_max"].median()
    for h, fila in base[base["cons_max"] >= lim_max].sort_values("cons_max", ascending=False).iterrows():
        registrar(
            h,
            "Pico extremo de potencia",
            "cons_max / ia_max",
            f"{fila['cons_max']:.2f} kWh/h (Ia máx {fila['ia_max']:.1f} A)",
            f"{med_max:.2f} kWh/h",
            "Demanda puntual muy alta (cargas resistivas/motores de arranque alto); riesgo en hora pico.",
        )

    # 4) Consumo nocturno atípico (H02)
    q1_n, q3_n = base["pct_noche"].quantile([0.25, 0.75])
    lim_noche = q3_n + 1.5 * (q3_n - q1_n)
    med_noche = base["pct_noche"].median()
    for h, fila in base[base["pct_noche"] > lim_noche].iterrows():
        registrar(
            h,
            "Hábito horario atípico",
            "pct_consumo_madrugada (00–05h)",
            f"{fila['pct_noche']:.1f}% en madrugada",
            f"{med_noche:.1f}%",
            "Consumo nocturno inusualmente alto (posible equipo continuo, climatización o actividad nocturna).",
        )

    # 5) Pago atípico en platform_payments
    med_pp = base["max_pago_plataforma"].median()
    for h, fila in base[base["max_pago_plataforma"] > 1_000_000].iterrows():
        registrar(
            h,
            "Error/Anomalía de registro",
            "platform_payments (PSE)",
            f"${fila['max_pago_plataforma']:,.0f} COP",
            f"${med_pp:,.0f} COP",
            "Valor de transacción PSE desproporcionado (~265x la factura); requiere limpieza antes de modelar.",
        )

    # 6) Configuración eléctrica diferente (Monofásico 220V vs Bifásico 120V/120V)
    monofasicos = base[base["vb_prom"] == 0].index.tolist()
    registrar(
        ", ".join(monofasicos),
        "Arquitectura eléctrica",
        "Voltaje Va ~220–240V (Vb = 0)",
        f"Va prom: {base.loc[monofasicos, 'va_prom'].mean():.1f} V",
        "Bifásico ~118V / 118V",
        "3 hogares operan en acometida monofásica 220V; no confundir Vb=0 con falla de medición.",
    )

    df_outliers = pd.DataFrame(outliers_lista)
    df_outliers.to_csv(rutas.tablas / "04_outliers_importantes.csv", index=False)

    # --- Gráfica 4: Panel diagnóstico 2x2 de outliers ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (0,0) Consumo máximo vs Ratio de reactiva en exceso
    ax = axes[0, 0]
    sns.scatterplot(
        data=base.reset_index(),
        x="cons_max",
        y="react_ex_pct",
        size="cons_prom",
        sizes=(50, 260),
        color="#2980b9",
        alpha=0.8,
        legend=False,
        ax=ax,
    )
    for h in ["H15", "H13", "H20", "H04", "H02"]:
        ax.annotate(
            h,
            (base.loc[h, "cons_max"], base.loc[h, "react_ex_pct"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontweight="bold",
            color="#c0392b",
        )
    ax.set_title("A. Picos de potencia vs. Exceso de energía reactiva")
    ax.set_xlabel("Consumo máximo puntual (kWh/h)")
    ax.set_ylabel("Reactiva en exceso / Consumo activo (%)")

    # (0,1) Multa de reactiva en factura (%): destaca H22, H15, H07
    ax = axes[0, 1]
    top_r = base.sort_values("pct_multa_reactiva", ascending=False).head(8).reset_index()
    colores_r = ["#c0392b" if v > lim_react else "#7f8c8d" for v in top_r["pct_multa_reactiva"]]
    sns.barplot(data=top_r, x="id_service", y="pct_multa_reactiva", palette=colores_r, hue="id_service", legend=False, ax=ax)
    ax.axhline(lim_react, color="#c0392b", linestyle="--", linewidth=1.2, label=f"Umbral IQR ({lim_react:.1f}%)")
    ax.set_title("B. Outliers en peso de multa por reactiva en factura")
    ax.set_xlabel("Hogar")
    ax.set_ylabel("% promedio de la factura en multa reactiva")
    ax.legend()

    # (1,0) Consumo nocturno vs Consumo en pico (destaca H02 y H15)
    ax = axes[1, 0]
    sns.scatterplot(
        data=base.reset_index(),
        x="pct_pico",
        y="pct_noche",
        s=110,
        color="#8e44ad",
        alpha=0.85,
        ax=ax,
    )
    for h in ["H02", "H15", "H07", "H16", "H12"]:
        ax.annotate(
            h,
            (base.loc[h, "pct_pico"], base.loc[h, "pct_noche"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontweight="bold",
            color="#c0392b" if h in {"H02", "H15"} else "#2c3e50",
        )
    ax.axhline(lim_noche, color="#c0392b", linestyle="--", linewidth=1.1, label=f"Umbral IQR noche ({lim_noche:.1f}%)")
    ax.set_title("C. Hábitos extremos: consumo en pico (18–21h) vs. madrugada (0–5h)")
    ax.set_xlabel("% consumo en hora pico (18–21h)")
    ax.set_ylabel("% consumo en madrugada (00–05h)")
    ax.legend()

    # (1,1) Facturas vencidas vs Máximo días en mora (destaca H15 y H02)
    ax = axes[1, 1]
    sns.scatterplot(
        data=base.reset_index(),
        x="facturas_vencidas",
        y="max_dias_mora_vencida",
        s=120,
        color="#d35400",
        alpha=0.85,
        ax=ax,
    )
    for h in ["H15", "H02", "H21", "H20", "H22"]:
        ax.annotate(
            h,
            (base.loc[h, "facturas_vencidas"], base.loc[h, "max_dias_mora_vencida"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontweight="bold",
            color="#c0392b" if h in {"H15", "H02"} else "#2c3e50",
        )
    ax.set_title("D. Severidad de mora vencida (cantidad vs. antigüedad)")
    ax.set_xlabel("Número de facturas vencidas")
    ax.set_ylabel("Máximo de días en mora")

    fig.suptitle("4. Mapa diagnóstico de outliers importantes (eléctricos y de pago)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(rutas.graficas / "04_outliers_importantes.png", bbox_inches="tight")
    plt.close(fig)
    return df_outliers


# ---------------------------------------------------------------------------
# 7. Punto 5: Inferencia de en qué se gasta la energía por firmas eléctricas
# ---------------------------------------------------------------------------
def analizar_firmas_electricas(consumos: pd.DataFrame, rutas: RutasProyecto) -> pd.DataFrame:
    """
    Como no hay submedición por electrodoméstico, inferimos el tipo de uso
    mediante variables físicas del medidor inteligente y agrupamos con K-Means:
      - ratio_base (p10 / media): carga siempre encendida (nevera, router, standby).
      - ratio_inductivo (reactive_in / cons): motores y compresores (neveras, lavadoras, ventiladores).
      - ratio_capacitivo (reactive_cap / cons): electrónica, LEDs, cargadores, fuentes conmutadas.
      - indice_picos ((p95 - p10) / media): cargas intermitentes/resistivas (ducha, estufa, plancha).
      - pct_noche y pct_pico: franja dominante de uso.
    """
    c = consumos.copy()
    c["es_noche"] = c["hora"].between(0, 5)
    c["es_pico"] = c["hora"].between(18, 21)

    firmas = c.groupby("id_service").agg(
        cons_prom=("cons", "mean"),
        p10_base=("cons", lambda s: np.percentile(s, 10)),
        p95_pico=("cons", lambda s: np.percentile(s, 95)),
        injec_total=("injec", "sum"),
        ratio_inductivo=("reactive_in", lambda s: s.sum() / c.loc[s.index, "cons"].sum()),
        ratio_capacitivo=("reactive_cap", lambda s: s.sum() / c.loc[s.index, "cons"].sum()),
        pct_noche=("cons", lambda s: (s[c.loc[s.index, "es_noche"]].sum() / s.sum()) * 100),
        pct_pico=("cons", lambda s: (s[c.loc[s.index, "es_pico"]].sum() / s.sum()) * 100),
    )
    firmas["ratio_base_standby"] = firmas["p10_base"] / firmas["cons_prom"]
    firmas["indice_picos_resistivos"] = (firmas["p95_pico"] - firmas["p10_base"]) / firmas["cons_prom"]

    # Separamos H15 como grupo propio (Prosumer Solar) para que no distorsione el K-Means
    es_prosumer = firmas["injec_total"] > 0
    df_no_prosumer = firmas[~es_prosumer].copy()

    features_cluster = [
        "ratio_base_standby",
        "ratio_inductivo",
        "ratio_capacitivo",
        "indice_picos_resistivos",
        "pct_noche",
        "pct_pico",
    ]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_no_prosumer[features_cluster])

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=20)
    df_no_prosumer["cluster_id"] = kmeans.fit_predict(X_scaled)

    # Etiquetamos automáticamente cada clúster según su firma física dominante
    centros = df_no_prosumer.groupby("cluster_id")[features_cluster].mean()
    etiquetas_cluster: dict[int, tuple[str, str]] = {}
    usados: set[int] = set()

    # 1. Mayor carga nocturna + inductiva
    cid_noche = int(centros["pct_noche"].idxmax())
    etiquetas_cluster[cid_noche] = (
        "G1: Carga Nocturna e Inductiva",
        "Equipos con motor/compresor en madrugada (refrigeración intensiva, ventilación o actividad nocturna)",
    )
    usados.add(cid_noche)

    # 2. Mayor carga inductiva (motores/compresores) entre los restantes
    restantes = centros.drop(index=list(usados))
    cid_ind = int(restantes["ratio_inductivo"].idxmax())
    etiquetas_cluster[cid_ind] = (
        "G2: Carga Inductiva y Base Alta",
        "Motores/compresores frecuentes (neveras antiguas, lavadoras, ventilación) y consumo base elevado",
    )
    usados.add(cid_ind)

    # 3. Mayor índice de picos resistivos en hora pico entre los restantes
    restantes = centros.drop(index=list(usados))
    cid_pico = int(restantes["indice_picos_resistivos"].idxmax())
    etiquetas_cluster[cid_pico] = (
        "G3: Picos Resistivos en Hora Pico",
        "Cargas térmicas intermitentes en 18–21h (ducha eléctrica, estufa, plancha, microondas)",
    )
    usados.add(cid_pico)

    # 4. El clúster restante: consumo mixto/equilibrado
    cid_mix = [int(i) for i in centros.index if int(i) not in usados][0]
    etiquetas_cluster[cid_mix] = (
        "G4: Uso Doméstico Mixto / Base Moderada",
        "Combinación equilibrada de refrigeración, iluminación y electrodomésticos cotidianos",
    )

    df_no_prosumer["grupo_firma"] = df_no_prosumer["cluster_id"].map(lambda k: etiquetas_cluster[k][0])
    df_no_prosumer["inferencia_uso_energia"] = df_no_prosumer["cluster_id"].map(lambda k: etiquetas_cluster[k][1])

    # Reintegramos a H15 como G5
    df_prosumer = firmas[es_prosumer].copy()
    df_prosumer["cluster_id"] = 4
    df_prosumer["grupo_firma"] = "G5: Prosumer Solar + Alta Reactiva"
    df_prosumer["inferencia_uso_energia"] = (
        "Autogeneración diurna con inyección a red, consumo neto concentrado en noche/pico y alta reactiva de inversor"
    )

    resultado = pd.concat([df_no_prosumer, df_prosumer]).reset_index()
    resultado = resultado.sort_values(["grupo_firma", "cons_prom"], ascending=[True, False]).reset_index(drop=True)

    # Guardamos tabla detallada por hogar y también un resumen por grupo en el mismo CSV ordenado
    cols_salida = [
        "id_service",
        "grupo_firma",
        "cons_prom",
        "ratio_base_standby",
        "ratio_inductivo",
        "ratio_capacitivo",
        "indice_picos_resistivos",
        "pct_noche",
        "pct_pico",
        "inferencia_uso_energia",
    ]
    resultado[cols_salida].round(3).to_csv(rutas.tablas / "05_firmas_electricas_grupos.csv", index=False)

    # --- Gráfica 5: Perfil normalizado por grupo + Mapa de firmas por hogar ---
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.15, 1.25]}
    )

    # Panel A: Heatmap de firmas normalizadas (Z-score) por grupo
    resumen_grupos = resultado.groupby("grupo_firma")[features_cluster].mean()
    z_grupos = (resumen_grupos - resumen_grupos.mean()) / resumen_grupos.std(ddof=0)
    z_grupos.columns = [
        "Carga base\n(standby)",
        "Inductiva\n(motores)",
        "Capacitiva\n(electrónica)",
        "Picos\n(térmicos)",
        "% Noche\n(0–5h)",
        "% Pico\n(18–21h)",
    ]
    sns.heatmap(
        z_grupos,
        cmap="RdBu_r",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        ax=ax1,
        cbar_kws={"label": "Desviación respecto al promedio (Z-score)"},
    )
    ax1.set_title("A. Huella eléctrica promedio por grupo (Z-score)")
    ax1.set_xlabel("Indicador físico del medidor")
    ax1.set_ylabel("")

    # Panel B: Mapa Inductiva vs Índice de picos resistivos coloreado por grupo (mejor separación visual)
    sns.scatterplot(
        data=resultado,
        x="ratio_inductivo",
        y="indice_picos_resistivos",
        hue="grupo_firma",
        size="cons_prom",
        sizes=(80, 300),
        palette="Set2",
        edgecolor="#2c3e50",
        linewidth=0.7,
        ax=ax2,
    )
    for _, fila in resultado.iterrows():
        ax2.annotate(
            fila["id_service"],
            (fila["ratio_inductivo"], fila["indice_picos_resistivos"]),
            xytext=(5, 3),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
        )
    ax2.set_title("B. Mapa de firmas por hogar: motores (inductiva) vs. picos térmicos")
    ax2.set_xlabel("Ratio Inductivo (reactive_in / cons) → Motores y compresores")
    ax2.set_ylabel("Índice de Picos ((p95 - p10) / media) → Cargas térmicas / intermitentes")
    ax2.legend(title="Grupo de firma eléctrica", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    fig.suptitle("5. Inferencia del uso de energía mediante agrupación de firmas eléctricas", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(rutas.graficas / "05_firmas_electricas_grupos.png", bbox_inches="tight")
    plt.close(fig)
    return resultado


# ---------------------------------------------------------------------------
# 8. Ejecución principal
# ---------------------------------------------------------------------------
def main() -> None:
    rutas = RutasProyecto()
    rutas.preparar_carpetas()
    configurar_estilo_graficas()

    conn, dfs = crear_conexion_sqlite(rutas)
    try:
        t1 = analizar_top_consumo(conn, dfs["consumos"], rutas)
        t2 = analizar_top_mora(conn, rutas)
        t3 = analizar_sin_vencidas(conn, rutas)
        t4 = analizar_outliers(dfs["consumos"], dfs["facturas"], t2, rutas)
        t5 = analizar_firmas_electricas(dfs["consumos"], rutas)
    finally:
        conn.close()

    print("=== RESUMEN DE EJECUCIÓN ===")
    print(f"1. Top consumo (Top 5):\n{t1[['id_service', 'cons_mensual_est_kwh', 'hora_pico_formato', 'cons_en_hora_pico_kwh']].head(5).to_string(index=False)}\n")
    print(f"2. Top mora vencida (Top 5):\n{t2[['id_service', 'facturas_vencidas', 'dias_mora_vencida_acum', 'dias_atraso_historico_acum', 'total_intereses_mora_cop']].head(5).to_string(index=False)}\n")
    print(f"3. Hogares sin facturas vencidas ({len(t3)} hogares):\n{t3[['id_service', 'facturas_pagadas', 'pct_puntualidad', 'prom_dias_vs_vencimiento', 'perfil_real']].to_string(index=False)}\n")
    print(f"4. Outliers importantes ({len(t4)} hallazgos):\n{t4[['id_service', 'categoria', 'valor_observado']].to_string(index=False)}\n")
    resumen_g = t5.groupby("grupo_firma").agg(
        hogares=("id_service", lambda s: ", ".join(s)),
        n=("id_service", "count"),
        cons_mensual_prom=("cons_prom", lambda s: round(s.mean() * 720, 1)),
    )
    print(f"5. Grupos de firmas eléctricas:\n{resumen_g.to_string()}\n")
    print(f"Tablas guardadas en: {rutas.tablas}")
    print(f"Gráficas guardadas en: {rutas.graficas}")


if __name__ == "__main__":
    main()
