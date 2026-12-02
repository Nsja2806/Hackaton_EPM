"""
Rutas Personalizadas para el Fenómeno del Niño y Portafolio EPM - Hackatón EPM
==============================================================================
Integra los 3 bloques previos del proyecto:
    1. Diagnóstico de firmas eléctricas (G1–G5) -> `05_firmas_electricas_grupos.csv`
    2. Índice de Consumo Energético (ICE 0–100) -> `ice_consolidado_hogares.csv`
    3. Pronóstico Multi-Salida de la GRU        -> `gru_predicciones_test.csv`

Simula para los 22 hogares dos escenarios del Fenómeno del Niño (duración 6 meses):
    - Escenario Niño SIN ruta: supuestos de +25% en tarifa y +8% en demanda,
      además de mayor estrés de liquidez en hogares ya vulnerables.
    - Escenario Niño CON ruta personalizada: aplicación de acciones técnicas y financieras
      específicas según categoría ICE + pilar más débil + grupo de firma eléctrica.

Finalmente mapea cada ruta a productos concretos del portafolio EPM.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------------------------
# 1. Configuración de parámetros regulatorios, de simulación y rutas
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ConfigSimulacionNino:
    # Pesos existentes del ICE
    w_eficiencia: float = 0.30
    w_horario: float = 0.20
    w_reactiva: float = 0.15
    w_pago: float = 0.35

    # Parámetros tarifarios de simulación; no son tarifas verificadas para cada hogar.
    tarifa_base_cop_kwh: float = 782.0
    tarifa_reactiva_base_cop: float = 590.0
    alumbrado_cop: float = 4800.0
    umbral_subsidio_kwh: float = 130.0
    pct_subsidio_estrato3: float = 0.15

    # Supuestos de estrés establecidos para el escenario (no son observaciones)
    alza_tarifa_nino: float = 0.25           # +25% en tarifa
    alza_demanda_nino: float = 0.08          # +8% consumo por calor/uso intensivo
    meses_nino: int = 6                      # Horizonte de simulación (6 meses)


@dataclass(frozen=True)
class RutasProyecto:
    raiz: Path = Path(__file__).resolve().parent.parent
    datos: Path = raiz / "data"
    tablas: Path = raiz / "outputs" / "tablas"
    graficas: Path = raiz / "outputs" / "graficas"


def configurar_graficas() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


# ---------------------------------------------------------------------------
# 2. Funciones de puntaje ICE y cálculo de factura Estrato 3 (CREG)
# ---------------------------------------------------------------------------
def puntaje_menor_mejor(x: float, optimo: float, critico: float) -> float:
    return float(np.clip(100.0 * (critico - x) / (critico - optimo), 0.0, 100.0))


def puntaje_mayor_mejor(x: float, critico: float, optimo: float) -> float:
    return float(np.clip(100.0 * (x - critico) / (optimo - critico), 0.0, 100.0))


def clasificar_ice(ice: float) -> str:
    if ice < 50.0:
        return "Crítico"
    if ice < 75.0:
        return "En Transición"
    return "Resiliente"


def calcular_factura_estrato3(
    kwh_mes: float,
    react_ex_mes: float,
    tarifa_kwh: float,
    tarifa_react: float,
    cfg: ConfigSimulacionNino,
) -> tuple[float, float]:
    """
    Calcula una factura mensual estimada en COP usando los parámetros configurados
    para el escenario tipo Estrato 3. Retorna (valor_factura_cop, pct_multa_reactiva).
    """
    costo_activo = kwh_mes * tarifa_kwh
    kwh_subsidiados = min(kwh_mes, cfg.umbral_subsidio_kwh)
    subsidio = kwh_subsidiados * tarifa_kwh * cfg.pct_subsidio_estrato3
    multa_reactiva = react_ex_mes * tarifa_react
    total = max(costo_activo - subsidio + multa_reactiva + cfg.alumbrado_cop, 0.0)
    pct_multa = (multa_reactiva / total * 100.0) if total > 0 else 0.0
    return total, pct_multa


# ---------------------------------------------------------------------------
# 3. Integración con SQL de ICE + Firmas + Pronóstico GRU
# ---------------------------------------------------------------------------
def cargar_base_integrada(rutas: RutasProyecto) -> pd.DataFrame:
    """
    Usa SQLite para cruzar las 3 tablas maestras generadas en fases anteriores:
    ICE consolidado, grupos de firma eléctrica y pronóstico horario de la GRU.
    """
    ice = pd.read_csv(rutas.tablas / "ice_consolidado_hogares.csv")
    firmas = pd.read_csv(rutas.tablas / "05_firmas_electricas_grupos.csv")
    pred_gru = pd.read_csv(rutas.tablas / "gru_predicciones_test.csv")

    conn = sqlite3.connect(":memory:")
    ice.to_sql("ice", conn, index=False, if_exists="replace")
    firmas.to_sql("firmas", conn, index=False, if_exists="replace")
    pred_gru.to_sql("pred_gru", conn, index=False, if_exists="replace")

    # Consulta SQL: resumimos la curva horaria proyectada por la GRU a escala mensual (720h)
    sql_gru_mensual = """
        SELECT
            id_service,
            AVG(cons_gru) * 720.0 AS gru_kwh_mes,
            AVG(react_gru) * 720.0 AS gru_react_ex_mes,
            SUM(CASE WHEN hora BETWEEN 18 AND 21 THEN cons_gru ELSE 0 END) * 100.0
                / NULLIF(SUM(cons_gru), 0) AS gru_pct_pico_18_21
        FROM pred_gru
        GROUP BY id_service;
    """
    df_gru_m = pd.read_sql_query(sql_gru_mensual, conn)

    # Cruce SQL final de las 3 fuentes
    sql_maestra = """
        SELECT
            i.id_service,
            i.ICE AS ice_actual,
            i.categoria_ICE AS categoria_actual,
            i.pilar_eficiencia,
            i.pilar_horario,
            i.pilar_reactiva,
            i.pilar_pago,
            i.pilar_mas_debil,
            i.cons_mensual_est_kwh,
            i.p10_base,
            i.factor_carga_p95,
            i.pct_pico_18_21,
            i.ratio_reactiva_ex_pct,
            i.pct_multa_reactiva_prom,
            i.facturas_vencidas,
            f.grupo_firma,
            f.inferencia_uso_energia,
            g.gru_kwh_mes,
            g.gru_react_ex_mes,
            g.gru_pct_pico_18_21
        FROM ice i
        INNER JOIN firmas f ON i.id_service = f.id_service
        INNER JOIN (
            SELECT
                id_service,
                AVG(cons_gru) * 720.0 AS gru_kwh_mes,
                AVG(react_gru) * 720.0 AS gru_react_ex_mes,
                SUM(CASE WHEN hora BETWEEN 18 AND 21 THEN cons_gru ELSE 0 END) * 100.0
                    / NULLIF(SUM(cons_gru), 0) AS gru_pct_pico_18_21
            FROM pred_gru
            GROUP BY id_service
        ) g ON i.id_service = g.id_service
        ORDER BY i.ICE ASC;
    """
    df = pd.read_sql_query(sql_maestra, conn)
    conn.close()
    _ = df_gru_m  # mantenido para claridad de trazabilidad
    return df


# ---------------------------------------------------------------------------
# 4. Definición de Rutas Personalizadas y Portafolio Oficial EPM (desde CSV)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DefinicionRuta:
    codigo: str
    nombre: str
    prioridad: str
    acciones_hogar: str
    codigos_portafolio_csv: tuple[str, ...]  # Códigos del portafolio.csv
    nuevo_servicio_propuesto: str            # Servicio digital nuevo propuesto por el equipo
    # Supuestos de impacto técnico/financiero al construir el escenario con ruta
    red_consumo: float          # Ej. 0.12 = reduce consumo mensual en 12%
    red_base_p10: float         # Ej. 0.20 = reduce consumo vampiro p10 en 20%
    red_pico_rel: float         # Ej. 0.18 = reduce participación en pico 18-21h
    mejora_fc: float            # Ej. 0.05 = mejora absoluta en factor de carga
    red_reactiva: float         # Ej. 0.65 = reduce reactiva en exceso en 65%
    mejora_pilar_pago: float    # Ej. +25 pts en pilar de salud de pago


NUEVO_SERVICIO_APP = (
    "App EPM con Reporte e Indicador de Consumo (ICE 0–100): seguimiento mensual del ICE, "
    "alerta temprana antes de cruzar 130 kWh/mes, avisos de hora pico (18–21h) y alertas de multa reactiva/pago."
)

CATALOGO_RUTAS: dict[str, DefinicionRuta] = {
    "R1": DefinicionRuta(
        codigo="R1",
        nombre="Choque Técnico-Comercial Prosumer",
        prioridad="1 - Urgente (Caso Especial)",
        acciones_hogar="Almacenar excedentes solares diurnos para cubrir picos 18–21h, revisar red interna/inversor (reducción supuesta del 75% en reactiva) y controlar cartera.",
        codigos_portafolio_csv=("SOLAR_BATERIAS", "EPM_A_TU_PUERTA", "PREPAGO"),
        nuevo_servicio_propuesto=NUEVO_SERVICIO_APP,
        red_consumo=0.05,
        red_base_p10=0.00,
        red_pico_rel=0.22,
        mejora_fc=0.06,
        red_reactiva=0.75,
        mejora_pilar_pago=45.0,
    ),
    "R2": DefinicionRuta(
        codigo="R2",
        nombre="Rescate Financiero y Desactivación de Multa Reactiva",
        prioridad="1 - Urgente (Choque)",
        acciones_hogar="Controlar gasto con prepago para frenar mora, revisar equipos inductivos/red interna (Factor M hasta 41.5%) y diagnosticar fugas nocturnas.",
        codigos_portafolio_csv=("PREPAGO", "EPM_A_TU_PUERTA", "EFICIENCIA"),
        nuevo_servicio_propuesto=NUEVO_SERVICIO_APP,
        red_consumo=0.12,
        red_base_p10=0.20,
        red_pico_rel=0.10,
        mejora_fc=0.04,
        red_reactiva=0.65,
        mejora_pilar_pago=35.0,
    ),
    "R3": DefinicionRuta(
        codigo="R3",
        nombre="Blindaje de Subsidio (130 kWh) y Eficiencia de Motores",
        prioridad="2 - Alta (Optimización de Consumo)",
        acciones_hogar="Diagnóstico profundo de consumo alto (>150 kWh) y standby (p10), mantenimiento de neveras/motores (G2) y opción solar para mayores consumos.",
        codigos_portafolio_csv=("EFICIENCIA", "EPM_A_TU_PUERTA", "SOLAR"),
        nuevo_servicio_propuesto=NUEVO_SERVICIO_APP,
        red_consumo=0.16,
        red_base_p10=0.25,
        red_pico_rel=0.12,
        mejora_fc=0.05,
        red_reactiva=0.40,
        mejora_pilar_pago=12.0,
    ),
    "R4": DefinicionRuta(
        codigo="R4",
        nombre="Desplazamiento de Hora Pico (18–21h)",
        prioridad="2 - Media-Alta (Gestión de Demanda)",
        acciones_hogar="Participar en respuesta a la demanda (VPP) sin instalar paneles y diagnóstico técnico para trasladar cargas térmicas (ducha, plancha) fuera de 18–21h.",
        codigos_portafolio_csv=("SOLAR_COMUNITARIA", "EFICIENCIA"),
        nuevo_servicio_propuesto=NUEVO_SERVICIO_APP,
        red_consumo=0.09,
        red_base_p10=0.10,
        red_pico_rel=0.22,
        mejora_fc=0.07,
        red_reactiva=0.35,
        mejora_pilar_pago=8.0,
    ),
    "R5": DefinicionRuta(
        codigo="R5",
        nombre="Prevención de Mora Oculta y Alivio de Liquidez",
        prioridad="2 - Alta (Blindaje Financiero)",
        acciones_hogar="Migrar a control de gasto prepago para ayudar a reducir el riesgo de intereses de mora y vincular a solar comunitaria sin inversión inicial.",
        codigos_portafolio_csv=("PREPAGO", "SOLAR_COMUNITARIA"),
        nuevo_servicio_propuesto=NUEVO_SERVICIO_APP,
        red_consumo=0.06,
        red_base_p10=0.10,
        red_pico_rel=0.10,
        mejora_fc=0.03,
        red_reactiva=0.25,
        mejora_pilar_pago=28.0,
    ),
    "R6": DefinicionRuta(
        codigo="R6",
        nombre="Fidelización y Reto Resiliente",
        prioridad="3 - Preventiva (Mantenimiento)",
        acciones_hogar="Integrar a programas de respuesta a la demanda (VPP) por su alta disciplina energética y mantenimiento preventivo de electrodomésticos/red interna.",
        codigos_portafolio_csv=("SOLAR_COMUNITARIA", "EPM_A_TU_PUERTA"),
        nuevo_servicio_propuesto=NUEVO_SERVICIO_APP,
        red_consumo=0.05,
        red_base_p10=0.08,
        red_pico_rel=0.08,
        mejora_fc=0.02,
        red_reactiva=0.25,
        mejora_pilar_pago=5.0,
    ),
}


def cargar_portafolio_oficial(rutas: RutasProyecto) -> dict[str, str]:
    """
    Lee `data/portafolio.csv` vía SQLite y valida que cada ruta tenga
    al menos 2 productos oficiales registrados en el archivo.
    """
    df_port = pd.read_csv(rutas.datos / "portafolio.csv")
    conn = sqlite3.connect(":memory:")
    df_port.to_sql("portafolio_epm", conn, index=False, if_exists="replace")
    df_q = pd.read_sql_query("SELECT codigo, producto FROM portafolio_epm ORDER BY codigo;", conn)
    conn.close()

    mapa = dict(zip(df_q["codigo"], df_q["producto"]))
    for cod_ruta, definicion in CATALOGO_RUTAS.items():
        assert len(definicion.codigos_portafolio_csv) >= 2, f"La ruta {cod_ruta} debe tener mínimo 2 productos del CSV"
        for cod_prod in definicion.codigos_portafolio_csv:
            assert cod_prod in mapa, f"Producto {cod_prod} no existe en portafolio_epm.csv"
    return mapa


def asignar_ruta_hogar(fila: pd.Series) -> DefinicionRuta:
    """
    Regla determinística y transparente que combina:
      1) Grupo de firma eléctrica (G5 Prosumer -> R1)
      2) Categoría ICE + pilar más débil + severidad de reactiva/mora
    """
    if "G5" in str(fila["grupo_firma"]):
        return CATALOGO_RUTAS["R1"]

    if fila["categoria_actual"] == "Resiliente":
        # Si ya es resiliente pero su pilar débil es consumo (>130 kWh como H18) o pico (H12)
        if fila["cons_mensual_est_kwh"] > 150:
            return CATALOGO_RUTAS["R3"]
        if fila["pilar_mas_debil"] == "Perfil horario (picos)":
            return CATALOGO_RUTAS["R4"]
        return CATALOGO_RUTAS["R6"]

    # Críticos o en alerta severa por mora/reactiva
    if fila["pilar_pago"] < 20 or fila["pilar_reactiva"] < 35:
        return CATALOGO_RUTAS["R2"]

    if fila["pilar_mas_debil"] == "Eficiencia de consumo":
        return CATALOGO_RUTAS["R3"]

    if fila["pilar_mas_debil"] == "Perfil horario (picos)":
        return CATALOGO_RUTAS["R4"]

    if fila["pilar_mas_debil"] == "Salud de pago":
        return CATALOGO_RUTAS["R5"]

    return CATALOGO_RUTAS["R2"]


# ---------------------------------------------------------------------------
# 5. Simulación de escenarios Fenómeno del Niño (SIN ruta vs. CON ruta)
# ---------------------------------------------------------------------------
def simular_escenarios(
    df: pd.DataFrame, mapa_portafolio: dict[str, str], cfg: ConfigSimulacionNino
) -> pd.DataFrame:
    """
    Usa las predicciones horarias de 24 horas disponibles en test para estimar una
    línea base mensual (media horaria * 720), aplica el escenario Niño sin ruta y
    luego con ruta personalizada, y recalcula ICE y factura para ambos casos.
    Los cambios atribuibles a rutas son supuestos de escenario, no ahorros medidos.
    """
    tarifa_nino = cfg.tarifa_base_cop_kwh * (1.0 + cfg.alza_tarifa_nino)
    tarifa_react_nino = cfg.tarifa_reactiva_base_cop * (1.0 + cfg.alza_tarifa_nino)

    registros = []
    for _, f in df.iterrows():
        ruta = asignar_ruta_hogar(f)

        # Base mensual proyectada por la GRU (kWh/mes y kVArh/mes)
        kwh_base_gru = float(f["gru_kwh_mes"])
        react_base_gru = float(f["gru_react_ex_mes"])
        pico_base_gru = float(f["gru_pct_pico_18_21"])

        # --- ESCENARIO 1: Fenómeno del Niño SIN RUTA ---
        kwh_sin = kwh_base_gru * (1.0 + cfg.alza_demanda_nino)
        p10_sin = float(f["p10_base"]) * (1.0 + cfg.alza_demanda_nino)
        pico_sin = min(pico_base_gru * 1.05, 45.0)
        fc_sin = max(float(f["factor_carga_p95"]) - 0.02, 0.10)
        react_sin = react_base_gru * (1.0 + cfg.alza_demanda_nino)
        ratio_react_sin = (react_sin / max(kwh_sin, 1e-4)) * 100.0

        fac_sin, pct_multa_sin = calcular_factura_estrato3(
            kwh_sin, react_sin, tarifa_nino, tarifa_react_nino, cfg
        )

        # Estrés de pago en El Niño sin ruta (los ya vulnerables sufren más el alza tarifaria)
        penal_liquidez = 10.0 if f["pilar_pago"] < 60 else (5.0 if kwh_sin > 130 else 2.0)
        p4_sin = float(np.clip(f["pilar_pago"] - penal_liquidez, 0.0, 100.0))

        p1_sin = 0.65 * puntaje_menor_mejor(kwh_sin, 130.0, 260.0) + 0.35 * puntaje_menor_mejor(p10_sin, 0.05, 0.20)
        p2_sin = 0.60 * puntaje_menor_mejor(pico_sin, 16.7, 32.0) + 0.40 * puntaje_mayor_mejor(fc_sin, 0.20, 0.55)
        p3_sin = 0.50 * puntaje_menor_mejor(ratio_react_sin, 5.0, 40.0) + 0.50 * puntaje_menor_mejor(pct_multa_sin, 2.0, 30.0)
        ice_sin = (
            cfg.w_eficiencia * p1_sin
            + cfg.w_horario * p2_sin
            + cfg.w_reactiva * p3_sin
            + cfg.w_pago * p4_sin
        )

        # --- ESCENARIO 2: Fenómeno del Niño CON RUTA PERSONALIZADA ---
        kwh_con = kwh_sin * (1.0 - ruta.red_consumo)
        p10_con = p10_sin * (1.0 - ruta.red_base_p10)
        pico_con = max(pico_sin * (1.0 - ruta.red_pico_rel), 15.0)
        fc_con = min(fc_sin + ruta.mejora_fc, 0.65)
        react_con = react_sin * (1.0 - ruta.red_reactiva)
        ratio_react_con = (react_con / max(kwh_con, 1e-4)) * 100.0

        fac_con, pct_multa_con = calcular_factura_estrato3(
            kwh_con, react_con, tarifa_nino, tarifa_react_nino, cfg
        )

        p4_con = float(np.clip(p4_sin + ruta.mejora_pilar_pago, 0.0, 95.0))
        p1_con = 0.65 * puntaje_menor_mejor(kwh_con, 130.0, 260.0) + 0.35 * puntaje_menor_mejor(p10_con, 0.05, 0.20)
        p2_con = 0.60 * puntaje_menor_mejor(pico_con, 16.7, 32.0) + 0.40 * puntaje_mayor_mejor(fc_con, 0.20, 0.55)
        p3_con = 0.50 * puntaje_menor_mejor(ratio_react_con, 5.0, 40.0) + 0.50 * puntaje_menor_mejor(pct_multa_con, 2.0, 30.0)
        ice_con = (
            cfg.w_eficiencia * p1_con
            + cfg.w_horario * p2_con
            + cfg.w_reactiva * p3_con
            + cfg.w_pago * p4_con
        )

        ahorro_mes = max(fac_sin - fac_con, 0.0)
        registros.append(
            {
                "id_service": f["id_service"],
                "categoria_actual": f["categoria_actual"],
                "ice_actual": round(float(f["ice_actual"]), 1),
                "pilar_mas_debil": f["pilar_mas_debil"],
                "grupo_firma": f["grupo_firma"],
                "codigo_ruta": ruta.codigo,
                "nombre_ruta": ruta.nombre,
                "prioridad": ruta.prioridad,
                "kwh_nino_sin_ruta": round(kwh_sin, 1),
                "kwh_nino_con_ruta": round(kwh_con, 1),
                "ice_nino_sin_ruta": round(ice_sin, 1),
                "cat_nino_sin_ruta": clasificar_ice(ice_sin),
                "ice_nino_con_ruta": round(ice_con, 1),
                "cat_nino_con_ruta": clasificar_ice(ice_con),
                "delta_ice": round(ice_con - ice_sin, 1),
                "factura_nino_sin_ruta_cop": round(fac_sin, 0),
                "factura_nino_con_ruta_cop": round(fac_con, 0),
                "ahorro_mensual_cop": round(ahorro_mes, 0),
                "ahorro_pct_factura": round((ahorro_mes / max(fac_sin, 1.0)) * 100.0, 1),
                "ahorro_6m_nino_cop": round(ahorro_mes * cfg.meses_nino, 0),
                "acciones_clave": ruta.acciones_hogar,
                "codigos_portafolio_csv": " + ".join(ruta.codigos_portafolio_csv),
                "productos_portafolio_epm": " + ".join(mapa_portafolio[c] for c in ruta.codigos_portafolio_csv),
                "nuevo_servicio_propuesto": "App EPM con Reporte e Indicador de Consumo (ICE 0–100)",
            }
        )

    res = pd.DataFrame(registros).sort_values(["codigo_ruta", "delta_ice"], ascending=[True, False]).reset_index(drop=True)
    return res


def generar_indicadores_energeticos(
    df_sim: pd.DataFrame, rutas: RutasProyecto, cfg: ConfigSimulacionNino
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Valida y exporta indicadores energéticos globales, por hogar y por ruta."""
    columnas_consumo = ["kwh_nino_sin_ruta", "kwh_nino_con_ruta"]
    columnas_requeridas = ["id_service", "codigo_ruta", "nombre_ruta", *columnas_consumo]
    faltantes = sorted(set(columnas_requeridas) - set(df_sim.columns))
    if faltantes:
        raise ValueError(f"Faltan columnas requeridas para indicadores energéticos: {faltantes}")
    if len(df_sim) != 22 or df_sim["id_service"].nunique() != 22:
        raise ValueError(
            "La consolidación requiere exactamente 22 hogares únicos; "
            f"se recibieron {len(df_sim)} filas y {df_sim['id_service'].nunique()} hogares."
        )
    if df_sim[columnas_requeridas].isnull().any().any():
        raise ValueError("Hay valores nulos en los hogares, rutas o consumos de entrada.")
    if cfg.meses_nino != 6:
        raise ValueError("Los indicadores de esta salida están definidos para seis meses.")

    hogares = df_sim[columnas_requeridas].copy()
    for columna in columnas_consumo:
        hogares[columna] = pd.to_numeric(hogares[columna], errors="coerce")
        valores = hogares[columna].to_numpy(dtype=float)
        if not np.isfinite(valores).all():
            raise ValueError(f"El indicador de consumo '{columna}' tiene valores nulos o no numéricos.")
        if (valores < 0).any():
            raise ValueError(f"El indicador de consumo '{columna}' contiene valores negativos.")

    if hogares["kwh_nino_sin_ruta"].eq(0).any():
        ids = hogares.loc[hogares["kwh_nino_sin_ruta"].eq(0), "id_service"].tolist()
        raise ValueError(f"No se puede calcular la reducción porcentual: consumo base cero en {ids}.")
    rutas_desconocidas = sorted(set(hogares["codigo_ruta"]) - set(CATALOGO_RUTAS))
    if rutas_desconocidas:
        raise ValueError(f"Se encontraron códigos de ruta sin definición: {rutas_desconocidas}.")

    hogares = hogares.rename(
        columns={
            "id_service": "id_hogar",
            "kwh_nino_sin_ruta": "consumo_mensual_sin_intervencion_kwh",
            "kwh_nino_con_ruta": "consumo_mensual_con_intervencion_kwh",
        }
    )
    hogares["ahorro_energetico_mensual_kwh"] = (
        hogares["consumo_mensual_sin_intervencion_kwh"]
        - hogares["consumo_mensual_con_intervencion_kwh"]
    )
    hogares["reduccion_consumo_pct"] = (
        hogares["ahorro_energetico_mensual_kwh"]
        / hogares["consumo_mensual_sin_intervencion_kwh"]
        * 100.0
    )
    hogares["ahorro_energetico_6_meses_kwh"] = (
        hogares["ahorro_energetico_mensual_kwh"] * cfg.meses_nino
    )
    hogares["ahorro_energetico_6_meses_gwh"] = (
        hogares["ahorro_energetico_6_meses_kwh"] / 1_000_000.0
    )
    hogares = hogares[
        [
            "id_hogar",
            "codigo_ruta",
            "nombre_ruta",
            "consumo_mensual_sin_intervencion_kwh",
            "consumo_mensual_con_intervencion_kwh",
            "ahorro_energetico_mensual_kwh",
            "reduccion_consumo_pct",
            "ahorro_energetico_6_meses_kwh",
            "ahorro_energetico_6_meses_gwh",
        ]
    ]

    por_ruta = (
        hogares.groupby("codigo_ruta")
        .agg(
            numero_hogares=("id_hogar", "count"),
            consumo_mensual_sin_intervencion_kwh=(
                "consumo_mensual_sin_intervencion_kwh",
                "sum",
            ),
            consumo_mensual_con_intervencion_kwh=(
                "consumo_mensual_con_intervencion_kwh",
                "sum",
            ),
            ahorro_energetico_mensual_kwh=("ahorro_energetico_mensual_kwh", "sum"),
        )
        .reindex(CATALOGO_RUTAS.keys(), fill_value=0)
        .rename_axis("codigo_ruta")
        .reset_index()
    )
    por_ruta["nombre_ruta"] = por_ruta["codigo_ruta"].map(
        {codigo: ruta.nombre for codigo, ruta in CATALOGO_RUTAS.items()}
    )
    por_ruta["reduccion_consumo_pct"] = (
        por_ruta["ahorro_energetico_mensual_kwh"]
        / por_ruta["consumo_mensual_sin_intervencion_kwh"].replace(0, np.nan)
        * 100.0
    ).fillna(0.0)
    por_ruta["ahorro_energetico_6_meses_kwh"] = (
        por_ruta["ahorro_energetico_mensual_kwh"] * cfg.meses_nino
    )
    por_ruta["ahorro_energetico_6_meses_gwh"] = (
        por_ruta["ahorro_energetico_6_meses_kwh"] / 1_000_000.0
    )
    por_ruta = por_ruta[
        [
            "codigo_ruta",
            "nombre_ruta",
            "numero_hogares",
            "consumo_mensual_sin_intervencion_kwh",
            "consumo_mensual_con_intervencion_kwh",
            "ahorro_energetico_mensual_kwh",
            "reduccion_consumo_pct",
            "ahorro_energetico_6_meses_kwh",
            "ahorro_energetico_6_meses_gwh",
        ]
    ]

    suma_sin = hogares["consumo_mensual_sin_intervencion_kwh"].sum()
    suma_con = hogares["consumo_mensual_con_intervencion_kwh"].sum()
    ahorro_mensual = suma_sin - suma_con
    ahorro_6_meses = ahorro_mensual * cfg.meses_nino
    global_ = pd.DataFrame(
        [
            {
                "numero_hogares": len(hogares),
                "consumo_mensual_sin_intervencion_kwh": suma_sin,
                "consumo_mensual_con_intervencion_kwh": suma_con,
                "ahorro_energetico_mensual_kwh": ahorro_mensual,
                "reduccion_consumo_pct": ahorro_mensual / suma_sin * 100.0,
                "ahorro_energetico_6_meses_kwh": ahorro_6_meses,
                "ahorro_energetico_6_meses_mwh": ahorro_6_meses / 1_000.0,
                "ahorro_energetico_6_meses_gwh": ahorro_6_meses / 1_000_000.0,
            }
        ]
    )

    for nombre, tabla in [("por hogar", hogares), ("por ruta", por_ruta), ("global", global_)]:
        if tabla.isnull().any().any():
            raise ValueError(f"Hay valores nulos en los indicadores finales {nombre}.")
        columnas_numericas = tabla.select_dtypes(include=[np.number]).columns
        if not np.isfinite(tabla[columnas_numericas].to_numpy(dtype=float)).all():
            raise ValueError(f"Hay valores no finitos en los indicadores finales {nombre}.")

    if not np.allclose(
        hogares["ahorro_energetico_mensual_kwh"],
        hogares["consumo_mensual_sin_intervencion_kwh"]
        - hogares["consumo_mensual_con_intervencion_kwh"],
    ):
        raise ValueError("El ahorro energético por hogar no coincide con consumo sin menos con ruta.")
    if not np.allclose(
        hogares["reduccion_consumo_pct"],
        hogares["ahorro_energetico_mensual_kwh"]
        / hogares["consumo_mensual_sin_intervencion_kwh"]
        * 100.0,
    ):
        raise ValueError("El porcentaje de reducción por hogar no coincide con su fórmula.")
    if not np.allclose(
        por_ruta["ahorro_energetico_mensual_kwh"],
        por_ruta["consumo_mensual_sin_intervencion_kwh"]
        - por_ruta["consumo_mensual_con_intervencion_kwh"],
    ):
        raise ValueError("El ahorro energético por ruta no coincide con consumo sin menos con ruta.")
    if not np.allclose(
        por_ruta["reduccion_consumo_pct"],
        por_ruta["ahorro_energetico_mensual_kwh"]
        / por_ruta["consumo_mensual_sin_intervencion_kwh"].replace(0, np.inf)
        * 100.0,
    ):
        raise ValueError("El porcentaje de reducción por ruta no coincide con su fórmula.")
    if not np.isclose(
        global_.loc[0, "ahorro_energetico_mensual_kwh"],
        global_.loc[0, "consumo_mensual_sin_intervencion_kwh"]
        - global_.loc[0, "consumo_mensual_con_intervencion_kwh"],
    ):
        raise ValueError("El ahorro energético global no coincide con consumo sin menos con ruta.")
    if not np.isclose(
        global_.loc[0, "reduccion_consumo_pct"],
        global_.loc[0, "ahorro_energetico_mensual_kwh"]
        / global_.loc[0, "consumo_mensual_sin_intervencion_kwh"]
        * 100.0,
    ):
        raise ValueError("El porcentaje de reducción global no coincide con su fórmula.")
    columnas_sumables = [
        "consumo_mensual_sin_intervencion_kwh",
        "consumo_mensual_con_intervencion_kwh",
        "ahorro_energetico_mensual_kwh",
        "ahorro_energetico_6_meses_kwh",
        "ahorro_energetico_6_meses_gwh",
    ]
    for nombre, tabla in [("hogar", hogares), ("ruta", por_ruta)]:
        for columna in columnas_sumables:
            if not np.isclose(tabla[columna].sum(), global_.loc[0, columna]):
                raise ValueError(f"La suma por {nombre} de '{columna}' no coincide con el total global.")
        hogares_consolidados = (
            tabla["numero_hogares"].sum() if nombre == "ruta" else tabla["id_hogar"].count()
        )
        if int(hogares_consolidados) != 22:
            raise ValueError(f"La cantidad de hogares consolidada por {nombre} no suma 22.")
    for tabla, unidad in [
        (hogares, "hogar"),
        (por_ruta, "ruta"),
        (global_, "global"),
    ]:
        if not np.allclose(
            tabla["ahorro_energetico_6_meses_kwh"],
            tabla["ahorro_energetico_mensual_kwh"] * cfg.meses_nino,
        ):
            raise ValueError(f"El ahorro acumulado a seis meses por {unidad} no coincide con su fórmula.")
        mwh = tabla["ahorro_energetico_6_meses_kwh"] / 1_000.0
        gwh = tabla["ahorro_energetico_6_meses_kwh"] / 1_000_000.0
        if unidad == "global":
            if not np.isclose(mwh.iloc[0], tabla["ahorro_energetico_6_meses_mwh"].iloc[0]):
                raise ValueError("La conversión global de kWh a MWh no es coherente.")
        elif "ahorro_energetico_6_meses_mwh" in tabla:
            if not np.allclose(mwh, tabla["ahorro_energetico_6_meses_mwh"]):
                raise ValueError(f"La conversión de kWh a MWh por {unidad} no es coherente.")
        if not np.allclose(gwh, tabla["ahorro_energetico_6_meses_gwh"]):
            raise ValueError(f"La conversión de kWh a GWh por {unidad} no es coherente.")

    hogares.to_csv(rutas.tablas / "impacto_energetico_por_hogar.csv", index=False)
    por_ruta.to_csv(rutas.tablas / "impacto_energetico_por_ruta.csv", index=False)
    global_.to_csv(rutas.tablas / "impacto_energetico_global.csv", index=False)
    return global_, hogares, por_ruta


# ---------------------------------------------------------------------------
# 6. Visualizaciones de impacto (ICE sin vs con ruta + Ahorro COP y Portafolio)
# ---------------------------------------------------------------------------
def generar_graficas_rutas(df_sim: pd.DataFrame, rutas: RutasProyecto) -> None:
    # --- Gráfica 13: Dumbbell chart ICE Niño SIN ruta vs CON ruta ---
    df_ord = df_sim.sort_values("ice_nino_sin_ruta", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_ord))

    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    ax.axvspan(0, 50, color="#c0392b", alpha=0.07)
    ax.axvspan(50, 75, color="#f39c12", alpha=0.07)
    ax.axvspan(75, 100, color="#27ae60", alpha=0.07)
    ax.axvline(50, color="#c0392b", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.axvline(75, color="#27ae60", linestyle="--", linewidth=1.2, alpha=0.8)

    for i, fila in df_ord.iterrows():
        ax.plot(
            [fila["ice_nino_sin_ruta"], fila["ice_nino_con_ruta"]],
            [i, i],
            color="#34495e",
            linewidth=2.0,
            alpha=0.75,
            zorder=2,
        )
        ax.text(
            fila["ice_nino_con_ruta"] + 1.4,
            i,
            f"+{fila['delta_ice']:.1f} pts ({fila['codigo_ruta']})",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#1e8449",
        )

    ax.scatter(
        df_ord["ice_nino_sin_ruta"],
        y_pos,
        color="#c0392b",
        s=90,
        zorder=3,
        label="Escenario El Niño SIN ruta",
    )
    ax.scatter(
        df_ord["ice_nino_con_ruta"],
        y_pos,
        color="#27ae60",
        s=95,
        zorder=4,
        label="Escenario El Niño CON ruta personalizada",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_ord["id_service"])
    ax.set_xlim(0, 112)
    ax.set_xlabel("Puntaje ICE proyectado (0 a 100) — basado en pronóstico GRU")
    ax.set_ylabel("Hogar (ordenado por vulnerabilidad en El Niño)")
    ax.set_title("Simulación Fenómeno del Niño: impacto de las rutas personalizadas en el ICE", pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)

    plt.tight_layout()
    plt.savefig(rutas.graficas / "13_simulacion_nino_ice_sin_vs_con_ruta.png", bbox_inches="tight")
    plt.close(fig)

    # --- Gráfica 14: Ahorro mensual en COP por hogar + Demanda de Portafolio EPM ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.8), gridspec_kw={"width_ratios": [1.15, 1.15]})

    # Panel A: Top ahorro mensual estimado en COP durante El Niño
    top_ahorro = df_sim.sort_values("ahorro_mensual_cop", ascending=False).head(12).copy()
    paleta_rutas = {
        "R1": "#8e44ad",
        "R2": "#c0392b",
        "R3": "#e67e22",
        "R4": "#2980b9",
        "R5": "#16a085",
        "R6": "#27ae60",
    }
    colores_bar = [paleta_rutas[r] for r in top_ahorro["codigo_ruta"]]
    sns.barplot(
        data=top_ahorro,
        y="id_service",
        x="ahorro_mensual_cop",
        palette=colores_bar,
        hue="id_service",
        legend=False,
        ax=ax1,
    )
    for i, (_, fila) in enumerate(top_ahorro.iterrows()):
        ax1.text(
            fila["ahorro_mensual_cop"] + 900,
            i,
            f"${fila['ahorro_mensual_cop']:,.0f}/mes (-{fila['ahorro_pct_factura']:.0f}% | {fila['codigo_ruta']})",
            va="center",
            fontsize=8.2,
            fontweight="bold",
        )
    ax1.set_xlim(0, top_ahorro["ahorro_mensual_cop"].max() * 1.48)
    ax1.set_title("A. Top 12 hogares por ahorro mensual estimado en El Niño")
    ax1.set_xlabel("Ahorro mensual proyectado en factura (COP/mes)")
    ax1.set_ylabel("Hogar")

    # Panel B: Conteo de hogares por ruta y ahorro acumulado en 6 meses
    res_ruta = (
        df_sim.groupby(["codigo_ruta", "nombre_ruta"])
        .agg(hogares=("id_service", "count"), ahorro_6m_total=("ahorro_6m_nino_cop", "sum"), delta_ice_prom=("delta_ice", "mean"))
        .reset_index()
        .sort_values("ahorro_6m_total", ascending=False)
    )
    res_ruta["etiqueta"] = res_ruta["codigo_ruta"] + ": " + res_ruta["nombre_ruta"].str.slice(0, 32)
    colores_r2 = [paleta_rutas[r] for r in res_ruta["codigo_ruta"]]
    sns.barplot(
        data=res_ruta,
        y="etiqueta",
        x=res_ruta["ahorro_6m_total"] / 1_000_000.0,
        palette=colores_r2,
        hue="etiqueta",
        legend=False,
        ax=ax2,
    )
    for i, (_, fila) in enumerate(res_ruta.iterrows()):
        ax2.text(
            (fila["ahorro_6m_total"] / 1_000_000.0) + 0.04,
            i,
            f"${fila['ahorro_6m_total']/1e6:.2f}M ({int(fila['hogares'])} hog. | +{fila['delta_ice_prom']:.1f} ICE)",
            va="center",
            fontsize=8.4,
            fontweight="bold",
        )
    ax2.set_xlim(0, (res_ruta["ahorro_6m_total"].max() / 1_000_000.0) * 1.55)
    ax2.set_title("B. Ahorro acumulado por ruta en 6 meses de El Niño")
    ax2.set_xlabel("Ahorro acumulado del grupo en 6 meses (Millones COP)")
    ax2.set_ylabel("")

    fig.suptitle("Impacto económico de las rutas personalizadas frente al Fenómeno del Niño", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(rutas.graficas / "14_ahorro_cop_y_portafolio_epm.png", bbox_inches="tight")
    plt.close(fig)

    # --- Gráfica 15: Demanda de productos oficiales del CSV + Nuevo servicio App ICE ---
    conteo: dict[str, int] = {}
    for cods in df_sim["codigos_portafolio_csv"]:
        for c in [x.strip() for x in cods.split("+")]:
            conteo[c] = conteo.get(c, 0) + 1

    nombres_cortos = {
        "EFICIENCIA": "EFICIENCIA: Diagnóstico energético profundo",
        "EPM_A_TU_PUERTA": "EPM_A_TU_PUERTA: Mantenimiento y red interna",
        "SOLAR_COMUNITARIA": "SOLAR_COMUNITARIA: Planta virtual (VPP)",
        "PREPAGO": "PREPAGO: Energía prepago",
        "SOLAR": "SOLAR: Paneles en techo",
        "SOLAR_BATERIAS": "SOLAR_BATERIAS: Paneles + almacenamiento",
    }
    filas_p = [
        {"producto": nombres_cortos[k], "hogares": v, "tipo": "Portafolio Oficial (CSV)"}
        for k, v in conteo.items()
    ]
    filas_p.append(
        {
            "producto": "NUEVO SERVICIO: App Reporte e Indicador ICE (0–100)",
            "hogares": len(df_sim),
            "tipo": "Nuevo Servicio Propuesto",
        }
    )
    df_p = pd.DataFrame(filas_p).sort_values(["tipo", "hogares"], ascending=[False, False]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(12, 5.6))
    colores_tipo = {"Portafolio Oficial (CSV)": "#2980b9", "Nuevo Servicio Propuesto": "#27ae60"}
    sns.barplot(data=df_p, y="producto", x="hogares", hue="tipo", palette=colores_tipo, dodge=False, ax=ax)
    for i, fila in df_p.iterrows():
        pct = fila["hogares"] / len(df_sim) * 100.0
        ax.text(fila["hogares"] + 0.35, i, f"{int(fila['hogares'])} hogares ({pct:.0f}%)", va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, len(df_sim) + 6.5)
    ax.set_title("Cobertura sugerida del Portafolio Oficial EPM (CSV) + Nuevo Servicio App ICE", pad=28)
    ax.set_xlabel("Número de hogares recomendados (sobre N = 22)")
    ax.set_ylabel("")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    plt.tight_layout()
    plt.savefig(rutas.graficas / "15_demanda_portafolio_epm.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Ejecución principal
# ---------------------------------------------------------------------------
def main() -> None:
    cfg = ConfigSimulacionNino()
    rutas = RutasProyecto()
    configurar_graficas()

    mapa_portafolio = cargar_portafolio_oficial(rutas)
    df_base = cargar_base_integrada(rutas)
    df_sim = simular_escenarios(df_base, mapa_portafolio, cfg)
    df_sim.to_csv(rutas.tablas / "rutas_nino_y_portafolio_hogares.csv", index=False)
    impacto_global, _, _ = generar_indicadores_energeticos(df_sim, rutas, cfg)

    # Resumen ejecutivo por ruta + portafolio oficial EPM (CSV) + App ICE
    resumen_rutas = (
        df_sim.groupby(
            ["codigo_ruta", "nombre_ruta", "prioridad", "codigos_portafolio_csv", "productos_portafolio_epm", "nuevo_servicio_propuesto"]
        )
        .agg(
            n_hogares=("id_service", "count"),
            hogares=("id_service", lambda s: ", ".join(s)),
            ice_sin_ruta_prom=("ice_nino_sin_ruta", "mean"),
            ice_con_ruta_prom=("ice_nino_con_ruta", "mean"),
            delta_ice_prom=("delta_ice", "mean"),
            ahorro_mensual_total_cop=("ahorro_mensual_cop", "sum"),
            ahorro_6m_total_cop=("ahorro_6m_nino_cop", "sum"),
        )
        .reset_index()
        .sort_values("codigo_ruta")
    )
    resumen_rutas.round(1).to_csv(rutas.tablas / "resumen_portafolio_por_ruta.csv", index=False)

    generar_graficas_rutas(df_sim, rutas)

    print("=== TRANSICIÓN DE CATEGORÍAS ICE EN EL NIÑO (SIN RUTA vs. CON RUTA) ===")
    print("Sin ruta:\n", df_sim["cat_nino_sin_ruta"].value_counts().to_string())
    print("\nCon ruta:\n", df_sim["cat_nino_con_ruta"].value_counts().to_string())

    print("\n=== RESUMEN EJECUTIVO POR RUTA Y PORTAFOLIO EPM ===")
    cols = ["codigo_ruta", "n_hogares", "hogares", "ice_sin_ruta_prom", "ice_con_ruta_prom", "delta_ice_prom", "ahorro_6m_total_cop"]
    print(resumen_rutas[cols].round(1).to_string(index=False))

    ahorro_total_mes = df_sim["ahorro_mensual_cop"].sum()
    ahorro_total_6m = df_sim["ahorro_6m_nino_cop"].sum()
    delta_prom = df_sim["delta_ice"].mean()
    print(f"\nIMPACTO TOTAL (22 HOGARES):")
    print(f"  - Mejora promedio ICE: +{delta_prom:.1f} puntos")
    print(f"  - Ahorro mensual combinado: ${ahorro_total_mes:,.0f} COP/mes")
    print(f"  - Ahorro acumulado en 6 meses de El Niño: ${ahorro_total_6m:,.0f} COP")
    print("\n=== IMPACTO ENERGÉTICO ESTIMADO (22 HOGARES) ===")
    print(impacto_global.to_string(index=False))


if __name__ == "__main__":
    main()
