"""
Modelo GRU Global Multi-Salida con Embedding y Grid Search - Hackatón EPM
=========================================================================
Entrena una red neuronal GRU global en PyTorch para pronosticar simultáneamente:
    1. `cons`: Consumo de energía activa horario (kWh/h)
    2. `reactive_ex`: Energía reactiva en exceso horaria (kVArh/h)

Con horizonte H = 24 horas (evaluado de forma rodante sobre >6 semanas completas
en el bloque de Test) y partición temporal estricta sin fuga de datos:
    - Train:      inicio hasta 2026-06-30
    - Validación: 2026-07-01 a 2026-08-15 (selección del Grid + Early Stopping)
    - Test:       2026-08-16 a 2026-09-28 (evaluación final intocable)

Incluye:
    - Preparación base con SQL (SQLite en memoria, nivel medio-básico).
    - Capa `nn.Embedding(22, 6)` para representar la identidad de cada hogar.
    - Activación `Softplus` en la salida para garantizar valores físicos >= 0.
    - `HuberLoss` ponderada (0.70 cons, 0.30 reactive_ex) + `AdamW` + `EarlyStopping`.
    - Comparación directa contra 2 baselines estacionales (`t-24h` y `t-168h`).
    - Guardado del mejor modelo y metadatos para simular rutas del Fenómeno del Niño.
"""

from __future__ import annotations

import itertools
import json
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# 1. Configuración general, semillas y rutas
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ConfigExperimento:
    horizonte: int = 24
    emb_dim: int = 6
    stride_train: int = 12    # Ventanas cada 12h en train (2/día por hogar: rápido en CPU)
    stride_eval: int = 24     # Bloques diarios no solapados en val y test
    batch_size: int = 512
    max_epochs: int = 12
    patience: int = 3
    lr_inicial: float = 2.5e-3
    weight_decay: float = 1e-4
    peso_loss_cons: float = 0.70
    peso_loss_react: float = 0.30
    fecha_fin_train: str = "2026-06-30 23:00:00"
    fecha_fin_val: str = "2026-08-15 23:00:00"
    semilla: int = 42


@dataclass(frozen=True)
class RutasProyecto:
    raiz: Path = Path(__file__).resolve().parent.parent
    datos: Path = raiz / "data"
    tablas: Path = raiz / "outputs" / "tablas"
    graficas: Path = raiz / "outputs" / "graficas"
    modelos: Path = raiz / "outputs" / "modelos"

    def preparar(self) -> None:
        self.tablas.mkdir(parents=True, exist_ok=True)
        self.graficas.mkdir(parents=True, exist_ok=True)
        self.modelos.mkdir(parents=True, exist_ok=True)


def fijar_semillas(semilla: int) -> None:
    np.random.seed(semilla)
    torch.manual_seed(semilla)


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
# 2. Carga con SQL + Ingeniería de características temporales (sin fuga)
# ---------------------------------------------------------------------------
def cargar_y_enriquecer_datos(rutas: RutasProyecto) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Carga consumos y cuentas en SQLite para ordenar cronológicamente y etiquetar
    características estructurales de cada hogar con SQL; luego construye variables
    cíclicas y estadísticas móviles causales en Python.
    """
    consumos = pd.read_csv(rutas.datos / "consumos.csv")
    cuentas = pd.read_csv(rutas.datos / "cuentas.csv")

    conn = sqlite3.connect(":memory:")
    consumos.to_sql("consumos", conn, index=False, if_exists="replace")
    cuentas.to_sql("cuentas", conn, index=False, if_exists="replace")

    # Consulta SQL: unimos cuentas y calculamos banderas de arquitectura por hogar
    sql_base = """
        SELECT
            c.id_service,
            c.date,
            c.cons,
            c.injec,
            c.reactive_in,
            c.reactive_cap,
            c.reactive_ex,
            CASE WHEN h.total_injec > 0 THEN 1.0 ELSE 0.0 END AS es_prosumer,
            CASE WHEN h.prom_vb = 0 THEN 1.0 ELSE 0.0 END AS es_monofasico_220v
        FROM consumos c
        INNER JOIN (
            SELECT
                id_service,
                SUM(injec) AS total_injec,
                AVG(vb) AS prom_vb
            FROM consumos
            GROUP BY id_service
        ) h ON c.id_service = h.id_service
        ORDER BY c.id_service, c.date;
    """
    df = pd.read_sql_query(sql_base, conn)
    conn.close()

    df["dt"] = pd.to_datetime(df["date"])
    hogares_ordenados = sorted(df["id_service"].unique())
    mapa_hogar_id = {h: idx for idx, h in enumerate(hogares_ordenados)}
    df["hogar_idx"] = df["id_service"].map(mapa_hogar_id)

    # Codificación cíclica del tiempo (sin/cos)
    hora = df["dt"].dt.hour
    dow = df["dt"].dt.dayofweek
    mes = df["dt"].dt.month

    df["sin_hora"] = np.sin(2 * np.pi * hora / 24.0)
    df["cos_hora"] = np.cos(2 * np.pi * hora / 24.0)
    df["sin_dow"] = np.sin(2 * np.pi * dow / 7.0)
    df["cos_dow"] = np.cos(2 * np.pi * dow / 7.0)
    df["sin_mes"] = np.sin(2 * np.pi * mes / 12.0)
    df["cos_mes"] = np.cos(2 * np.pi * mes / 12.0)
    df["es_finde"] = (dow >= 5).astype(float)

    # Estadísticas móviles causales (solo pasado hasta t) por hogar
    g = df.groupby("id_service")
    df["cons_roll24_mean"] = g["cons"].transform(lambda s: s.rolling(24, min_periods=1).mean())
    df["cons_roll24_std"] = g["cons"].transform(lambda s: s.rolling(24, min_periods=1).std().fillna(0.0))
    df["cons_roll168_mean"] = g["cons"].transform(lambda s: s.rolling(168, min_periods=1).mean())
    df["react_roll24_mean"] = g["reactive_ex"].transform(lambda s: s.rolling(24, min_periods=1).mean())

    return df, mapa_hogar_id


# ---------------------------------------------------------------------------
# 3. Escalado sin fuga y construcción de ventanas temporales
# ---------------------------------------------------------------------------
FEATURES_NUMERICAS = [
    "cons",
    "reactive_in",
    "reactive_cap",
    "reactive_ex",
    "injec",
    "cons_roll24_mean",
    "cons_roll24_std",
    "cons_roll168_mean",
    "react_roll24_mean",
]

FEATURES_CALENDARIO_ESTATICAS = [
    "sin_hora",
    "cos_hora",
    "sin_dow",
    "cos_dow",
    "sin_mes",
    "cos_mes",
    "es_finde",
    "es_prosumer",
    "es_monofasico_220v",
]

TODAS_FEATURES = FEATURES_NUMERICAS + FEATURES_CALENDARIO_ESTATICAS
TARGETS = ["cons", "reactive_ex"]


def escalar_sin_fuga(df: pd.DataFrame, cfg: ConfigExperimento) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Ajusta RobustScaler (mediana e IQR) por hogar SOLO sobre el bloque de Train
    para las entradas, y calcula una escala positiva global (desviación estándar en Train)
    para los dos objetivos [cons, reactive_ex] preservando no negatividad (>= 0).
    """
    df_out = df.copy()
    mask_train = df_out["dt"] <= pd.Timestamp(cfg.fecha_fin_train)

    # Escala positiva para targets (división por std en train -> conserva >= 0 para Softplus)
    scale_targets = {
        col: float(max(df_out.loc[mask_train, col].std(), 1e-4))
        for col in TARGETS
    }
    df_out["y_cons_scaled"] = df_out["cons"] / scale_targets["cons"]
    df_out["y_react_scaled"] = df_out["reactive_ex"] / scale_targets["reactive_ex"]

    # RobustScaler por hogar sobre features numéricas (ajustado solo en train)
    stats_hogar: dict[str, dict[str, tuple[float, float]]] = {}
    for h, sub_idx in df_out.groupby("id_service").groups.items():
        sub_train = df_out.loc[sub_idx]
        sub_train = sub_train[sub_train["dt"] <= pd.Timestamp(cfg.fecha_fin_train)]
        stats_hogar[h] = {}
        for col in FEATURES_NUMERICAS:
            med = float(sub_train[col].median())
            q75 = float(sub_train[col].quantile(0.75))
            q25 = float(sub_train[col].quantile(0.25))
            iqr = max(q75 - q25, float(sub_train[col].std()), 0.02)
            stats_hogar[h][col] = (med, iqr)
            df_out.loc[sub_idx, col] = (df_out.loc[sub_idx, col] - med) / iqr

    escaladores = {"scale_targets": scale_targets, "stats_hogar": stats_hogar}
    return df_out, escaladores


def construir_ventanas(
    df_scaled: pd.DataFrame, lookback: int, cfg: ConfigExperimento
) -> dict[str, dict[str, Any]]:
    """
    Crea ventanas (X_seq, hogar_idx, y_scaled, y_real, meta) separadas estrictamente
    por fecha objetivo en Train, Validación y Test.
    """
    t_train = pd.Timestamp(cfg.fecha_fin_train)
    t_val = pd.Timestamp(cfg.fecha_fin_val)
    H = cfg.horizonte

    splits: dict[str, dict[str, list[Any]]] = {
        k: {"X": [], "h": [], "y_s": [], "y_r": [], "base24": [], "base168": [], "meta": []}
        for k in ("train", "val", "test")
    }

    for hogar, grupo in df_scaled.groupby("id_service", sort=False):
        grupo = grupo.reset_index(drop=True)
        X_mat = grupo[TODAS_FEATURES].to_numpy(dtype=np.float32)
        y_s_mat = grupo[["y_cons_scaled", "y_react_scaled"]].to_numpy(dtype=np.float32)
        y_r_mat = grupo[["cons_raw", "react_raw"]].to_numpy(dtype=np.float32)
        dts = grupo["dt"].to_numpy()
        h_id = int(grupo["hogar_idx"].iloc[0])

        n = len(grupo)
        inicio = max(lookback, 168)  # Garantiza disponibilidad del baseline t-168h

        # Recorremos cada posición posible respetando el stride según el bloque temporal
        t = inicio
        while t + H <= n:
            dt_inicio_pred = pd.Timestamp(dts[t])
            dt_fin_pred = pd.Timestamp(dts[t + H - 1])

            if dt_fin_pred <= t_train:
                split = "train"
                paso = cfg.stride_train
            elif dt_inicio_pred > t_train and dt_fin_pred <= t_val:
                split = "val"
                paso = cfg.stride_eval
            elif dt_inicio_pred > t_val:
                split = "test"
                paso = cfg.stride_eval
            else:
                # Ventana que cruza frontera entre bloques: se omite para 0 fuga de datos
                t += 1
                continue

            splits[split]["X"].append(X_mat[t - lookback : t])
            splits[split]["h"].append(h_id)
            splits[split]["y_s"].append(y_s_mat[t : t + H])
            splits[split]["y_r"].append(y_r_mat[t : t + H])

            if split != "train":
                splits[split]["base24"].append(y_r_mat[t - 24 : t - 24 + H])
                splits[split]["base168"].append(y_r_mat[t - 168 : t - 168 + H])
                splits[split]["meta"].append((hogar, dts[t : t + H]))

            t += paso

    # Convertimos listas a arrays de NumPy
    resultado: dict[str, dict[str, Any]] = {}
    for k, d in splits.items():
        resultado[k] = {
            "X": np.asarray(d["X"], dtype=np.float32),
            "h": np.asarray(d["h"], dtype=np.int64),
            "y_s": np.asarray(d["y_s"], dtype=np.float32),
            "y_r": np.asarray(d["y_r"], dtype=np.float32),
            "base24": np.asarray(d["base24"], dtype=np.float32) if d["base24"] else None,
            "base168": np.asarray(d["base168"], dtype=np.float32) if d["base168"] else None,
            "meta": d["meta"],
        }
    return resultado


# ---------------------------------------------------------------------------
# 4. Arquitectura PyTorch: GRU Global Multi-Salida con Embedding
# ---------------------------------------------------------------------------
class GRUGlobalMultiSalida(nn.Module):
    """
    Red neuronal GRU compartida por los 22 hogares con:
      - Embedding de hogar concatenado a la entrada horaria y a la cabeza de salida.
      - Activación Softplus para asegurar predicciones físicas no negativas (>= 0).
    """

    def __init__(
        self,
        num_features: int,
        num_hogares: int,
        emb_dim: int,
        hidden_size: int,
        horizonte: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.horizonte = horizonte
        self.embedding = nn.Embedding(num_embeddings=num_hogares, embedding_dim=emb_dim)
        self.gru = nn.GRU(
            input_size=num_features + emb_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size + emb_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, horizonte * 2),
            nn.Softplus(),
        )

    def forward(self, x_seq: torch.Tensor, hogar_idx: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, L, F), hogar_idx: (B,)
        emb = self.embedding(hogar_idx)                          # (B, E)
        emb_rep = emb.unsqueeze(1).expand(-1, x_seq.size(1), -1) # (B, L, E)
        x_in = torch.cat([x_seq, emb_rep], dim=-1)               # (B, L, F+E)
        out_seq, _ = self.gru(x_in)                              # (B, L, H_hid)
        h_last = out_seq[:, -1, :]                               # (B, H_hid)
        combinado = torch.cat([h_last, emb], dim=-1)             # (B, H_hid+E)
        pred = self.head(combinado)                              # (B, 24*2)
        return pred.view(-1, self.horizonte, 2)                  # (B, 24, 2)


# ---------------------------------------------------------------------------
# 5. Entrenamiento, Grid Search y cálculo de métricas
# ---------------------------------------------------------------------------
def entrenar_una_config(
    datos: dict[str, dict[str, Any]],
    hidden_size: int,
    dropout: float,
    cfg: ConfigExperimento,
) -> tuple[GRUGlobalMultiSalida, dict[str, Any]]:
    """Entrena una configuración de GRU con Early Stopping y Huber Loss ponderada."""
    fijar_semillas(cfg.semilla)
    device = torch.device("cpu")

    ds_train = TensorDataset(
        torch.from_numpy(datos["train"]["X"]),
        torch.from_numpy(datos["train"]["h"]),
        torch.from_numpy(datos["train"]["y_s"]),
    )
    ds_val = TensorDataset(
        torch.from_numpy(datos["val"]["X"]),
        torch.from_numpy(datos["val"]["h"]),
        torch.from_numpy(datos["val"]["y_s"]),
    )
    loader_train = DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True)
    loader_val = DataLoader(ds_val, batch_size=512, shuffle=False)

    modelo = GRUGlobalMultiSalida(
        num_features=datos["train"]["X"].shape[2],
        num_hogares=22,
        emb_dim=cfg.emb_dim,
        hidden_size=hidden_size,
        horizonte=cfg.horizonte,
        dropout=dropout,
    ).to(device)

    criterio = nn.HuberLoss(delta=1.0)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=cfg.lr_inicial, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizador, mode="min", factor=0.5, patience=2)

    mejor_val_loss = float("inf")
    mejor_estado = None
    sin_mejora = 0
    historial = {"train_loss": [], "val_loss": []}
    t0 = time.perf_counter()

    for epoca in range(1, cfg.max_epochs + 1):
        modelo.train()
        suma_tr = 0.0
        n_tr = 0
        for xb, hb, yb in loader_train:
            optimizador.zero_grad()
            pred = modelo(xb, hb)
            loss_c = criterio(pred[:, :, 0], yb[:, :, 0])
            loss_r = criterio(pred[:, :, 1], yb[:, :, 1])
            loss = cfg.peso_loss_cons * loss_c + cfg.peso_loss_react * loss_r
            loss.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
            optimizador.step()
            suma_tr += float(loss.item()) * xb.size(0)
            n_tr += xb.size(0)
        tr_loss = suma_tr / n_tr

        # Evaluación en validación temporal
        modelo.eval()
        suma_va = 0.0
        n_va = 0
        with torch.no_grad():
            for xb, hb, yb in loader_val:
                pred = modelo(xb, hb)
                loss_c = criterio(pred[:, :, 0], yb[:, :, 0])
                loss_r = criterio(pred[:, :, 1], yb[:, :, 1])
                loss = cfg.peso_loss_cons * loss_c + cfg.peso_loss_react * loss_r
                suma_va += float(loss.item()) * xb.size(0)
                n_va += xb.size(0)
        va_loss = suma_va / n_va

        historial["train_loss"].append(tr_loss)
        historial["val_loss"].append(va_loss)
        scheduler.step(va_loss)

        if va_loss < mejor_val_loss - 1e-4:
            mejor_val_loss = va_loss
            mejor_estado = {k: v.clone() for k, v in modelo.state_dict().items()}
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= cfg.patience:
                break

    duracion = time.perf_counter() - t0
    if mejor_estado is not None:
        modelo.load_state_dict(mejor_estado)

    info = {
        "mejor_val_loss": mejor_val_loss,
        "epocas_entrenadas": len(historial["val_loss"]),
        "tiempo_seg": round(duracion, 2),
        "historial": historial,
    }
    return modelo, info


@torch.no_grad()
def predecir_desescalado(
    modelo: GRUGlobalMultiSalida, split_data: dict[str, Any], scale_targets: dict[str, float]
) -> np.ndarray:
    """Genera predicciones en unidades físicas reales [kWh/h, kVArh/h]."""
    modelo.eval()
    X_t = torch.from_numpy(split_data["X"])
    h_t = torch.from_numpy(split_data["h"])
    preds = []
    for i in range(0, len(X_t), 512):
        p = modelo(X_t[i : i + 512], h_t[i : i + 512]).numpy()
        preds.append(p)
    arr = np.concatenate(preds, axis=0)
    arr[:, :, 0] *= scale_targets["cons"]
    arr[:, :, 1] *= scale_targets["reactive_ex"]
    return arr


def calcular_metricas(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horas: np.ndarray,
    mae_baseline: float | None = None,
) -> dict[str, float]:
    """Calcula el conjunto completo de métricas físicas y de negocio."""
    err = y_pred - y_true
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err**2)))
    wape = float(100.0 * np.sum(abs_err) / max(np.sum(np.abs(y_true)), 1e-8))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-8))

    mask_pico = (horas >= 18) & (horas <= 21)
    wape_pico = float(
        100.0 * np.sum(abs_err[mask_pico]) / max(np.sum(np.abs(y_true[mask_pico])), 1e-8)
    )
    err_agregado = float(
        100.0 * abs(np.sum(y_pred) - np.sum(y_true)) / max(np.sum(np.abs(y_true)), 1e-8)
    )
    skill = float(100.0 * (1.0 - mae / mae_baseline)) if mae_baseline else 0.0

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_pct": wape,
        "Sesgo_MBE": bias,
        "R2": r2,
        "WAPE_hora_pico_pct": wape_pico,
        "Error_agregado_total_pct": err_agregado,
        "Skill_vs_Base168_pct": skill,
    }


def aplanar_predicciones(
    y_true: np.ndarray,
    y_pred_gru: np.ndarray,
    y_pred_b24: np.ndarray,
    y_pred_b168: np.ndarray,
    meta: list[tuple[str, np.ndarray]],
) -> pd.DataFrame:
    """Convierte tensores (N, 24, 2) a un DataFrame horario limpio para análisis y gráficas."""
    filas = []
    for i, (hogar, dts) in enumerate(meta):
        for h_step in range(len(dts)):
            filas.append(
                {
                    "id_service": hogar,
                    "dt": pd.Timestamp(dts[h_step]),
                    "cons_real": float(y_true[i, h_step, 0]),
                    "cons_gru": float(y_pred_gru[i, h_step, 0]),
                    "cons_b24": float(y_pred_b24[i, h_step, 0]),
                    "cons_b168": float(y_pred_b168[i, h_step, 0]),
                    "react_real": float(y_true[i, h_step, 1]),
                    "react_gru": float(y_pred_gru[i, h_step, 1]),
                    "react_b24": float(y_pred_b24[i, h_step, 1]),
                    "react_b168": float(y_pred_b168[i, h_step, 1]),
                }
            )
    df_p = pd.DataFrame(filas)
    df_p["hora"] = df_p["dt"].dt.hour
    df_p["dia_semana"] = df_p["dt"].dt.dayofweek
    return df_p


# ---------------------------------------------------------------------------
# 6. Gráficas de diagnóstico del modelo GRU
# ---------------------------------------------------------------------------
def generar_graficas_modelo(
    df_grid: pd.DataFrame,
    mejor_hist: dict[str, list[float]],
    df_comp: pd.DataFrame,
    df_pred_test: pd.DataFrame,
    modelo: GRUGlobalMultiSalida,
    mapa_hogar_id: dict[str, int],
    rutas: RutasProyecto,
) -> None:
    # --- Gráfica 9: Resultados del Grid Search + Curva de aprendizaje ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    df_g = df_grid.sort_values("val_loss").reset_index(drop=True)
    df_g["etiqueta"] = df_g.apply(
        lambda r: f"L={int(r['lookback'])}h | H={int(r['hidden_size'])} | d={r['dropout']}", axis=1
    )
    colores_g = ["#27ae60" if i == 0 else "#5dade2" for i in range(len(df_g))]
    sns.barplot(data=df_g, y="etiqueta", x="val_loss", palette=colores_g, hue="etiqueta", legend=False, ax=ax1)
    for i, fila in df_g.iterrows():
        ax1.text(fila["val_loss"] + 0.002, i, f"{fila['val_loss']:.4f} ({fila['tiempo_seg']:.0f}s)", va="center", fontsize=8.3)
    ax1.set_xlim(0, df_g["val_loss"].max() * 1.24)
    ax1.set_title("A. Comparación del Grid Search (pérdida Huber en Validación)")
    ax1.set_xlabel("Validation Huber Loss (menor es mejor)")
    ax1.set_ylabel("Configuración (lookback | hidden | dropout)")

    epocas = range(1, len(mejor_hist["train_loss"]) + 1)
    ax2.plot(epocas, mejor_hist["train_loss"], marker="o", linewidth=2, label="Train Loss", color="#2980b9")
    ax2.plot(epocas, mejor_hist["val_loss"], marker="o", linewidth=2, label="Validación Loss", color="#e74c3c")
    ax2.set_title("B. Curva de aprendizaje de la mejor GRU (Early Stopping)")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Huber Loss ponderada")
    ax2.legend()

    fig.suptitle("Evaluación del Grid Search y convergencia de la GRU Multi-Salida", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(rutas.graficas / "09_gru_grid_y_curvas_aprendizaje.png", bbox_inches="tight")
    plt.close(fig)

    # --- Gráfica 10: GRU vs Baselines + Error semanal (Lun–Dom) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    comp_cons = df_comp[df_comp["Objetivo"] == "cons (kWh/h)"].copy()
    melt_c = comp_cons.melt(
        id_vars="Modelo",
        value_vars=["WAPE_pct", "WAPE_hora_pico_pct", "Error_agregado_total_pct"],
        var_name="Metrica",
        value_name="Valor_pct",
    )
    mapa_m = {
        "WAPE_pct": "WAPE Horario (%)",
        "WAPE_hora_pico_pct": "WAPE Hora Pico 18–21h (%)",
        "Error_agregado_total_pct": "Error Agregado Mensual (%)",
    }
    melt_c["Metrica"] = melt_c["Metrica"].map(mapa_m)
    sns.barplot(data=melt_c, x="Metrica", y="Valor_pct", hue="Modelo", palette=["#27ae60", "#95a5a6", "#7f8c8d"], ax=ax1)
    ax1.set_title("A. Desempeño en Test (cons): GRU Multi-Salida vs. Baselines")
    ax1.set_xlabel("")
    ax1.set_ylabel("Error porcentual (%) — menor es mejor")
    ax1.legend(title="Modelo")

    # Panel B: WAPE por día de la semana (evaluación semanal completa)
    dias_lbl = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
    wape_dia = []
    for d in range(7):
        sub = df_pred_test[df_pred_test["dia_semana"] == d]
        for col, nom in [("cons_gru", "GRU Multi-Salida"), ("cons_b168", "Baseline t-168h"), ("cons_b24", "Baseline t-24h")]:
            w = 100.0 * np.sum(np.abs(sub[col] - sub["cons_real"])) / max(np.sum(sub["cons_real"]), 1e-8)
            wape_dia.append({"dia": dias_lbl[d], "Modelo": nom, "WAPE_pct": w})
    df_wd = pd.DataFrame(wape_dia)
    sns.lineplot(data=df_wd, x="dia", y="WAPE_pct", hue="Modelo", marker="o", linewidth=2.2, palette=["#27ae60", "#7f8c8d", "#bdc3c7"], ax=ax2)
    ax2.set_title("B. Consistencia semanal en Test: WAPE de lunes a domingo")
    ax2.set_xlabel("Día de la semana")
    ax2.set_ylabel("WAPE horario (%)")
    ax2.legend(title="Modelo")

    fig.suptitle("Validación en Test (43 días / 1.032 horas por hogar): GRU vs. Baselines estacionales", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(rutas.graficas / "10_gru_vs_baseline_metricas.png", bbox_inches="tight")
    plt.close(fig)

    # --- Gráfica 11: Real vs Predicho durante 1 semana completa en Test (4 hogares clave) ---
    hogares_demo = ["H01", "H19", "H02", "H15"]
    titulos_demo = {
        "H01": "H01 — Resiliente (bajo consumo)",
        "H19": "H19 — Crítico (mayor consumo)",
        "H02": "H02 — En Transición (consumo nocturno)",
        "H15": "H15 — Crítico (Prosumer solar + alta reactiva)",
    }
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    for ax, h in zip(axes.flat, hogares_demo):
        sub = df_pred_test[df_pred_test["id_service"] == h].sort_values("dt").head(168)  # 7 días = 168h
        ax.plot(sub["dt"], sub["cons_real"], label="Consumo Real (kWh/h)", color="#2c3e50", linewidth=1.6, alpha=0.9)
        ax.plot(sub["dt"], sub["cons_gru"], label="Consumo GRU (kWh/h)", color="#e74c3c", linewidth=1.5, linestyle="--")
        ax.fill_between(sub["dt"], 0, sub["react_real"], color="#16a085", alpha=0.18, label="Reactiva ex. Real")
        ax.plot(sub["dt"], sub["react_gru"], color="#16a085", linewidth=1.2, linestyle=":", label="Reactiva ex. GRU")
        ax.set_title(titulos_demo[h])
        ax.set_ylabel("kWh/h | kVArh/h")
        ax.tick_params(axis="x", rotation=25)
        ax.legend(loc="upper right", fontsize=7.8, ncol=2)

    fig.suptitle("Pronóstico Multi-Salida de la GRU durante 1 semana completa en Test (168 horas)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(rutas.graficas / "11_gru_real_vs_predicho_semana.png", bbox_inches="tight")
    plt.close(fig)

    # --- Gráfica 12: Proyección 2D (PCA) de los Embeddings aprendidos por hogar ---
    emb_pesos = modelo.embedding.weight.detach().numpy()
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(emb_pesos)
    inv_mapa = {v: k for k, v in mapa_hogar_id.items()}
    df_emb = pd.DataFrame(
        {"id_service": [inv_mapa[i] for i in range(len(inv_mapa))], "PC1": coords[:, 0], "PC2": coords[:, 1]}
    )

    ruta_ice = rutas.tablas / "ice_consolidado_hogares.csv"
    if ruta_ice.exists():
        ice_df = pd.read_csv(ruta_ice)[["id_service", "categoria_ICE", "ICE"]]
        df_emb = df_emb.merge(ice_df, on="id_service", how="left")
    else:
        df_emb["categoria_ICE"] = "Sin etiqueta"
        df_emb["ICE"] = 60.0

    colores_cat = {"Resiliente": "#27ae60", "En Transición": "#f39c12", "Crítico": "#c0392b"}
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    sns.scatterplot(
        data=df_emb,
        x="PC1",
        y="PC2",
        hue="categoria_ICE",
        palette=colores_cat,
        s=180,
        edgecolor="#2c3e50",
        linewidth=0.8,
        ax=ax,
    )
    for _, fila in df_emb.iterrows():
        ax.annotate(
            fila["id_service"],
            (fila["PC1"], fila["PC2"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_title("Espacio latente (PCA 2D) de los Embeddings aprendidos por la GRU por hogar")
    ax.set_xlabel(f"Componente Principal 1 ({pca.explained_variance_ratio_[0]*100:.1f}% var.)")
    ax.set_ylabel(f"Componente Principal 2 ({pca.explained_variance_ratio_[1]*100:.1f}% var.)")
    ax.legend(title="Categoría ICE")
    plt.tight_layout()
    plt.savefig(rutas.graficas / "12_gru_embeddings_2d.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Ejecución principal
# ---------------------------------------------------------------------------
def main() -> None:
    cfg = ConfigExperimento()
    rutas = RutasProyecto()
    rutas.preparar()
    fijar_semillas(cfg.semilla)
    configurar_graficas()

    print("1. Cargando datos con SQLite y construyendo variables temporales...")
    df_raw, mapa_hogar_id = cargar_y_enriquecer_datos(rutas)
    df_scaled, escaladores = escalar_sin_fuga(df_raw, cfg)
    df_scaled["cons_raw"] = df_raw["cons"].to_numpy()
    df_scaled["react_raw"] = df_raw["reactive_ex"].to_numpy()

    # Grilla de hiperparámetros (8 combinaciones: 2 lookbacks x 2 hidden x 2 dropouts)
    # Nota: el contexto semanal (168h) ya entra explícitamente vía `cons_roll168_mean`
    grilla_lookback = [48, 96]
    grilla_hidden = [32, 64]
    grilla_dropout = [0.1, 0.2]

    print("2. Ejecutando Grid Search sobre partición temporal estricta...")
    resultados_grid = []
    mejor_loss = float("inf")
    mejor_modelo = None
    mejor_config: dict[str, Any] = {}
    mejor_hist: dict[str, list[float]] = {}
    mejor_datos = None

    for lookback in grilla_lookback:
        datos_L = construir_ventanas(df_scaled, lookback=lookback, cfg=cfg)
        print(
            f"   Ventanas L={lookback}h -> Train: {len(datos_L['train']['X'])}, "
            f"Val: {len(datos_L['val']['X'])}, Test: {len(datos_L['test']['X'])}"
        )
        for hidden_size, dropout in itertools.product(grilla_hidden, grilla_dropout):
            modelo, info = entrenar_una_config(datos_L, hidden_size=hidden_size, dropout=dropout, cfg=cfg)
            print(
                f"   -> L={lookback:3d}h | H={hidden_size:2d} | drop={dropout:.1f} | "
                f"val_loss={info['mejor_val_loss']:.4f} | epocas={info['epocas_entrenadas']} | {info['tiempo_seg']:.1f}s"
            )
            resultados_grid.append(
                {
                    "lookback": lookback,
                    "hidden_size": hidden_size,
                    "dropout": dropout,
                    "val_loss": round(info["mejor_val_loss"], 5),
                    "epocas_entrenadas": info["epocas_entrenadas"],
                    "tiempo_seg": info["tiempo_seg"],
                }
            )
            if info["mejor_val_loss"] < mejor_loss:
                mejor_loss = info["mejor_val_loss"]
                mejor_modelo = modelo
                mejor_config = {"lookback": lookback, "hidden_size": hidden_size, "dropout": dropout}
                mejor_hist = info["historial"]
                mejor_datos = datos_L

    assert mejor_modelo is not None and mejor_datos is not None
    df_grid = pd.DataFrame(resultados_grid).sort_values("val_loss").reset_index(drop=True)
    df_grid.to_csv(rutas.tablas / "gru_resultados_grid.csv", index=False)

    print(f"\n3. Mejor configuración seleccionada en Validación: {mejor_config} (val_loss={mejor_loss:.4f})")

    # Evaluación final intocable en Test
    pred_test = predecir_desescalado(mejor_modelo, mejor_datos["test"], escaladores["scale_targets"])
    df_pred_test = aplanar_predicciones(
        y_true=mejor_datos["test"]["y_r"],
        y_pred_gru=pred_test,
        y_pred_b24=mejor_datos["test"]["base24"],
        y_pred_b168=mejor_datos["test"]["base168"],
        meta=mejor_datos["test"]["meta"],
    )
    df_pred_test.round(5).to_csv(rutas.tablas / "gru_predicciones_test.csv", index=False)

    # Tabla comparativa global: GRU vs Baselines para ambos objetivos
    filas_comp = []
    horas_arr = df_pred_test["hora"].to_numpy()
    for obj_nom, col_real, col_gru, col_b24, col_b168 in [
        ("cons (kWh/h)", "cons_real", "cons_gru", "cons_b24", "cons_b168"),
        ("reactive_ex (kVArh/h)", "react_real", "react_gru", "react_b24", "react_b168"),
    ]:
        y_r = df_pred_test[col_real].to_numpy()
        m_b168 = calcular_metricas(y_r, df_pred_test[col_b168].to_numpy(), horas_arr)
        mae_ref = m_b168["MAE"]
        m_b24 = calcular_metricas(y_r, df_pred_test[col_b24].to_numpy(), horas_arr, mae_baseline=mae_ref)
        m_gru = calcular_metricas(y_r, df_pred_test[col_gru].to_numpy(), horas_arr, mae_baseline=mae_ref)

        for nom_mod, met in [("GRU Multi-Salida", m_gru), ("Baseline t-168h", m_b168), ("Baseline t-24h", m_b24)]:
            filas_comp.append({"Objetivo": obj_nom, "Modelo": nom_mod, **met})

    df_comp = pd.DataFrame(filas_comp)
    df_comp.round(4).to_csv(rutas.tablas / "gru_metricas_globales_vs_baseline.csv", index=False)

    # Métricas detalladas por hogar en Test
    filas_hh = []
    for h, sub in df_pred_test.groupby("id_service"):
        hrs = sub["hora"].to_numpy()
        mc_b = calcular_metricas(sub["cons_real"].to_numpy(), sub["cons_b168"].to_numpy(), hrs)
        mc_g = calcular_metricas(sub["cons_real"].to_numpy(), sub["cons_gru"].to_numpy(), hrs, mae_baseline=mc_b["MAE"])
        mr_b = calcular_metricas(sub["react_real"].to_numpy(), sub["react_b168"].to_numpy(), hrs)
        mr_g = calcular_metricas(sub["react_real"].to_numpy(), sub["react_gru"].to_numpy(), hrs, mae_baseline=mr_b["MAE"])
        filas_hh.append(
            {
                "id_service": h,
                "cons_MAE_gru": mc_g["MAE"],
                "cons_WAPE_gru_pct": mc_g["WAPE_pct"],
                "cons_Err_agregado_pct": mc_g["Error_agregado_total_pct"],
                "cons_Skill_vs_B168_pct": mc_g["Skill_vs_Base168_pct"],
                "react_MAE_gru": mr_g["MAE"],
                "react_WAPE_gru_pct": mr_g["WAPE_pct"],
                "react_Skill_vs_B168_pct": mr_g["Skill_vs_Base168_pct"],
            }
        )
    df_hh = pd.DataFrame(filas_hh).sort_values("cons_WAPE_gru_pct").reset_index(drop=True)
    df_hh.round(4).to_csv(rutas.tablas / "gru_metricas_por_hogar.csv", index=False)

    # Guardamos el mejor modelo y metadatos para la fase de simulación de El Niño
    torch.save(mejor_modelo.state_dict(), rutas.modelos / "gru_mejor_modelo.pt")
    with open(rutas.modelos / "gru_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "config_experimento": asdict(cfg),
                "mejor_config": mejor_config,
                "mapa_hogar_id": mapa_hogar_id,
                "features": TODAS_FEATURES,
                "scale_targets": escaladores["scale_targets"],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Generamos las 4 gráficas de diagnóstico del modelo
    generar_graficas_modelo(df_grid, mejor_hist, df_comp, df_pred_test, mejor_modelo, mapa_hogar_id, rutas)

    print("\n=== MÉTRICAS FINALES EN TEST (43 DÍAS / 1.032 HORAS POR HOGAR) ===")
    print(df_comp.round(4).to_string(index=False))
    print("\n=== RESUMEN POR HOGAR (TOP 5 MEJOR Y PEOR WAPE EN cons) ===")
    print(pd.concat([df_hh.head(5), df_hh.tail(5)]).round(3).to_string(index=False))
    print(f"\nModelo guardado en: {rutas.modelos / 'gru_mejor_modelo.pt'}")


if __name__ == "__main__":
    main()
