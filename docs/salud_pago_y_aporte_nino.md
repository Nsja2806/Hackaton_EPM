# Salud de pago (modelo supervisado) y aporte ante El Niño

## 1. Salud de pago
**Objetivo (supuesto del equipo):** `mora = 1` si la factura se pagó con más de 5 días de atraso o sigue sin pagar a la fecha de corte (14-sep-2026, inferida de `dias_mora.csv`); `0` en otro caso.

**Facturas modeladas: 293 de 345.** Se excluyen 27 `Cancelada` (reemplazadas), 4 `Pendiente` con fecha de pago (contradicción sin resolver) y 21 cuyo desenlace aún no es conocido. Tasa de mora: 40,6 % (119 positivos).

**Sin fuga de información:** cada variable se calcula con lo que se sabía en la fecha de emisión (solo pagos anteriores a esa fecha). Las medianas de imputación salen del entrenamiento.

**Variables finales:** tasa de pagos tardíos previos, nº de facturas vencidas abiertas, si la factura trae intereses de mora. Se probaron y descartaron: nº de facturas previas (proxy del calendario), monto de la factura (correlación negativa con mora, r = -0,16; no causal), y consumo AMI/reactiva (no mejoran).

| Validación | Modelo | AUC (IC 95 % por hogar) |
|---|---|---|
| Temporal (train < mar-2026) | Regresión logística | 0,83 (0,68–0,93) |
| | Regla simple (abiertas + tasa previa) | 0,84 (0,69–0,94) |
| | Gradient boosting | 0,68 (0,52–0,81) |
| Hogares no vistos (GroupKFold) | Regresión logística | 0,71 (0,59–0,79) |
| | Gradient boosting | 0,75 (0,63–0,84) |
| | Regla simple | 0,71 (0,57–0,79) |

**Lectura honesta:** el modelo discrimina razonablemente, pero **no supera a una regla simple de historial** y los intervalos son amplios (22 hogares, facturas correlacionadas). La mora es sobre todo persistencia del comportamiento previo; las señales de consumo no aportan señal adicional medible aquí. Se usa la logística por ser interpretable y calibrada (Brier 0,18). `pilar_pago_modelo = 100·(1 − P(mora))` queda disponible para reemplazar el pilar descriptivo del ICE.

## 2. Aporte ante El Niño
Supuestos S1–S6 en el encabezado de `src/aporte_nino_punta_y_riesgo.py`.

- **MW en punta:** la punta coincidente de los 22 hogares es a las **20:00** (no se asume 19–22 h). Las rutas evitan **1,68 kW (23,8 %)**: 7,05 → 5,37 kW. Factor de coincidencia 0,85. Los picos propios de cada hogar se reparten entre 0:00 y 21:00 (12 de 22 hogares pican entre las 19 y las 21 h).
- **GWh:** 373,6 kWh/mes → 0,00224 GWh en 6 meses (22 hogares).
- **Clientes en riesgo:** 8 de 22 (36 %; IC 95 % Wilson 20–57 %) con P(mora) ≥ 0,5. El +25 % de tarifa encarece su factura en promedio ≈ 30.400 COP/mes; la ruta compensa ≈ 92 % del alza en conjunto (pero solo 30–39 % en H01, H06, H16).
- **Escalamiento a EPM** (2.835.290 usuarios de energía, cierre 2023; fuente: energiaestrategica.com, consultada 2-dic-2026): con 10 % de adopción, entre 10,8 y 21,7 MW en punta y entre 14,4 y 28,9 GWh en 6 meses según representatividad (0,5–1,0). Ver `nino_escalamiento_sensibilidad.csv`. **No es una proyección: depende de adopción y representatividad, ambas supuestas.**
