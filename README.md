# Hackatón Innóvate Grupo EPM 2026 · Índice de Comportamiento Energético (ICE)

Solución a los 5 retos técnicos con datos de 22 hogares (H01–H22): consumo horario AMI, facturas y pagos.

| Reto | Qué hace | Script | Salidas principales |
|---|---|---|---|
| 1. Perfiles de consumo | Firmas horarias (carga base, inductiva, picos) y K-means; señales de uso tipo NILM | `src/analisis_exploratorio.py` | `05_firmas_electricas_grupos.csv` |
| 2. Salud de pago | Modelo supervisado: probabilidad de que una factura termine en mora | `src/modelo_salud_pago.py` | `pago_probabilidad_mora_por_hogar.csv`, `pago_modelo_metricas.csv` |
| 3. ICE | Puntaje 0–100 con 4 pilares y pesos justificados | `src/calculo_ice.py` | `ice_consolidado_hogares.csv` |
| 4. Portafolio sugerido | Hasta 2 productos oficiales por hogar, con la señal que los origina | `src/rutas_nino_y_portafolio.py` | `recomendaciones_personalizadas_por_hogar.csv` |
| 5. Estrategia El Niño | Simulación sin/con ruta; **MW evitados en punta, GWh, clientes en riesgo** | `src/rutas_nino_y_portafolio.py`, `src/aporte_nino_punta_y_riesgo.py` | `nino_aporte_global.csv`, `nino_escalamiento_sensibilidad.csv` |

Entregables: scripts reproducibles en `src/` (ETL, variables, modelos y scoring; `run_all.py` los corre en orden); dashboard en `dashboard_pitch.html`; fichas por hogar en `outputs/fichas/fichas_hogares.html` y `outputs/tablas/fichas_por_hogar.csv` (generadas por `src/generar_dashboard_y_fichas.py`); documentación en `docs/`; tablas en `outputs/tablas/`; gráficas en `outputs/graficas/`.

## Cómo ejecutarlo
```bash
# Python 3.12 (las versiones de requirements.txt son las que usamos)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Copiar los 6 CSV oficiales a data/ (NO se publican: ver .gitignore)
python src/run_all.py              # pipeline completo (la GRU es lo más lento)
python src/run_all.py --saltar-gru # reutiliza la GRU ya entrenada
```
Cada script también corre solo (`python src/modelo_salud_pago.py --datos data`).

## Resultados clave (22 hogares)
- **Salud de pago:** regresión logística con 3 variables de historial; AUC 0,83 en prueba temporal y 0,71 en hogares no vistos (IC 95 % amplios: ver `pago_modelo_metricas.csv`). Las señales de consumo AMI **no** mejoraron la predicción en esta muestra.
- **El Niño (22 hogares):** la punta coincidente es a las 20:00; las rutas evitan ≈1,68 kW (23,8 %) y 373,6 kWh/mes. 8 de 22 hogares (36 %; IC 95 % 20–57 %) están en riesgo por alza tarifaria.
- **Escalamiento a EPM:** es una sensibilidad, no una cifra única (`nino_escalamiento_sensibilidad.csv`).

## Supuestos y límites (resumen; detalle en `docs/`)
- 22 hogares no son una muestra aleatoria de EPM; los efectos de las rutas son supuestos del equipo, no resultados de un piloto.
- Mora = pago con más de 5 días de atraso o factura vencida sin pagar a la fecha de corte (14-sep-2026, inferida de `dias_mora.csv`). Las facturas "Cancelada" se excluyen (se tratan como reemplazadas) y los "Pendiente" con fecha de pago se descartan por contradicción.
- Los CSV de datos y las lecturas horarias no se publican, conforme a las reglas del reto.

## Uso de inteligencia artificial

Para ser transparentes, usamos IA como apoyo en este trabajo. Las principales herramientas fueron **Claude (Anthropic)** y **Gemini (Google)**, con la que:

- revisamos si el trabajo cumple los 5 retos y los 6 entregables, y buscamos contradicciones entre el código, los reportes y el dashboard;
- actualizamos el dashboard (salud de pago, aporte ante El Niño, ficha por hogar) y escribimos `src/generar_dashboard_y_fichas.py`;
- reescribimos los reportes en un lenguaje más simple y armamos el PDF;
- revisamos el código y las librerías necesarias para correrlo.

Parte del código y de los documentos de etapas anteriores se hizo con apoyo de un asistente de IA para programación (se ve en el historial de commits).

La IA no decidió los supuestos: la definición de mora, los pesos del ICE, el +8 % de demanda y +25 % de tarifa de El Niño y la reducción de cada ruta los revisó y los asumió el equipo. Las cifras salen de las tablas de `outputs/tablas/`. Los archivos de datos del reto no se publican en el repositorio.

