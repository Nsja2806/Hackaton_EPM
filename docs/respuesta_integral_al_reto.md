# Respuesta al reto Innóvate Grupo EPM 2026

**Nicolás David Zambrano Murcia · Salomé Murillo Gaviria**
Universidad Nacional de Colombia - Sede Medellín

## Resumen

Con los datos de 22 hogares (lecturas horarias del medidor, facturas y pagos) armamos un índice por hogar (el ICE), recomendamos productos de EPM a cada uno y simulamos qué pasaría con el consumo y la factura si llega El Niño.

Lo que resultó:

- El ICE promedio hoy es 66,6 sobre 100: 4 hogares están bien, 15 en zona de advertencia y 3 en estado crítico.
- Con las rutas de acompañamiento, la simulación baja el consumo 373,6 kWh al mes (11,4 %) y la factura 533.382 COP al mes en total para los 22 hogares. En seis meses son 2,24 MWh y 3,2 millones de pesos.
- En la hora pico del grupo (8 p. m.) las rutas evitan 1,68 kW de 7,05 kW (23,8 %).
- 8 de 22 hogares (36 %) tienen una probabilidad de mora de 50 % o más, y son los que más sufrirían un alza de tarifa.

Lo que **no** es: los ahorros salen de supuestos nuestros (cuánto reduce cada ruta), no de un piloto. Son escenarios, no promesas.

## Cómo se conectan las etapas

```text
Lecturas + facturas + pagos
        ↓
Perfiles de consumo (firmas del medidor, grupos G1–G5)
        ↓
ICE por hogar: 4 pilares, puntaje de 0 a 100 y semáforo
        ↓
Ruta de acompañamiento (R1–R6) + hasta 2 productos oficiales + App ICE
        ↓
Escenario El Niño sin ruta / con ruta
        ↓
Aporte: kW en punta, GWh y clientes en riesgo (usa la probabilidad de mora)
```

El pipeline completo se corre con `src/run_all.py` (el README explica cómo).

## Los cinco retos

### 1. Perfiles de consumo
Para cada hogar calculamos consumo base, energía reactiva, picos y horas de uso, y agrupamos con K-means los 21 hogares sin paneles solares. El hogar que inyecta energía a la red va aparte (G5). Quedan cinco grupos: G1 (1 hogar), G2 (9), G3 (7), G4 (4) y G5 (1).

Los nombres de los grupos (por ejemplo "motores o compresores frecuentes") son una interpretación de las señales del medidor. No sabemos qué aparatos hay en cada casa y no medimos qué tan estables son los grupos con tan pocos hogares.

### 2. Salud de pago
Es un modelo de regresión logística que estima la probabilidad de que una factura termine en mora (pago con más de 5 días de atraso, o sin pagar al 14 de septiembre de 2026). Usa tres datos: qué porcentaje de facturas anteriores pagó tarde, cuántas facturas vencidas tiene abiertas y si la factura trae intereses de mora. Entra 293 de las 345 facturas: se descartan las canceladas, las pendientes con fecha de pago y las que todavía no se sabe cómo terminaron.

El AUC es 0,83 con prueba en el tiempo y 0,71 con hogares que el modelo no vio. Una regla simple de historial lo iguala, y con 22 hogares los intervalos son amplios. El detalle está en `docs/salud_pago_y_aporte_nino.md`.

**¿Por qué no está dentro del ICE?** El pilar de pago del ICE ya usa ese mismo historial (puntualidad, atrasos, vencidas, intereses). Meter el modelo ahí contaría dos veces lo mismo. El ICE describe cómo va el hogar hoy; el modelo estima lo que viene y se usa para ver quién está en riesgo ante El Niño.

### 3. ICE
Puntaje de 0 a 100 con cuatro pilares: salud de pago (35 %), eficiencia de consumo (30 %), hábitos de horario (20 %) y calidad de energía, es decir, reactiva (15 %). Hasta 49 es "Pilas!", de 50 a 74 "No te confíes!" y desde 75 "Vas bien!". Los pesos y cortes los definimos nosotros; no hay una validación externa.

### 4. Portafolio sugerido
Cada hogar recibe una ruta según su pilar más débil y su perfil, hasta dos productos oficiales del portafolio de EPM (prepago, diagnóstico de eficiencia, EPM a tu puerta, solar comunitaria, solar, solar con baterías) y la App "Mi ICE EPM", que es una propuesta nuestra y no un producto del catálogo. En total son 60 recomendaciones: 38 de productos oficiales y 22 de la app. Cada una trae la señal de los datos que la origina y qué verificar antes de ofrecerla (`recomendaciones_personalizadas_por_hogar.csv`).

El orden de prioridad es una regla del equipo, no una medición de cuál producto funciona mejor. El ahorro se calcula por ruta completa, no por producto.

### 5. Estrategia ante El Niño
Simulamos seis meses con +8 % de demanda y +25 % de tarifa, con y sin ruta. Para el consumo base usamos el pronóstico de una red neuronal GRU (estima las próximas 24 horas): el promedio de sus predicciones por 720 horas da el mes. Por eso el consumo "sin ruta" (3.281,8 kWh) no es el histórico (3.293,5 kWh): es el pronóstico de agosto-septiembre (alrededor de 3.039 kWh) más el 8 %.

| Ruta | Hogares | Ahorro kWh/mes | Ahorro COP/mes | Ahorro COP en 6 meses |
|---|---:|---:|---:|---:|
| R1 | 1 | 4,8 | 55.667 | 334.001 |
| R2 | 3 | 58,3 | 98.361 | 590.167 |
| R3 | 7 | 209,8 | 250.361 | 1.502.166 |
| R4 | 5 | 58,7 | 77.269 | 463.619 |
| R5 | 4 | 31,0 | 35.452 | 212.719 |
| R6 | 2 | 11,0 | 16.272 | 97.633 |
| **Total** | **22** | **373,6** | **533.382** | **3.200.305** |

Si se llevara a todo EPM (2.835.290 usuarios de energía, cierre de 2023, fuente energiaestrategica.com, consultada el 2 de diciembre de 2026), con 10 % de adopción serían entre 10,8 y 21,7 MW en la punta y entre 14,4 y 28,9 GWh en seis meses. Es un ejercicio de sensibilidad: la adopción y qué tan representativos son los 22 hogares son supuestos.

## Datos: lo que encontramos

- 345 facturas: 268 pagadas, 50 pendientes y 27 canceladas.
- 9 facturas con estado y fecha de pago que no cuadran (4 pendientes y 5 canceladas con fecha de pago). Las canceladas las tratamos como facturas reemplazadas y no las contamos; las pendientes con fecha de pago no entran al modelo.
- `facturas.csv` no trae el código de factura (`id_bill`), así que no se pueden unir las facturas con los días de mora de forma exacta. No unimos por orden de filas ni por fechas parecidas.
- La fecha de corte (14 de septiembre de 2026) la sacamos de sumar vencimiento y días de mora; los archivos no la traen explícita.
- El GRU tiene predicciones de prueba hasta el 27 de septiembre a las 23:00, aunque las lecturas llegan al 28 a las 18:00.

## Límites

- 22 hogares no representan a todos los clientes de EPM, y las facturas de un mismo hogar no son independientes entre sí.
- El GRU mejora 10 % el error frente a repetir la semana anterior, pero sigue fallando bastante hora a hora (WAPE de 39 %). En el total del mes el error es de 4,1 %.
- Los porcentajes de reducción de cada ruta, la tarifa de 782 COP/kWh, el subsidio y el alumbrado son supuestos. No tenemos estrato ni ubicación de los hogares.
- Los pesos del ICE son nuestros.

## Qué haría falta para un piloto

1. Elegir un grupo de hogares con grupo de control, medir el consumo antes y después y registrar qué producto se usó de verdad.
2. Unificar el código de factura y resolver las contradicciones de estado y fecha, para volver a entrenar el modelo de mora con datos limpios.
3. Revisar en sitio techo, permisos e instalaciones antes de ofrecer paneles solares o reparaciones.
4. Probar la App "Mi ICE EPM" con usuarios reales para ver qué alertas cambian hábitos.

## Uso de inteligencia artificial

Para ser transparentes, usamos IA como apoyo en este trabajo. La principal herramienta fue **Claude (Anthropic)**, con la que:

- revisamos si el trabajo cumple los 5 retos y los 6 entregables, y buscamos contradicciones entre el código, los reportes y el dashboard;
- actualizamos el dashboard (salud de pago, aporte ante El Niño, ficha por hogar) y escribimos `src/generar_dashboard_y_fichas.py`;
- reescribimos los reportes en un lenguaje más simple y armamos el PDF;
- revisamos el código y las librerías necesarias para correrlo.

Parte del código y de los documentos de etapas anteriores se hizo con apoyo de un asistente de IA para programación (se ve en el historial de commits).

La IA no decidió los supuestos: la definición de mora, los pesos del ICE, el +8 % de demanda y +25 % de tarifa de El Niño y la reducción de cada ruta los revisó y los asumió el equipo. Las cifras salen de las tablas de `outputs/tablas/`. Los archivos de datos del reto no se publican en el repositorio.
