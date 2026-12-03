# Metodología de simulación del Fenómeno de El Niño

## 1. Objetivo

Explicar cómo se construyen los escenarios de El Niño para 22 hogares y cómo se
suma el ahorro de energía simulado con y sin las rutas. Los porcentajes de intervención son supuestos de
escenario; no son ahorros comprobados experimentalmente ni compromisos de EPM.

## 2. Datos utilizados

La simulación integra resultados preparados en etapas previas:

- `consumos.csv` contiene las lecturas históricas horarias y alimenta el
  entrenamiento/evaluación de la GRU y los indicadores de perfil de consumo.
- `cuentas.csv`, `facturas.csv`, `dias_mora.csv` y `fecha_pago.csv` son insumos
  de los indicadores ICE y del diagnóstico de hogares.
- `ice_consolidado_hogares.csv` aporta ICE, categoría, pilares y parámetros
  históricos del hogar; `05_firmas_electricas_grupos.csv` aporta la firma
  eléctrica y `gru_predicciones_test.csv` aporta las predicciones horarias.
- `portafolio.csv` contiene los productos que se asocian a las rutas.

El script de simulación usa principalmente esas tablas derivadas; no vuelve a
entrenar la GRU ni modifica las lecturas, el ICE o sus pesos.

### Qué es observado, predicho, supuesto y calculado

1. **Datos observados:** lecturas horarias históricas, información de facturación
   y pago, y variables que se resumieron en el ICE y las firmas eléctricas. La
   simulación usa estos insumos como diagnóstico y contexto, no como mediciones
   de un evento futuro de El Niño.
2. **Predicciones de la GRU:** valores horarios `cons_gru` y `react_gru` del
   conjunto de prueba. La GRU tiene horizonte de predicción de **24 horas**.
3. **Supuestos del equipo:** incremento de demanda y tarifa, duración de seis
   meses y factores de impacto asignados a las seis rutas. Los resultados de
   reducción no provienen de una intervención medida.
4. **Resultados simulados:** consumos, ICE y facturas recalculados aplicando esos
   supuestos a la línea base estimada. Son resultados condicionales al modelo y
   a los parámetros elegidos.

## 3. Funcionamiento de los escenarios

Para cada hogar, la consulta toma la media de las predicciones horarias GRU de
prueba y la multiplica por **720 horas** (un mes de 30 días):

`consumo_mensual_base = AVG(cons_gru) * 720`

La reactiva en exceso se estima de la misma manera con `react_gru`. Esta
operación resume las predicciones disponibles para producir una línea base
mensual estimada; **no** es un pronóstico directo de seis meses.

Por eso el consumo "sin ruta" (3.281,8 kWh/mes) no coincide con el promedio
histórico de los hogares (3.293,5 kWh/mes): la base de la GRU, que sale del
periodo de prueba (16 de agosto a 27 de septiembre), es de unos 3.039 kWh/mes, y
sobre ella se aplica el +8 %.

- **El Niño sin ruta:** aplica el aumento de demanda del 8 % a la estimación
  mensual de consumo y a la reactiva. Después aplica las modificaciones del ICE
  descritas en la sección 4.
- **El Niño con ruta:** parte del consumo del escenario sin ruta y aplica el
  factor `red_consumo` propio de la ruta asignada al hogar. También modifica
  los otros componentes técnicos y financieros del ICE según los factores de
  esa ruta.

La proyección acumulada de ahorro a seis meses multiplica por seis el ahorro
mensual simulado. Supone, por tanto, que durante todo ese periodo permanecen
constantes el escenario, la asignación de ruta y sus reducciones de consumo.
No incorpora variación mensual, estacionalidad futura ni adopción progresiva.

## 4. Supuestos de intervención y modificaciones del ICE

### Choque común del escenario sin ruta

La configuración existente fija:

- **Demanda:** `alza_demanda_nino = 0.08` (+8 %). Se aplica a consumo mensual,
  reactiva y percentil 10 (`p10`).
- **Tarifa:** `alza_tarifa_nino = 0.25` (+25 %), aplicado a la tarifa activa y
  a la tarifa de reactiva.
- **Duración:** seis meses.

Además, en el escenario sin ruta, el perfil de hora pico se incrementa 5 % con
tope de 45 %, el factor de carga baja 0.02 con piso de 0.10 y el pilar de pago
se reduce 10, 5 o 2 puntos según la vulnerabilidad del hogar y si supera
130 kWh/mes. Son reglas internas del escenario, no mediciones futuras.

### Factores de cada ruta

Los siguientes porcentajes son los valores existentes en `CATALOGO_RUTAS`.
`red_consumo` es la reducción supuesta aplicada al consumo del escenario sin
ruta. `red_base_p10` y `red_pico_rel` actúan sobre componentes distintos y no
deben interpretarse como reducciones adicionales del consumo mensual total.

| Ruta | Reducción supuesta del consumo mensual | Reducción de p10 | Reducción relativa de pico | Mejora absoluta del factor de carga | Reducción de reactiva en exceso | Mejora supuesta del pilar de pago |
|---|---:|---:|---:|---:|---:|---:|
| R1 | 5 % | 0 % | 22 % | +0.06 | 75 % | +45 puntos |
| R2 | 12 % | 20 % | 10 % | +0.04 | 65 % | +35 puntos |
| R3 | 16 % | 25 % | 12 % | +0.05 | 40 % | +12 puntos |
| R4 | 9 % | 10 % | 22 % | +0.07 | 35 % | +8 puntos |
| R5 | 6 % | 10 % | 10 % | +0.03 | 25 % | +28 puntos |
| R6 | 5 % | 8 % | 8 % | +0.02 | 25 % | +5 puntos |

Las mejoras de factor de carga son incrementos absolutos y se limitan a 0.65.
La participación pico posterior a la ruta tiene un piso de 15 %. El pilar de
pago posterior a la ruta se limita a 95 puntos. Ninguno de estos factores
representa un efecto experimentalmente verificado.

### Componentes del ICE

Se conservan los pesos y las fórmulas existentes:

- Eficiencia de consumo: **30 %** del ICE; combina consumo mensual (65 %) y p10
  (35 %).
- Perfil horario: **20 %**; combina participación pico (60 %) y factor de carga
  (40 %).
- Eficiencia reactiva: **15 %**; combina razón de reactiva en exceso (50 %) y
  porcentaje de multa reactiva en factura (50 %).
- Salud de pago: **35 %**.

En ambos escenarios se recalculan los primeros tres pilares con sus variables
ajustadas. En el escenario sin ruta se resta la penalización de liquidez al
pilar de pago de entrada. En el escenario con ruta se suma la mejora del pilar
de pago de la ruta, respetando los límites anteriores. El ICE total se calcula
con los pesos 0.30, 0.20, 0.15 y 0.35. No se modifican los pesos ni la
metodología existente del ICE.

## 5. Alcance temporal

La partición temporal configurada para la GRU es:

- **Entrenamiento:** hasta el 30 de junio de 2026.
- **Validación:** del 1 de julio al 15 de agosto de 2026.
- **Prueba:** del 16 de agosto al 28 de septiembre de 2026.

La predicción de la red es de 24 horas y la evaluación genera ventanas horarias
diarias. En los archivos disponibles, `gru_predicciones_test.csv` contiene
1.032 horas por hogar, desde el 16 de agosto de 2026 a las 00:00 hasta el
27 de septiembre de 2026 a las 23:00. Aunque las lecturas de `consumos.csv`
llegan al 28 de septiembre a las 18:00, no hay una ventana completa de prueba
de 24 horas que produzca predicciones hasta el final de ese día. Por ello, la
estimación mensual descrita arriba se calcula con las predicciones realmente
disponibles, y no se extiende artificialmente el conjunto de prueba.

## 6. Metodología de cálculo energético

Los indicadores se calculan desde `kwh_nino_sin_ruta` y
`kwh_nino_con_ruta`, una fila por hogar. No se vuelven a sumar lecturas horarias:
el total global es la suma de las estimaciones mensuales de los 22 hogares.

- **Ahorro mensual (kWh):** consumo sin intervención menos consumo con
  intervención.
- **Reducción (%):** ahorro mensual dividido por consumo mensual sin
  intervención, multiplicado por 100.
- **Ahorro a seis meses (kWh):** ahorro mensual multiplicado por seis.
- **Conversión:** 1 MWh = 1.000 kWh y 1 GWh = 1.000.000 kWh.

Los consumos de entrada conservan el redondeo a una décima que ya aplica el
script de simulación a las columnas `kwh_nino_*`; la consolidación no recupera
ni modifica decimales descartados. Se valida que haya 22 hogares únicos,
consumos numéricos no negativos, indicadores finales completos, fórmulas
correctas, equivalencia de sumas por hogar/ruta/global y conversiones de
unidades coherentes. Ante una inconsistencia, el script detiene la generación
con un mensaje explícito.

## 7. Metodología de cálculo económico

Las facturas son estimaciones mensuales en COP condicionadas a parámetros de
simulación, no a una tarifa verificada para cada hogar. Los valores configurados
son: tarifa activa base de **782 COP/kWh**, tarifa de reactiva de
**590 COP/kVArh**,
alumbrado de **4.800 COP**, umbral de **130 kWh**, subsidio de **15 %** sobre
los primeros 130 kWh y aumento tarifario del **25 %**. El cálculo resta el
subsidio configurado, suma el costo de reactiva estimada y alumbrado, y limita
el total a un mínimo de cero.

El ahorro mensual económico es la diferencia entre las facturas simuladas sin
y con ruta, limitada inferiormente a cero. El ahorro a seis meses se calcula
con el método económico original, que redondea importes por hogar antes de
sumarlos. Por ese redondeo, el total de seis meses puede diferir ligeramente
de seis veces el total mensual.

No hay información completa y validada de estrato y ubicación para los 22
hogares. Por ello, los parámetros tipo Estrato 3 no permiten representar la
factura real individual. Los resultados en COP son estimaciones sujetas a estos
supuestos; no son valores garantizados por EPM.

## 8. Resultados globales generados

Resultados calculados por `src/rutas_nino_y_portafolio.py` desde las 22 filas
de la simulación:

| Indicador | Resultado |
|---|---:|
| Hogares | 22 |
| Consumo mensual sin intervención | 3.281,8 kWh |
| Consumo mensual con intervención | 2.908,2 kWh |
| Ahorro energético mensual | 373,6 kWh |
| Reducción del consumo | 11,383997 % |
| Ahorro energético acumulado a seis meses | 2.241,6 kWh |
| Ahorro energético acumulado a seis meses | 2,2416 MWh |
| Ahorro energético acumulado a seis meses | 0,0022416 GWh |

Consolidación por ruta (ahorro energético mensual y reducción calculada sobre
los consumos de los hogares asignados):

| Ruta | Hogares | Ahorro mensual (kWh) | Reducción | Ahorro a seis meses (kWh) | Ahorro a seis meses (GWh) |
|---|---:|---:|---:|---:|---:|
| R1 | 1 | 4,8 | 4,989605 % | 28,8 | 0,0000288 |
| R2 | 3 | 58,3 | 12,010713 % | 349,8 | 0,0003498 |
| R3 | 7 | 209,8 | 16,001831 % | 1.258,8 | 0,0012588 |
| R4 | 5 | 58,7 | 9,005830 % | 352,2 | 0,0003522 |
| R5 | 4 | 31,0 | 5,993813 % | 186,0 | 0,0001860 |
| R6 | 2 | 11,0 | 4,997728 % | 66,0 | 0,0000660 |
| **Total** | **22** | **373,6** | **11,383997 %** | **2.241,6** | **0,0022416** |

El resultado económico de la corrida, conservando el cálculo monetario
existente, es **533.382 COP mensuales** y **3.200.305 COP acumulados en seis
meses**. Es una proyección bajo los supuestos descritos, no una promesa de
ahorro.

Los valores de esta sección se obtienen de `impacto_energetico_global.csv` y
`impacto_energetico_por_ruta.csv`. La salida por hogar se conserva en
`impacto_energetico_por_hogar.csv` y contiene los identificadores seudónimos
H01–H22; ninguno de estos nuevos archivos incluye lecturas horarias ni datos
originales de clientes.

## 9. Limitaciones e interpretación

- La media de predicciones del bloque de prueba, multiplicada por 720 horas,
  aproxima un mes; no es un pronóstico de un mes futuro validado como tal.
- El multiplicador de seis meses supone persistencia del escenario y de las
  reducciones. No equivale a una predicción de la GRU para seis meses.
- Los porcentajes de reducción son factores supuestos de las rutas, no ahorros
  experimentales ni resultados garantizados.
- Los valores económicos dependen de tarifas, subsidio, cargo de alumbrado y
  perfil de reactiva simplificados; faltan datos completos de estrato y
  ubicación para facturación individual.
- Los resultados son un ejercicio de escenarios para comparar supuestos sobre la
  misma línea base. No prueban que las rutas causen el ahorro ni aseguran que se
  cumpla.
