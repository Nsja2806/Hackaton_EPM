# Respuesta integral al reto Innóvate Grupo EPM 2026

## Respuesta ejecutiva

EPM puede combinar lecturas horarias de consumo, facturación y pagos para
construir un perfil técnico y financiero por hogar, resumirlo en un ICE,
asignar una ruta con productos del portafolio y comparar escenarios de consumo
y factura ante El Niño. En este proyecto la cadena existe y produce salidas por
hogar y agregadas para 22 hogares.

La respuesta es **completa como prototipo de diagnóstico y simulación**, pero no
como sistema de predicción de mora ni como estimación de ahorros verificados.
La salud de pago es un indicador histórico del ICE, no una probabilidad de mora.
Los efectos de las rutas son supuestos definidos por el equipo, no resultados
de un piloto. La GRU predice 24 horas; la cifra mensual y la proyección a seis
meses se construyen después mediante agregación y extrapolación constantes.

En la corrida disponible, los hogares suman **3.281,8 kWh/mes sin ruta** y
**2.908,2 kWh/mes con ruta**. La diferencia simulada es **373,6 kWh/mes
(11,384 %)**, equivalente a **2.241,6 kWh o 2,2416 MWh en seis meses** bajo
supuestos constantes. El ahorro monetario de la corrida es **533.382 COP/mes**
y **3.200.305 COP/6 meses**, condicionado a tarifas y reglas de factura
configuradas; no es un ahorro garantizado por EPM.

## Cómo se conectan las etapas

```text
Lecturas + facturas + pagos
        ↓
Firmas de consumo e historial de pago (descriptivos)
        ↓
ICE por hogar: 4 pilares, puntaje y categoría
        ↓
Regla determinística: grupo + ICE + pilar débil + señales de mora/reactiva
        ↓
Ruta actual + selección individual de hasta 2 productos oficiales
        + App ICE propuesta cuando una señal del hogar la justifica
        ↓
Escenario El Niño sin ruta / con ruta
        ↓
Ahorro energético y económico por hogar, por ruta y global
```

La conexión se implementa en `rutas_nino_y_portafolio.py`: integra las tablas
de ICE, grupos de firma y predicciones GRU; conserva la ruta determinística y
ahora selecciona hasta dos productos oficiales según señales individuales. La
App ICE es una propuesta nueva del equipo y cuenta como una recomendación más,
no como un producto del catálogo. Los indicadores energéticos se calculan a
partir de las columnas de consumo de la simulación, no sumando de nuevo
lecturas horarias. Por tanto, las salidas sí alimentan las decisiones de la
etapa siguiente; no son cinco análisis totalmente independientes. La ejecución
completa sigue siendo manual: análisis exploratorio → ICE → GRU → rutas. No hay
un orquestador ni una guía de ejecución end-to-end en el README actual.

### Información analizada y tipo de evidencia

| Insumo | Alcance comprobado | Uso en la solución |
|---|---|---|
| `consumos.csv` | 249.450 lecturas horarias de 22 hogares, del 4 de abril de 2025 al 28 de septiembre de 2026 18:00 | Perfil de carga, señales de reactiva/inyección, ICE, grupos y entrenamiento/evaluación GRU |
| `facturas.csv` | 345 facturas, del 13 de mayo de 2025 al 11 de septiembre de 2026 | Estado, vencimiento, fecha de pago, conceptos facturados e historial de mora |
| `dias_mora.csv` + `fecha_pago.csv` | 32 registros de mora; `due_date + days` sugiere el 14 de septiembre de 2026 como fecha común, pero los archivos no incluyen un campo que confirme el corte; 324 relaciones con `id_bill` y servicio | Asociar esos registros de mora a un hogar, no a una fila de `facturas.csv` |
| `cuentas.csv` | 22 relaciones cuenta-hogar | Vincular lecturas y facturas |
| Tablas derivadas | ICE, grupos G1–G5 y 22.704 predicciones horarias de prueba | Integrar el diagnóstico y construir la línea base mensual simulada |
| `portafolio.csv` | 6 productos | Resolver códigos de producto en las rutas |

Para no mezclar evidencia con hipótesis, el proyecto debe leerse así:

| Tipo | Qué contiene | Qué no demuestra |
|---|---|---|
| Observado | Lecturas históricas, estados y fechas de facturas/pago y conceptos registrados | El efecto futuro de una ruta ni el equipo que causó una señal |
| Predicho | GRU: consumo activo y reactiva para las siguientes 24 horas en ventanas de prueba | Un pronóstico GRU directo de un mes o de seis meses |
| Supuesto | Choques de +8 % en demanda y +25 % en tarifa, reducciones por ruta y parámetros de factura | Ahorros experimentales o beneficios garantizados |
| Simulado | Consumo, ICE y factura recalculados bajo una ruta y un escenario determinados | Una estimación causal validada sin piloto |

## Auditoría de los componentes

### A. Perfiles de consumo — **Parcialmente cumplido**

- Hay variables por hogar sobre consumo medio, carga base, consumo inductivo y
  capacitivo, picos y franjas horarias. Se usa K-means para agrupar a los 21
  hogares sin inyección en cuatro firmas; el único hogar con inyección se
  asigna por regla al grupo G5 si tiene cualquier inyección. Los grupos
  actuales contienen G1: 1, G2: 9,
  G3: 7, G4: 4 y G5: 1 hogar.
- Las etiquetas de uso (por ejemplo, motores/compresores o cargas térmicas)
  son **inferencias a partir de señales agregadas del medidor**. No hay
  submedición por electrodoméstico; el sistema no identifica con certeza una
  nevera, ducha, plancha u otro equipo.
- Las señales permiten formular oportunidades como revisar la carga base,
  reducir picos o diagnosticar reactiva. La oportunidad cuantificada aparece
  en la simulación por ruta; no hay una medición experimental del potencial
  individual de cada equipo.
- La segmentación tiene una cohorte de 22 hogares y no se reportan métricas de
  estabilidad o calidad de clúster (por ejemplo, validación de separación o
  sensibilidad a cambios de muestra). Sus nombres deben tratarse como perfiles
  exploratorios, no como tipologías validadas para toda la población EPM.

### B. Salud de pago — **Parcialmente cumplido; modelo supervisado pendiente**

El ICE calcula un pilar de salud de pago con puntualidad histórica, días de
atraso ponderados, facturas vencidas e intereses de mora. También existe una
regla que prioriza ciertas rutas cuando el pilar de pago cae bajo un umbral.
Esto permite describir y priorizar historial observado, pero **no estima la
probabilidad futura de mora**. No hay variable objetivo documentada para
entrenamiento, modelo supervisado, partición de evaluación ni métricas
predictivas de mora.

Los archivos disponibles tienen 345 facturas para 22 hogares: 268 con estado
`Pagada`, 50 `Pendiente` y 27 `Cancelada`. Entre las 268 pagadas, 126 tienen
fecha de pago posterior al vencimiento y 142 se pagaron en o antes de esa
fecha. Para evaluar la hipótesis más específica de pago con **más de cinco
días** de atraso, se consideran únicamente facturas pagadas con fechas válidas
y cronología coherente:

| Resultado retrospectivo | Casos |
|---|---:|
| Etiquetables | 267 |
| Pago con más de 5 días de atraso (positivos) | 91 |
| Pago en o antes de 5 días después del vencimiento (negativos) | 176 |

Una factura pagada se excluyó porque su fecha de pago antecede a `date` y queda
13 días antes del vencimiento. Si `date` representa la emisión de la factura,
la secuencia es anómala y debe verificarse con el responsable de los datos. La
etiqueta de 267 casos describe **atraso observado entre facturas que finalmente
figuran como pagadas**. Los 91 casos positivos no son una probabilidad de mora
individual, no incluyen impagos persistentes y no permiten afirmar el riesgo
futuro de un hogar. Los 50 pendientes y 27 cancelados se mantienen aparte; no
se etiquetan sin una fecha de corte y una regla de maduración.

Se encontraron **9 contradicciones entre estado y fecha de pago**: 4 filas
`Pendiente` y 5 `Cancelada` tienen fecha de pago. No hay filas `Pagada` sin
fecha de pago. En los estados sin fecha hay 46 pendientes y 22 canceladas.
Estas contradicciones requieren conciliación; no se debe escoger
silenciosamente cuál campo prevalece.

#### Tratamiento de facturas `Cancelada`

La regla metodológica del ICE es excluir las facturas cuyo estado es
`Cancelada`, porque se consideran facturas reemplazadas y no facturas vigentes
adicionales del hogar. Esta es la convención usada para evitar contar dos veces
la factura original y su reemplazo; debe entenderse como una regla del análisis,
no como una validación independiente del proceso de anulación en el sistema
fuente.

El código excluye `state = 'Cancelada'` de las agregaciones directas de
`facturas.csv` tanto en el ICE consolidado como en el cálculo mensual. Con los
datos actuales, 27 de las 345 facturas están canceladas; esos filtros conservan
318 filas y ninguna de las 27 entra en esas agregaciones. Las cinco filas
`Cancelada` con fecha de pago registrada también se excluyen por su estado: la
fecha no prevalece automáticamente sobre `state`. Son las siguientes; se
muestran solo el hogar seudónimo y las fechas necesarias para exponer la
inconsistencia:

| Hogar | Fecha de factura | Vencimiento | Fecha de pago registrada | Diferencia frente al vencimiento |
|---|---|---|---|---:|
| H01 | 2026-02-11 | 2026-02-19 | 2026-02-12 | 7 días antes |
| H07 | 2026-02-11 | 2026-02-19 | 2026-02-12 | 7 días antes |
| H08 | 2025-06-11 | 2025-06-19 | 2025-08-03 | 45 días después |
| H08 | 2025-07-12 | 2025-07-20 | 2025-08-03 | 14 días después |
| H12 | 2026-02-11 | 2026-02-19 | 2026-02-12 | 7 días antes |

Por tanto, el hallazgo es una contradicción entre el estado `Cancelada` y una
fecha de pago informada; no basta por sí solo para afirmar que el pago se
liquidó correctamente ni para cambiar la clasificación de esas filas. Para
resolverlo se requiere conciliar el estado y la relación entre factura
reemplazada y factura sustituta en el sistema de origen.

La llave también limita la conciliación: `facturas.csv` no contiene `id_bill`,
mientras que `dias_mora.csv` sí lo contiene. Los 32 `id_bill` de mora aparecen
en `fecha_pago.csv`, que permite asociarlos exactamente a un `id_service`, pero
no a una fila de factura. Por eso no se enlaza `dias_mora.csv` con
`facturas.csv` por orden de filas, fechas aproximadas u otras coincidencias
heurísticas. `due_date + days` da el 14 de septiembre de 2026 para los 32
registros, lo que sugiere un corte común, pero no lo confirma: falta un campo
explícito de fecha de extracción.

La exclusión anterior puede verificarse para las agregaciones directas de
facturas, pero no para el conteo separado de cartera vencida: este se calcula
desde `dias_mora.csv` y se enlaza con `fecha_pago.csv` sin consultar el estado
de `facturas.csv`. Como falta `id_bill` en `facturas.csv`, no es posible
determinar si alguno de esos registros de mora corresponde a una factura
cancelada. No debe inferirse esa correspondencia por orden de filas o por
fechas aproximadas; se necesita una llave de factura compartida y reconciliada.

**Conclusión actual: diagnóstico retrospectivo, no modelo supervisado.** El
pilar de pago del ICE puede describir el historial disponible y apoyar reglas
transparentes de revisión o contacto; no debe interpretarse como una
probabilidad de mora. Para un modelo defendible se necesitan:

- `id_bill` estable en `facturas.csv` y en las tablas relacionadas, para
  reconciliar cada factura sin aproximaciones.
- Fecha de corte/extracción y un historial temporal de estados y pagos.
- Una definición del objetivo y su horizonte: atraso mayor a cinco días entre
  pagos completados o mora/impago a una fecha de observación. Deben definirse
  maduración, cancelaciones y casos todavía pendientes.
- Fechas y estados corregidos o explicados, incluida la anomalía de cronología.
- Variables disponibles en el instante de predicción; excluir fecha de pago y
  otros campos posteriores al resultado para evitar fuga de información.
- Más hogares y periodos para evaluar generalización.

Una partición temporal sería preferible a separar facturas aleatoriamente,
manteniendo las observaciones del mismo hogar agrupadas al evaluar hogares
nuevos. Como referencia de tamaño, una división ilustrativa de los 267 casos
produciría entrenamiento hasta marzo de 2026 (175 casos, 67 positivos),
validación abril-junio (51, 16 positivos) y prueba julio-septiembre (41, 8
positivos). La prueba es pequeña y contiene hogares ya observados; este diseño
no basta para sostener métricas robustas ni generalización a nuevos hogares.
No se entrenó un modelo ni se reportan métricas predictivas.

### C. Índice de Comportamiento Energético (ICE) — **Cumplido como índice interno**

Existe un ICE de 0 a 100 por hogar, formado por cuatro pilares interpretables:

| Pilar | Peso en el ICE | Señales principales |
|---|---:|---|
| Eficiencia de consumo | 30 % | Consumo mensual estimado y carga base p10 |
| Perfil horario | 20 % | Participación en hora pico y factor de carga |
| Eficiencia reactiva | 15 % | Reactiva en exceso y peso de su multa |
| Salud de pago | 35 % | Puntualidad, atraso, vencidas e intereses |

Las categorías son Crítico (<50), En Transición (50 a <75) y Resiliente
(≥75). En el consolidado actual hay 3 hogares Críticos, 15 En Transición y 4
Resilientes. El puntaje y el pilar más débil sí participan en la asignación de
ruta, junto con firma eléctrica, consumo y señales de pago/reactiva.

Los pesos y cortes son **parámetros definidos por el equipo** y descritos
matemáticamente; no se encontró calibración contra resultados de intervención
ni validación externa. El ICE es un índice de priorización explicable, no una
probabilidad de riesgo ni una certificación regulatoria de resiliencia.

**Corrección metodológica realizada:** el panel mensual rellenaba hacia atrás
la multa reactiva de meses anteriores a la primera factura disponible, usando
información futura pese a que se describía como “sin fuga”. Se cambió a
arrastre únicamente hacia adelante y cero cuando aún no hay una observación
anterior. Al regenerar el panel se actualizaron 31 filas: 26 valores mensuales
de multa, 25 puntajes ICE y 3 categorías mensuales (de Resiliente a En
Transición). El ICE consolidado, sus pesos y las rutas no cambiaron. El cero
previo a la primera factura es una convención por falta de observación, no una
medición de ausencia de multa, y debe interpretarse con cautela.

### D. Portafolio sugerido — **Parcialmente cumplido**

Las seis reglas de asignación de ruta y sus umbrales permanecen sin cambios.
Los productos de la tabla siguiente son los paquetes-base definidos en el
código; ya no se presentan automáticamente todos como recomendaciones finales
para cada hogar:

| Ruta | Señal que la activa principalmente | Productos asociados |
|---|---|---|
| R1 | Firma G5 (asignada por existencia de inyección) | Solar + baterías; EPM a tu puerta; prepago |
| R2 | Pilar de pago muy bajo o reactiva severa | Prepago; EPM a tu puerta; diagnóstico de eficiencia |
| R3 | Eficiencia débil o consumo alto en hogares resilientes | Diagnóstico de eficiencia; EPM a tu puerta; solar |
| R4 | Pilar de perfil horario débil | Solar comunitaria/VPP; diagnóstico de eficiencia |
| R5 | Pilar de salud de pago débil | Prepago; solar comunitaria/VPP |
| R6 | Hogar resiliente sin condición prioritaria anterior | Solar comunitaria/VPP; EPM a tu puerta |

La regla que asigna R1 comprueba la etiqueta G5, que a su vez se construye por
inyección mayor que cero; no aplica un segundo umbral de reactiva. En esta
muestra el único hogar G5 también presenta alta reactiva, pero la regla no debe
interpretarse como una prueba general de ese atributo.

#### Personalización incorporada

El nuevo archivo
[`recomendaciones_personalizadas_por_hogar.csv`](../outputs/tablas/recomendaciones_personalizadas_por_hogar.csv)
contiene **60 filas para los 22 hogares**: 22 propuestas App ICE y 38 productos
oficiales. Dieciséis hogares tienen tres recomendaciones y seis tienen dos.
Cada hogar recibe como máximo dos productos comerciales oficiales y una
funcionalidad App transversal, por lo que ninguno supera tres registros de
recomendación. Los códigos oficiales se validan contra `data/portafolio.csv`;
`APP_ICE` se identifica expresamente como propuesta nueva y no como producto
oficial.

El campo `nuevo_servicio_propuesto` del CSV de simulación conserva la idea
general del equipo; no es una lista final adicional que deba sumarse a los
productos. Para contar y consultar las recomendaciones individuales, la fuente
definitiva es el nuevo archivo personalizado.

Las recomendaciones comerciales mantienen un orden fijo por prioridad y
seleccionan hasta dos candidatos oficiales. Las prioridades son **rangos
ordinales definidos por el equipo**: no son probabilidades de éxito, beneficios
económicos ni el resultado de una optimización matemática. Si hay empate, se
ordena por código de producto. App ICE se presenta en una sección transversal
del mismo CSV, fuera de la lista de candidatos y sin prioridad comercial.

| Producto/código | Condición que activa el candidato | Prioridad y motivo | Clasificación | Verificación adicional antes de ofrecer |
|---|---|---|---|---|
| Energía prepago / `PREPAGO` | Pilar más débil de pago, `pilar_pago < 20` o al menos una factura vencida | 90 si coincide con pilar de pago débil o `pilar_pago < 20`; 70 si solo hay vencidas. La segunda señal es complementaria. | Necesidad observada | Confirmar condiciones comerciales, recargas, elegibilidad y aceptación del hogar. El atraso histórico no demuestra que prepago evite mora. |
| Solar + baterías / `SOLAR_BATERIAS` | Firma G5 | 100 por coincidencia con la señal que activa R1 | Evaluación técnica previa | Confirmar que existe instalación solar, permisos, capacidad, excedentes y factibilidad/costo de almacenamiento. G5 no prueba la existencia ni la capacidad de paneles. |
| EPM a tu puerta / `EPM_A_TU_PUERTA` | Pilar más débil reactivo, o firma G1/G2 | 80 por señal del pilar reactivo; 50 por firma inductiva inferida, de menor especificidad | Evaluación técnica previa | Confirmar que el servicio cubre el hallazgo. Ni reactiva elevada ni señal inductiva demuestran que pueda corregirse el factor de potencia. |
| Diagnóstico de eficiencia / `EFICIENCIA` | Pilar más débil de eficiencia, pilar horario, o consumo estimado `>150 kWh/mes` | 85 para pilar de eficiencia; 70 para perfil horario; 65 para consumo alto, usando el umbral ya presente en la regla R3 | Necesidad observada de diagnóstico | Acordar visita, revisar hallazgos con el hogar y medir antes/después de las medidas que se implementen. No identifica un aparato por sí sola. |
| Solar comunitaria / `SOLAR_COMUNITARIA` | Pilar más débil de perfil horario | 90 por coincidencia con la necesidad de perfil horario | Evaluación técnica previa | Confirmar disponibilidad, elegibilidad, cargas flexibles, consentimiento y condiciones de compensación. Consumo en hora pico no prueba flexibilidad. |
| Solar / `SOLAR` | Consumo estimado `>150 kWh/mes` | 60; prioridad complementaria porque solo se observa consumo, no viabilidad solar | Evaluación técnica previa | Revisar techo, permisos, orientación, sombra, estructura, conexión, dimensionamiento y tarifa. Consumo elevado no prueba que paneles sean viables. |
| App ICE / `APP_ICE` | Pilar más débil del hogar, usado para personalizar la funcionalidad transversal | No aplica: queda fuera del ranking comercial | Alternativa exploratoria por falta de información | Definir alcance, integración con datos, consentimiento y validar mediante piloto. Es una propuesta del equipo, no un producto oficial. |

Cada fila del CSV contiene la condición de candidatura, la evidencia y
justificación individual, la prioridad y su motivo, la clasificación de
elegibilidad y las verificaciones pendientes. También incluye los códigos
oficiales no seleccionados y explica si no cumplieron su condición o quedaron
fuera por el límite de dos productos comerciales. Una prioridad alta solo
define el orden de revisión, no convierte una opción condicionada en oferta
confirmada.

En algunos hogares puede elegirse un producto oficial de otra ruta si la
evidencia individual lo respalda; por ejemplo, H01 conserva R6, pero prepago se
prioriza por su pilar de pago y facturas vencidas. La ruta no cambia.

Como ejemplo adicional, H04 conserva R2 porque su pilar reactivo es menor que
el umbral existente; prepago no se prioriza porque sus señales de pago no
respaldan esa necesidad. En cambio, EPM a tu puerta se deja como recomendación
complementaria ante la señal reactiva, sin prometer que el servicio la corrija.
Los identificadores H01/H04 son seudónimos de las tablas, no identificadores
reales de cliente.

La salida energética y el ahorro COP sí están calculados por hogar y agregados
por ruta. Son **estimaciones del paquete completo de ruta** bajo supuestos; no
se copian ni atribuyen a cada producto. La tabla distingue que no hay beneficio
observado de una intervención por producto y que el ahorro individual por
producto no es cuantificable con estos datos. El ahorro simulado por hogar
permanece en `outputs/tablas/impacto_energetico_por_hogar.csv`.

### E. Estrategia ante El Niño — **Cumplido como simulación condicional**

Hay una ruta determinística por hogar. La regla consulta firma, categoría y
pilar más débil del ICE, consumo estimado y severidad de pago/reactiva. La
simulación produce consumo, ICE recalculado, factura estimada y diferencias
por hogar. La tabla global se deriva de las mismas 22 filas y la tabla por
ruta consolida las seis rutas.

La GRU predice **24 horas**. El archivo de prueba tiene 1.032 horas por hogar,
desde el 16 de agosto a las 00:00 hasta el 27 de septiembre de 2026 a las
23:00. El mes se estima con `media(cons_gru) × 720 horas`; no existe un
pronóstico directo de seis meses ni un *rollout* recursivo a 7/30 días en la
simulación.

Como contexto de precisión, las métricas guardadas para consumo son WAPE
38,97 %, R² 0,274, error agregado 4,11 % y mejora de MAE de 10,0 % frente al
baseline semanal (`t-168h`). Para reactiva: WAPE 51,78 %, R² 0,445, error
agregado 5,32 % y mejora de MAE de 12,1 % frente al mismo baseline. La GRU
supera ese baseline en estas métricas, pero los errores horarios siguen siendo
relevantes; el buen ajuste del total agregado no valida por sí solo el patrón
horario ni los supuestos de intervención.

## Resultados de la simulación

Los resultados energéticos del archivo global son:

| Indicador | Resultado |
|---|---:|
| Hogares | 22 |
| Consumo mensual sin intervención | 3.281,8 kWh |
| Consumo mensual con intervención | 2.908,2 kWh |
| Ahorro mensual simulado | 373,6 kWh |
| Reducción porcentual simulada | 11,384 % |
| Ahorro a seis meses | 2.241,6 kWh = 2,2416 MWh = 0,0022416 GWh |

Resumen por ruta:

| Ruta | Hogares | Ahorro energético mensual | Ahorro energético a 6 meses | Ahorro económico mensual estimado | Ahorro económico a 6 meses estimado |
|---|---:|---:|---:|---:|---:|
| R1 | 1 | 4,8 kWh | 28,8 kWh | 55.667 COP | 334.001 COP |
| R2 | 3 | 58,3 kWh | 349,8 kWh | 98.361 COP | 590.167 COP |
| R3 | 7 | 209,8 kWh | 1.258,8 kWh | 250.361 COP | 1.502.166 COP |
| R4 | 5 | 58,7 kWh | 352,2 kWh | 77.269 COP | 463.619 COP |
| R5 | 4 | 31,0 kWh | 186,0 kWh | 35.452 COP | 212.719 COP |
| R6 | 2 | 11,0 kWh | 66,0 kWh | 16.272 COP | 97.633 COP |
| **Total** | **22** | **373,6 kWh** | **2.241,6 kWh** | **533.382 COP** | **3.200.305 COP** |

La consolidación energética valida que los totales por hogar y por ruta
coincidan con el global. El cálculo monetario original redondea por hogar, por
lo que el acumulado económico de seis meses difiere en 13 COP de seis veces el
total mensual. Se conserva ese cálculo y se informa la diferencia.

Los detalles calculados se conservan en `impacto_energetico_por_hogar.csv` y
`impacto_energetico_por_ruta.csv`; el total está en
`impacto_energetico_global.csv`. La tabla original de rutas mantiene además
consumos, ICE, facturas, productos y acciones para cada hogar.

## Qué decisiones podría tomar EPM

Con las cautelas anteriores, EPM podría usar el prototipo para:

1. Identificar hogares con carga base alta, picos, consumo estimado alto o
   señales de reactiva y priorizar un diagnóstico, no atribuir un equipo
   específico sin inspección.
2. Organizar una prueba piloto por ruta y comparar qué señales explican mejor
   la aceptación, el cambio de consumo y la factura.
3. Priorizar contacto preventivo usando el historial del ICE y las facturas
   vencidas, sin presentar el puntaje como probabilidad de impago.
4. Dimensionar un escenario preliminar de ahorro y revisar qué supuestos
   dominan el resultado antes de comprometer recursos o comunicar beneficios.
5. Mejorar la calidad de datos y la medición de resultados para decidir si las
   rutas deben escalarse.

## Limitaciones y validación necesaria en un piloto

- **Muestra pequeña y correlacionada:** 22 hogares no representan por sí solos
  la diversidad de clientes de EPM. Facturas repetidas del mismo hogar no son
  observaciones independientes.
- **Datos de pago:** hay nueve contradicciones de estado/fecha, una cronología
  anómala y falta `id_bill` en `facturas.csv`. La etiqueta hipotética disponible
  solo cubre 267 pagos completados con fechas coherentes (91 con más de cinco
  días de atraso y 176 sin ese atraso). No mide riesgo individual ni permite
  etiquetar pendientes sin corte y maduración; el conjunto no permite defender
  probabilidades calibradas.
- **Reproducción:** las etapas se ejecutan como scripts separados y dependen de
  archivos intermedios; falta una orquestación y una guía de ejecución
  reproducible desde datos hasta resultados.
- **Perfil de uso:** no hay submedición de electrodomésticos; los nombres de
  grupo son interpretaciones de señales.
- **ICE:** pesos, umbrales y algunas convenciones ante datos faltantes son
  definidos por el equipo y no están validados contra resultados observados
  de una intervención.
- **GRU y ventana temporal:** el archivo cubre 43 días completos de prueba,
  hasta el 27 de septiembre, aunque el corte previsto mencione el 28. No hay
  predicción horaria completa para el 28 de septiembre. El reporte y el texto
  fuente de la gráfica se corrigieron, pero la imagen GRU ya generada conserva
  su rótulo anterior de 44 días; no se regeneró porque hacerlo ejecutaría el
  flujo de entrenamiento, que se mantuvo intacto.
- **Escenarios y facturas:** el +8 % de demanda, +25 % de tarifa, reducciones
  de cada ruta, tarifa base, subsidio, cargo de alumbrado y demás parámetros
  son supuestos. No existe información completa de estrato y ubicación para
  los 22 hogares. Los ahorros COP no son garantías de EPM.
- **Atribución:** el ahorro se asigna al paquete de ruta; no se ha medido el
  efecto causal de un producto individual ni la adopción real.

Un piloto debería registrar consumo horario antes y después, instalación o uso
efectivo del producto, fechas de intervención, tarifa y características
necesarias para comparar hogares. Conviene acordar por adelantado un grupo de
comparación o diseño escalonado, controlar estacionalidad y clima, medir
resultados durante varios ciclos de facturación y publicar intervalos de
incertidumbre. Para mora, se requiere una definición de objetivo y un horizonte
de observación común, datos reconciliados y evaluación temporal externa. Hasta
entonces, las cifras de este documento deben presentarse como **escenarios
calculados**, no como ahorros comprobados.

## Estado frente al reto

- **Cumplido:** perfiles exploratorios y agrupación no supervisada; ICE por
  hogar con cuatro pilares y categorías; reglas transparentes de selección de
  rutas; selección personalizada de hasta tres productos/recomendaciones por
  hogar con evidencia y acciones; escenarios por hogar y consolidación
  energética y económica.
- **Parcialmente cumplido:** inferencia de usos (no identifica equipos);
  viabilidad y ahorro atribuible a cada producto; validación del ICE y de los
  clústeres; proyección mensual basada en una media del test; modelo de salud
  de pago; interpretación económica por falta de datos tarifarios y de estrato
  completos.
- **Pendiente:** estimar una probabilidad supervisada de mora con etiquetas y
  validación fiables; medir causalmente los ahorros por producto/ruta;
  validar pesos, segmentación y supuestos con un piloto representativo; y
  reconciliar las inconsistencias de estado/fecha de pago y llave de factura.
