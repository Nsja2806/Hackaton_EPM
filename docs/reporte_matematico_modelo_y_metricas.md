# Reporte Técnico: Construcción Matemática del ICE, Modelo GRU Multi-Salida con Embedding y Guía de Métricas

**Proyecto:** Modelo Energético y Rutas de Resiliencia frente al Fenómeno del Niño (Hackatón EPM)  
**Alcance:** Formulación matemática de las funciones aplicadas en el Índice de Consumo Energético (ICE), la arquitectura de red neuronal **GRU Global Multi-Salida** (`[cons, reactive_ex]`) con capa de *Embedding* por hogar, y guía detallada para interpretar las métricas de evaluación.

---

## 1. Construcción Matemática del Índice de Consumo Energético (ICE)

El ICE resume el comportamiento técnico-energético y financiero de cada hogar $i \in \{1, \dots, 22\}$ en un puntaje continuo en $[0, 100]$, donde **100** representa resiliencia óptima y **0** representa vulnerabilidad crítica.

### 1.1. Funciones de normalización acotada (Winsorizing por umbrales de negocio)
Para evitar que valores atípicos extremos (como `H15`, con 453 días de mora y 85.4% de reactiva en exceso) compriman la escala de los demás hogares —problema típico del escalado Min-Max en muestras pequeñas—, se definen dos transformaciones lineales por tramos acotadas al intervalo $[0, 100]$:

* **Menor es mejor** (ej. consumo mensual en kWh, días de atraso, `%` multa reactiva):
$$f_{\downarrow}(x;\, a, b) = \operatorname{clip}\!\left(100 \cdot \frac{b - x}{b - a},\; 0,\; 100\right), \quad a < b$$
  donde $a$ es el umbral óptimo ($100\text{ pts}$) y $b$ es el umbral crítico ($0\text{ pts}$).

* **Mayor es mejor** (ej. factor de carga, puntualidad de pago):
$$f_{\uparrow}(x;\, a, b) = \operatorname{clip}\!\left(100 \cdot \frac{x - a}{b - a},\; 0,\; 100\right), \quad a < b$$
  donde $a$ es el umbral crítico ($0\text{ pts}$) y $b$ es el umbral óptimo ($100\text{ pts}$).

### 1.2. Formulación de los 4 pilares y del ICE ponderado

1. **Pilar 1 — Eficiencia del consumo ($P_1$, peso $30\%$):**
$$P_{1,i} = 0.65 \cdot f_{\downarrow}(C_{\text{mes},i};\, 130, 260) + 0.35 \cdot f_{\downarrow}(p_{10,i};\, 0.05, 0.20)$$
   * $C_{\text{mes},i} = 720 \cdot \bar{c}_i$: consumo mensual estimado (kWh/mes) contrastado contra el umbral regulatorio de subsistencia (**130 kWh/mes**, Estrato 3 en altitud $>1{,}000\text{ msnm}$).
   * $p_{10,i}$: percentil 10 del consumo horario (kWh/h), indicador de carga base o consumo *vampiro*.

2. **Pilar 2 — Perfil horario ($P_2$, peso $20\%$):**
$$P_{2,i} = 0.60 \cdot f_{\downarrow}(\%_{\text{pico},i};\, 16.7, 32.0) + 0.40 \cdot f_{\uparrow}(FC_{95,i};\, 0.20, 0.55)$$
   * $\%_{\text{pico},i} = 100 \cdot \frac{\sum_{h \in \{18..21\}} c_{i,h}}{\sum_{h} c_{i,h}}$: concentración del consumo en franja pico (18:00–21:00; en un perfil uniforme de 24h corresponde a $4/24 = 16.67\%$).
   * $FC_{95,i} = \frac{\bar{c}_i}{p_{95,i}}$: factor de carga robusto basado en el percentil 95.

3. **Pilar 3 — Eficiencia reactiva ($P_3$, peso $15\%$):**
$$P_{3,i} = 0.50 \cdot f_{\downarrow}(R_{\text{ex},i};\, 5.0, 40.0) + 0.50 \cdot f_{\downarrow}(M_{\text{fac},i};\, 2.0, 30.0)$$
   * $R_{\text{ex},i} = 100 \cdot \frac{\sum r^{\text{ex}}_{i,t}}{\sum c_{i,t}}$: razón porcentual de energía reactiva en exceso medida en `consumos.csv`.
   * $M_{\text{fac},i}$: porcentaje promedio de la factura pagado en penalización por reactiva en exceso (CREG Factor M) en `facturas.csv` (con `concepts` deduplicados).

4. **Pilar 4 — Salud de pago ($P_4$, peso $35\%$):**
$$P_{4,i} = 0.40 \cdot \text{Punt}_{i} + 0.35 \cdot f_{\downarrow}(\bar{d}_{\text{atraso},i};\, 0, 60) + 0.25 \cdot \left[0.5 \cdot \max(0,\, 100 - 25 \cdot N_{\text{venc},i}) + 0.5 \cdot (100 - \%_{\text{int},i})\right]$$
   * $\text{Punt}_{i}$: porcentaje de facturas exigibles pagadas a tiempo ($\text{fecha\_pago} \le \text{fecha\_vencimiento}$).
   * $\bar{d}_{\text{atraso},i}$: días promedio de atraso ponderando facturas pagadas tarde y facturas vencidas sin pagar.
   * $N_{\text{venc},i}$: número de facturas vencidas activas; $\%_{\text{int},i}$: porcentaje de facturas con cobro de `Intereses mora`.

5. **Índice consolidado y clasificación en 3 categorías:**
$$\text{ICE}_i = 0.30\,P_{1,i} + 0.20\,P_{2,i} + 0.15\,P_{3,i} + 0.35\,P_{4,i}$$
$$\text{Categoría}(\text{ICE}_i) = \begin{cases} \text{Crítico} & \text{si } \text{ICE}_i < 50 \\ \text{En Transición} & \text{si } 50 \le \text{ICE}_i < 75 \\ \text{Resiliente} & \text{si } \text{ICE}_i \ge 75 \end{cases}$$

> **Versión mensual sin fuga de datos ($\text{ICE}_{i,m}$):** En el panel hogar-mes (`ice_evolucion_mensual.csv`), los pilares $P_1, P_2, P_3$ se evalúan con las mediciones del mes $m$, mientras que $P_4$ se evalúa usando **únicamente las facturas emitidas y eventos de pago ocurridos hasta el cierre del mes $m$**, evitando usar información del futuro.

---

## 2. Construcción Matemática del Modelo GRU Global Multi-Salida con Embedding

El modelo pronostica simultáneamente el **consumo activo** ($\hat{c}$) y la **energía reactiva en exceso** ($\hat{r}$) para las próximas $H = 24$ horas de cualquier hogar $i$, dada una ventana histórica de longitud $L \in \{72, 168\}$ horas.

### 2.1. Preprocesamiento e ingeniería de variables

1. **Escalado robusto por hogar (ajustado solo en `train`):**
$$\tilde{x}_{i,t} = \frac{x_{i,t} - Q_{50}^{(i,\text{train})}}{\text{IQR}^{(i,\text{train})} + \varepsilon}, \qquad \text{IQR} = Q_{75} - Q_{25}$$
   El uso de mediana e IQR evita que picos extremos (ej. `H13` con 2.81 kWh/h) deformen la escala de entrenamiento.

2. **Codificación cíclica del tiempo:**
   Para preservar la continuidad periódica (ej. las 23:00 son adyacentes a las 00:00), toda variable temporal periódica $u$ de periodo $T$ se transforma al círculo unitario:
$$\phi_{\sin}(u) = \sin\!\left(\frac{2\pi u}{T}\right), \qquad \phi_{\cos}(u) = \cos\!\left(\frac{2\pi u}{T}\right)$$
   Se aplica a hora del día ($T=24$), día de la semana ($T=7$) y mes del año ($T=12$).

3. **Estadísticas móviles causales (sin fuga):**
   Para ventanas pasadas $W \in \{24, 168\}$ horas:
$$\mu_{i,t}^{(W)} = \frac{1}{W} \sum_{k=0}^{W-1} c_{i, t-k}, \qquad \sigma_{i,t}^{(W)} = \sqrt{\frac{1}{W} \sum_{k=0}^{W-1} \left(c_{i, t-k} - \mu_{i,t}^{(W)}\right)^2}$$

### 2.2. Capa de Embedding por hogar (`id_service`)
Cada hogar $i \in \{0, 1, \dots, 21\}$ se representa mediante un índice entero que consulta una matriz entrenable $\mathbf{E} \in \mathbb{R}^{22 \times d_e}$ (con $d_e = 6$):
$$\mathbf{e}_i = \mathbf{E}[i] \in \mathbb{R}^{d_e}$$
* A diferencia de *one-hot encoding* (22 columnas dispersas y ortogonales), el *embedding* aprende una **representación continua de baja dimensión** donde hogares con rutinas eléctricas parecidas quedan cercanos en el espacio latente.
* **Cómo se integra en la red:**
  1. Se concatena $\mathbf{e}_i$ al vector de entrada en cada paso de tiempo $\mathbf{x}'_{i,t} = [\mathbf{x}_{i,t} \,\|\, \mathbf{e}_i]$ para que las compuertas de la GRU adapten su memoria según el tipo de hogar (ej. prosumer vs. hogar nocturno).
  2. También puede concatenarse al estado oculto final $[\mathbf{h}_T \,\|\, \mathbf{e}_i]$ antes de la cabeza lineal para reforzar el nivel base de cada hogar.

### 2.3. Ecuaciones de la celda GRU (Gated Recurrent Unit)
En cada paso horario $t \in \{1, \dots, L\}$, la celda GRU actualiza su estado oculto $\mathbf{h}_t \in \mathbb{R}^{d_h}$ a partir de la entrada $\mathbf{x}'_t$ y el estado previo $\mathbf{h}_{t-1}$ mediante dos compuertas:

* **Compuerta de actualización (Update gate)** — decide cuánta memoria histórica conservar:
$$\mathbf{z}_t = \sigma\!\left(\mathbf{W}_z \mathbf{x}'_t + \mathbf{U}_z \mathbf{h}_{t-1} + \mathbf{b}_z\right)$$

* **Compuerta de reinicio (Reset gate)** — decide cuánto del pasado olvidar ante un cambio brusco (ej. encendido de carga):
$$\mathbf{r}_t = \sigma\!\left(\mathbf{W}_r \mathbf{x}'_t + \mathbf{U}_r \mathbf{h}_{t-1} + \mathbf{b}_r\right)$$

* **Estado candidato:**
$$\tilde{\mathbf{h}}_t = \tanh\!\left(\mathbf{W}_h \mathbf{x}'_t + \mathbf{U}_h (\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_h\right)$$

* **Estado oculto final en $t$:**
$$\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$$

donde $\sigma(u) = \frac{1}{1 + e^{-u}}$ es la función sigmoide y $\odot$ es el producto elemento a elemento (*Hadamard*). Entre capas (si `num_layers > 1`) y antes de la proyección final se aplica **Dropout** con probabilidad $p \in \{0.1, 0.2\}$ para regularización.

### 2.4. Cabeza Multi-Salida y restricción física de no negatividad
A partir del último estado oculto $\mathbf{h}_L$ (concatenado con $\mathbf{e}_i$), una proyección lineal genera una matriz de predicciones de tamaño $H \times 2$ ($24\text{ horas} \times 2\text{ variables}$):
$$\mathbf{Z}_i = \mathbf{W}_{\text{out}} [\mathbf{h}_L \,\|\, \mathbf{e}_i] + \mathbf{b}_{\text{out}} \in \mathbb{R}^{24 \times 2}$$
Para garantizar que ni el consumo activo ni la reactiva en exceso predichos sean negativos, se aplica la activación **Softplus** (versión suave y diferenciable de ReLU):
$$\hat{\mathbf{Y}}_i = \operatorname{Softplus}(\mathbf{Z}_i) = \ln\!\left(1 + e^{\mathbf{Z}_i}\right) = \big[\hat{c}_{i,t+1:t+24},\; \hat{r}^{\text{ex}}_{i,t+1:t+24}\big]$$

### 2.5. Función de pérdida Multi-Objetivo (Huber Loss) y optimización
Se emplea **Huber Loss (Smooth L1)** con parámetro $\delta$, que se comporta como error cuadrático (suave) para errores pequeños y como error absoluto (robusto ante picos extremos) para errores grandes:
$$\mathcal{L}_{\delta}(e) = \begin{cases} \frac{1}{2} e^2 & \text{si } |e| \le \delta \\ \delta \left(|e| - \frac{1}{2}\delta\right) & \text{si } |e| > \delta \end{cases}$$

Como `cons` y `reactive_ex` tienen magnitudes distintas (medias de ~0.21 kWh/h vs. ~0.03 kVArh/h), la pérdida se calcula sobre las salidas normalizadas (o con pesos $\alpha_c = 0.70$, $\alpha_r = 0.30$) para que ambas salidas reciban gradientes balanceados:
$$\mathcal{L}_{\text{total}} = \alpha_c \cdot \mathcal{L}_{\delta}(\hat{c} - c) + \alpha_r \cdot \mathcal{L}_{\delta}(\hat{r}^{\text{ex}} - r^{\text{ex}})$$

* **Optimizador:** **AdamW** (desacopla el decaimiento de pesos $\lambda$ para mejor generalización).
* **Estabilidad:** **Gradient Clipping** ($\|\nabla \theta\|_2 \le 1.0$) para prevenir explosión de gradientes en secuencias de 168 horas, más **`ReduceLROnPlateau`** y **`EarlyStopping`** sobre la pérdida de validación temporal.
* **Grid Search temporal:** selecciona la tupla $\theta^* = (L, d_h, p, \eta)$ que minimiza $\mathcal{L}_{\text{val}}(\theta)$ en el bloque de validación (`2026-07-01` a `2026-08-15`), manteniendo intacto el bloque de prueba (`2026-08-16` a `2026-09-28`).

---

## 3. Guía Detallada de Métricas de Evaluación e Interpretación

Las métricas se evalúan en **unidades físicas reales** (desescaladas: kWh/h para `cons` y kVArh/h para `reactive_ex`) sobre el conjunto de **Test**. El archivo disponible contiene 1.032 horas por hogar, del 16 de agosto de 2026 00:00 al 27 de septiembre de 2026 23:00 (43 días completos). Aunque el corte temporal previsto llega al 28 de septiembre, no hay una ventana completa de 24 horas para esa última fecha.

| Métrica | Fórmula | Unidades | Qué mide | Cómo se interpreta en este proyecto |
| :--- | :--- | :---: | :--- | :--- |
| **MAE** (*Mean Absolute Error*) | $\frac{1}{N}\sum_{t=1}^N \|y_t - \hat{y}_t\|$ | kWh/h o kVArh/h | Error promedio absoluto por hora. Trata todos los errores linealmente. | Es la métrica más directa para negocio. Dado que el consumo medio es ~**0.21 kWh/h**, un MAE de **0.04–0.06 kWh/h** indica un pronóstico muy sólido; $>0.10$ indica poca capacidad predictiva. |
| **RMSE** (*Root Mean Squared Error*) | $\sqrt{\frac{1}{N}\sum_{t=1}^N (y_t - \hat{y}_t)^2}$ | kWh/h o kVArh/h | Penaliza fuertemente errores grandes (picos mal predichos). | Siempre $\text{RMSE} \ge \text{MAE}$. Si $\text{RMSE} \gg \text{MAE}$ (ej. relación $>1.6\times$), indica que el modelo falla específicamente en **picos bruscos** (ej. `H13` o duchas eléctricas). |
| **WAPE** (*Weighted Absolute Percentage Error*) | $100 \cdot \frac{\sum \|y_t - \hat{y}_t\|}{\sum \|y_t\|}$ | `%` | Error porcentual total ponderado por volumen. **Reemplaza al MAPE** porque no explota cuando $y_t = 0$ (crítico en `H15`). | Permite comparar hogares grandes (`H19`) y pequeños (`H01`) en la misma escala. Referencia horaria residencial: **<20%** excelente, **20–30%** bueno/útil, **>35%** débil. |
| **Sesgo / MBE** (*Mean Bias Error*) | $\frac{1}{N}\sum_{t=1}^N (\hat{y}_t - y_t)$ | kWh/h | Tendencia sistemática a sobreestimar ($>0$) o subestimar ($<0$). | Debe estar muy cerca de **0**. Un sesgo positivo sistemático inflaría artificialmente la factura proyectada de El Niño; uno negativo ocultaría riesgo de perder el subsidio de 130 kWh. |
| **$R^2$** (*Coeficiente de determinación*) | $1 - \frac{\sum (y_t - \hat{y}_t)^2}{\sum (y_t - \bar{y})^2}$ | Adimensional $(-\infty, 1]$ | Proporción de la varianza horaria explicada por el modelo frente a predecir la media. | En consumo residencial horario (alta aleatoriedad humana), $R^2$ entre **0.45 y 0.70** es muy bueno; $<0$ indica que el modelo es peor que la media constante. |
| **Error en Hora Pico (18–21h)** | $\text{WAPE}$ o $\text{MAE}$ restringido a $h \in \{18..21\}$ | `%` / kWh/h | Precisión específica en las horas de mayor estrés de red y mayor peso en el Pilar 2 del ICE. | Si el error en pico es mucho mayor que el error global, el modelo suaviza demasiado las crestas nocturnas y subestimará el beneficio de desplazar cargas. |
| **Error Semanal / Mensual Agregado** | $100 \cdot \frac{\left|\sum \hat{y}_t - \sum y_t\right|}{\sum y_t}$ | `%` | Precisión sobre la energía total acumulada en 7 o 30 días (lo que finalmente cobra la factura). | Los errores horarios aleatorios tienden a cancelarse al sumar; este error debería ser mucho menor que el WAPE horario (**idealmente <5%–10%**). Es clave para confiar en el $\widehat{\text{ICE}}_{\text{futuro}}$. |
| **Skill Score vs. Baseline** | $100 \cdot \left(1 - \frac{\text{MAE}_{\text{GRU}}}{\text{MAE}_{\text{Baseline}}}\right)$ | `%` | Mejora porcentual real de la GRU frente al modelo ingenuo estacional (`t-24h` o `t-168h`). | **La prueba de fuego ante el jurado:** si es $>0\%$ (ej. **+15% a +30%**), demuestra objetivamente que la red neuronal agrega valor real sobre una regla simple. Si es $\le 0\%$, la red no se justifica. |

---

## 4. Evaluación Semanal con Horizonte `H = 24h`

Aunque la red predice bloques de **24 horas** (`H = 24`), la evaluación disponible genera ventanas diarias no solapadas sobre 1.032 horas por hogar (43 días completos). La simulación de El Niño **no** realiza un *rollout* recursivo de siete o treinta días: estima el consumo mensual como la media de las predicciones disponibles multiplicada por 720 horas. La proyección económica/energética a seis meses mantiene constantes los supuestos del escenario; no es un pronóstico de seis meses de la GRU.

## 5. Auditoría retrospectiva de salud de pago

La auditoría de `facturas.csv`, `dias_mora.csv`, `fecha_pago.csv` y
`cuentas.csv` no entrenó un modelo y no modifica la fórmula, pesos ni
umbrales del ICE. El pilar de salud de pago sigue siendo un resumen
retrospectivo, no una probabilidad supervisada de mora.

Como hipótesis descriptiva se evaluó `date_payment - date_expiration > 5`
días, exclusivamente para facturas `Pagada` con fechas disponibles y
cronología coherente. De 268 facturas pagadas, una se excluyó porque el pago
figura antes de `date` y 13 días antes del vencimiento; la secuencia requiere
confirmación si `date` representa la emisión. Los 267 casos restantes se
distribuyen en 91 pagos con más de cinco días de atraso y 176 pagos en o antes
de cinco días después del vencimiento. Esto describe atraso **condicionado a
que la factura terminó pagándose**; no estima riesgo individual futuro ni
incluye impagos persistentes. No se etiquetaron las 50 facturas pendientes ni
las 27 canceladas.

Se identificaron 9 contradicciones de estado/fecha: 4 filas `Pendiente` y 5
`Cancelada` tienen `date_payment`; no hay filas `Pagada` sin fecha. Además,
`facturas.csv` carece de `id_bill`. Aunque los 32 `id_bill` de `dias_mora.csv`
se encuentran en `fecha_pago.csv` y se pueden vincular exactamente con un
servicio, esa llave no está en `facturas.csv`, por lo que no se puede
identificar la factura correspondiente. No se deben unir esos datos por orden
de filas ni por similitud aproximada de fechas. La suma `due_date + days`
sugiere el 14 de septiembre de 2026 como corte común de las 32 filas, pero los
archivos no contienen una fecha de corte explícita que lo confirme.

**Conclusión de la auditoría:** el pilar de salud de pago del ICE es un
diagnóstico retrospectivo. El modelo supervisado de mora (`modelo_salud_pago.py`,
verificable en `docs/salud_pago_y_aporte_nino.md`: AUC 0,83 temporal y 0,71 en
hogares no vistos, IC 95 % amplios) se construyó con los supuestos allí
declarados. Para volverlo plenamente defendible hacen falta una llave `id_bill`
compartida, fecha de extracción y estados históricos, reglas explícitas de
objetivo y maduración (incluidas cancelaciones y pendientes), resolución de
fechas/estados inconsistentes, variables disponibles en el momento de
predicción y más hogares y periodos. La evaluación futura debe ser temporal,
evitar mezclar facturas del mismo hogar entre particiones cuando se mida
generalización a hogares nuevos y no usar variables posteriores al resultado.
Las métricas del modelo supervisado se reportan en `pago_modelo_metricas.csv`.
