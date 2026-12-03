"""Regenera dashboard_pitch.html (datos + secciones nuevas) y las fichas por hogar
a partir de outputs/tablas/. Uso: python src/generar_dashboard_y_fichas.py
Idempotente: lo inyectado va entre marcadores <!--GEN:...--> y /*GEN*/."""
import json, re, html
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parent.parent
T = R / "outputs" / "tablas"
rd = lambda f: pd.read_csv(T / f)
ice, rut, nino = rd("ice_consolidado_hogares.csv"), rd("rutas_nino_y_portafolio_hogares.csv"), rd("nino_aporte_por_hogar.csv")
rec, firm, glob = rd("recomendaciones_personalizadas_por_hogar.csv"), rd("05_firmas_electricas_grupos.csv"), rd("nino_aporte_global.csv").iloc[0]
met, coef, esc, hor = rd("pago_modelo_metricas.csv"), rd("pago_modelo_coeficientes.csv"), rd("nino_escalamiento_sensibilidad.csv"), rd("nino_perfil_horario_agregado.csv")
filt = rd("pago_modelo_filtrado.csv")

src = (R / "dashboard_pitch.html").read_text(encoding="utf-8")
# --- limpiar inyecciones previas (idempotencia)
src = re.sub(r"<!--GEN:(\w+)-->.*?<!--/GEN:\1-->", "", src, flags=re.S)
src = re.sub(r"/\*GEN\*/.*?/\*/GEN\*/", "", src, flags=re.S)

# --- textos amigables que ya tenía el dashboard (grupo, ruta, acción) por hogar
i0 = src.find("const DATA"); old = src[i0:src.find("monthly:", i0)]
pick = lambda k: {m.group(1): m.group(2) for m in re.finditer(r'id:"(H\d\d)".*?%s:"(.*?)"' % k, old, flags=re.S)}
grupo, rnom, acc = pick("grupo"), pick("ruta_nombre"), pick("accion")
FR = {"Eficiencia reactiva": "Calidad de energía", "Perfil horario (picos)": "Hábitos de horario"}

df = ice.merge(rut[["id_service", "codigo_ruta", "nombre_ruta", "kwh_nino_sin_ruta", "kwh_nino_con_ruta", "ice_nino_sin_ruta", "cat_nino_sin_ruta",
      "ice_nino_con_ruta", "cat_nino_con_ruta", "delta_ice", "factura_nino_sin_ruta_cop", "factura_nino_con_ruta_cop", "ahorro_mensual_cop",
      "ahorro_pct_factura", "ahorro_6m_nino_cop"]], on="id_service").merge(nino[["id_service", "prob_mora", "nivel_riesgo_mora", "alza_tarifaria_cop_mes",
      "alza_tarifaria_pct", "pct_alza_compensada_por_ruta", "hora_pico_propia", "kw_pico_propio_sin_ruta", "kw_pico_propio_con_ruta",
      "kw_evitado_en_punta_sistema", "en_riesgo_alza_tarifaria"]], on="id_service").merge(firm[["id_service", "inferencia_uso_energia"]], on="id_service")
prods = {}
for h, g in rec[rec.codigo_producto != "APP_ICE"].groupby("id_hogar"):
    g = g.assign(p=pd.to_numeric(g.prioridad_seleccion, errors="coerce")).sort_values("p", ascending=False)
    prods[h] = list(g.producto_recomendado.head(2))
ORD = list(rut.sort_values("ice_actual").id_service)  # mismo orden del dashboard (ICE ascendente)
homes = []
for h in ORD:
    r = df[df.id_service == h].iloc[0]
    homes.append(dict(id=h, ice_actual=round(r.ice_actual, 1) if "ice_actual" in r else round(r.ICE, 1), cat_actual=r.categoria_ICE, p_ef=round(r.pilar_eficiencia, 1),
        p_hor=round(r.pilar_horario, 1), p_reac=round(r.pilar_reactiva, 1), p_pago=round(r.pilar_pago, 1), pilar_debil=FR.get(r.pilar_mas_debil, r.pilar_mas_debil),
        cons_mes=round(r.cons_mensual_est_kwh, 1), pct_pico=round(r.pct_pico_18_21, 1), multa_reac=round(r.pct_multa_reactiva_prom, 1), vencidas=int(r.facturas_vencidas),
        puntualidad=round(r.pct_puntualidad_real, 1), grupo=grupo.get(h, r.grupo_firma), grupo_tec=r.grupo_firma, uso=r.inferencia_uso_energia, ruta=r.codigo_ruta,
        ruta_nombre=rnom.get(h, r.nombre_ruta), ruta_tec=r.nombre_ruta, kwh_sin=r.kwh_nino_sin_ruta, kwh_con=r.kwh_nino_con_ruta, ice_sin=r.ice_nino_sin_ruta,
        cat_sin=r.cat_nino_sin_ruta, ice_con=r.ice_nino_con_ruta, cat_con=r.cat_nino_con_ruta, delta_ice=r.delta_ice, fac_sin=int(r.factura_nino_sin_ruta_cop),
        fac_con=int(r.factura_nino_con_ruta_cop), ahorro_mes_cop=int(r.ahorro_mensual_cop), ahorro_6m_cop=int(r.ahorro_6m_nino_cop), ahorro_pct_fac=r.ahorro_pct_factura,
        ahorro_kwh_mes=round(r.kwh_nino_sin_ruta - r.kwh_nino_con_ruta, 1), productos=prods.get(h, []), accion=acc.get(h, ""),
        prob_mora=r.prob_mora, riesgo_mora=r.nivel_riesgo_mora, alza_cop=int(r.alza_tarifaria_cop_mes), alza_pct=r.alza_tarifaria_pct,
        comp_pct=r.pct_alza_compensada_por_ruta, hora_pico=int(r.hora_pico_propia), kw_pico=r.kw_pico_propio_sin_ruta, kw_pico_ruta=r.kw_pico_propio_con_ruta,
        en_riesgo=bool(r.en_riesgo_alza_tarifaria)))
# --- ¡OJO! ice_actual viene de la columna ICE del consolidado
for hm in homes: hm["ice_actual"] = round(float(ice.loc[ice.id_service == hm["id"], "ICE"].iloc[0]), 1)
cnt = lambda c: {k: int((df[c] == v).sum()) for k, v in dict(good="Resiliente", warn="En Transición", alert="Crítico").items()}
a, s, c = cnt("categoria_ICE"), cnt("cat_nino_sin_ruta"), cnt("cat_nino_con_ruta")
sc = {"actual": a, "sin": s, "con": c}
for k, col in zip(sc, ["ICE", "ice_nino_sin_ruta", "ice_nino_con_ruta"]): sc[k]["ice"] = f"{df[col].mean():.1f}".replace(".", ",")
fmt = lambda x: f"{x:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")
sc["actual"]["kwh"] = f"Promedio histórico: {fmt(df.cons_mensual_est_kwh.sum())} kWh/mes (22 hogares)"
sc["sin"]["kwh"] = f"Simulado (base GRU 24 h, choque +8 %): {fmt(df.kwh_nino_sin_ruta.sum())} kWh/mes"
sc["con"]["kwh"] = f"Simulado con ruta: {fmt(df.kwh_nino_con_ruta.sum())} kWh/mes ({-(1-df.kwh_nino_con_ruta.sum()/df.kwh_nino_sin_ruta.sum())*100:.1f} %)".replace(".", ",", 1)
sc["actual"].update(sub="Situación actual observada antes de un evento de El Niño", hl=f"Hoy {a['warn']+a['alert']} de 22 hogares están en «No te confíes!» o «Pilas!»: alta vulnerabilidad ante alzas.")
sc["sin"].update(sub="Escenario El Niño sin acompañamiento (+8 % demanda y +25 % tarifa)", hl=f"Sin acompañamiento, «Vas bien!» cae de {a['good']} a {s['good']} y «Pilas!» sube a {s['alert']}.")
sc["con"].update(sub="Escenario El Niño activando las Rutas EPM personalizadas por hogar", hl=f"Con ruta, {c['good']} hogares quedan en «Vas bien!» y {c['alert']} en «Pilas!».")
PN = {"PREPAGO": "Energía Prepago", "EFICIENCIA": "Diagnóstico de Eficiencia", "SOLAR_COMUNITARIA": "Solar Comunitaria (VPP)", "EPM_A_TU_PUERTA": "EPM a tu puerta", "SOLAR": "Solar", "SOLAR_BATERIAS": "Solar + Baterías"}
pc = rec[rec.codigo_producto != "APP_ICE"].codigo_producto.value_counts()
nota = {"PREPAGO": "Control del presupuesto diario y prevención de atrasos", "EFICIENCIA": "Visita técnica para ubicar pérdidas y reducir consumo",
        "SOLAR_COMUNITARIA": "Alivio en hora pico sin instalar equipos en casa", "EPM_A_TU_PUERTA": "Revisión de red interna o electrodomésticos", "SOLAR": "Evaluación de viabilidad solar", "SOLAR_BATERIAS": "Almacenar excedentes para la hora pico"}
colr = ["#006EB6", "#1B9C5E", "#2684C5", "#0D7377", "#82B926", "#F2B705"]
portfolio = [dict(name=PN[k], count=int(v), color=colr[i % 6], note=nota[k]) for i, (k, v) in enumerate(pc.items())]
# --- reemplazar bloques en DATA
def rep_block(text, key, nxt, js):
    p = text.find(key + ":", text.find("const DATA")); q = text.find(nxt, p)
    return text[:p] + f"{key}: {js},\n    " + text[q:]
src = rep_block(src, "homes", "monthly:", json.dumps(homes, ensure_ascii=False))
j0 = src.find("portfolio:", src.find("const DATA")); j1 = src.find("};", j0)
src = src[:j0] + "portfolio: " + json.dumps(portfolio, ensure_ascii=False) + "\n" + src[j1:]
s0 = src.find("const SCENARIOS"); s1 = src.find("};", s0) + 2
src = src[:s0] + "const SCENARIOS = " + json.dumps(sc, ensure_ascii=False) + ";" + src[s1:]
src = src.replace("(p.count / 14) * 100", f"(p.count / {int(pc.max())}) * 100")

# --- datos extra (salud de pago, El Niño, escalamiento)
g = glob
lab = lambda r: {"Regresión logística": "Regresión logística", "Gradient boosting": "Gradient boosting"}.get(r, r)
extra = dict(
  glob={k: (float(v) if k != "hogares" else int(v)) for k, v in g.items()},
  horas=hor.round(3).to_dict("records"),
  esc=esc[esc.factor_representatividad.isin([0.5, 1.0])].to_dict("records"),
  metr=met[["validacion", "modelo", "AUC", "AUC_IC95_inf", "AUC_IC95_sup"]].round(2).to_dict("records"),
  coef=coef.round(2).to_dict("records"),
  filtro={str(k): v for k, v in zip(filt.iloc[:, 0], filt.valor)},
  mora=sorted([dict(id=h["id"], p=h["prob_mora"], n=h["riesgo_mora"], v=h["vencidas"]) for h in homes], key=lambda x: -x["p"]))

NAV = '<a href="#pago" class="nav-link">Salud de pago</a> '
src = src.replace('<a href="#nino" class="nav-link">El Niño</a>', NAV + '<a href="#nino" class="nav-link">El Niño</a>', 1) if 'href="#pago"' not in src else src
src = src.replace('["resumen", "perfiles", "semaforo", "nino", "portafolio", "hogares"]', '["resumen", "perfiles", "semaforo", "pago", "nino", "portafolio", "hogares"]')

SEC_PAGO = """<!--GEN:pago--><section id="pago"><div class="section-header"><div class="section-bar"></div><div class="section-eyebrow">Salud de pago</div>
<h2 class="section-title">¿Qué hogares tienen más probabilidad de caer en mora?</h2>
<p class="section-desc">Modelo supervisado (regresión logística) sobre <strong id="pgN"></strong> facturas. Mora = pago con más de 5 días de atraso o factura vencida sin pagar al corte (14-sep-2026). Cada variable usa solo lo que se sabía el día que se emitió la factura. El ICE usa el historial de pago directamente (35 % del puntaje); este modelo estima la probabilidad de mora hacia adelante y alimenta la estrategia ante El Niño.</p></div>
<div class="grid-2"><div class="card"><h3 class="card-title">Qué tan bien discrimina (AUC)</h3><p class="card-subtitle">Intervalos de confianza 95 % por hogar</p><div id="pgMetrics"></div>
<p style="font-size:.8rem;color:var(--text-secondary);margin-top:12px;line-height:1.5"><strong>Lectura honesta:</strong> el modelo no supera una regla simple de historial y los intervalos son amplios (22 hogares). Las señales de consumo AMI no mejoraron la predicción. Es un indicador de priorización, no una probabilidad calibrada para toda EPM.</p>
<h3 class="card-title" style="margin-top:18px">Variables del modelo</h3><div id="pgCoef"></div></div>
<div class="card"><h3 class="card-title">Probabilidad de mora por hogar</h3><p class="card-subtitle">Clic en un hogar para abrir su ficha</p><div id="pgHomes" style="max-height:470px;overflow:auto"></div></div></div></section><!--/GEN:pago-->"""
SEC_NINO = """<!--GEN:aporte--><div class="card" style="margin-bottom:22px"><h3 class="card-title">Aporte de los clientes ante El Niño</h3><p class="card-subtitle">MW evitados en punta, GWh ahorrados y clientes en riesgo por alza tarifaria (22 hogares y escalamiento a EPM)</p>
<div class="grid-4" id="apKpis" style="margin:18px 0"></div>
<div class="grid-2"><div><h4 style="font-size:.9rem;font-weight:800;margin-bottom:6px">Demanda de los 22 hogares por hora (kW)</h4><div id="apHoras"></div></div>
<div><h4 style="font-size:.9rem;font-weight:800;margin-bottom:6px">Escalamiento a EPM (sensibilidad, no proyección)</h4><div id="apEsc"></div></div></div></div><!--/GEN:aporte-->"""
SEC_PIL = ""
src = src.replace('<section id="portafolio">', SEC_PAGO + '\n<section id="portafolio">', 1)
# bloque de aporte: justo antes del cierre de la sección nino
k = src.find('<section id="portafolio">'); k = src.rfind("</section>", 0, k)
# (la sección pago quedó antes de portafolio; el aporte va al final de nino, antes de pago)
kp = src.find("<!--GEN:pago-->"); kn = src.rfind("</section>", 0, kp)
src = src[:kn] + SEC_NINO + src[kn:]

JS = """/*GEN*/
const EXTRA = %s;
const pc1 = v => (v*100).toFixed(0)+" %%", n0 = v => Math.round(v).toLocaleString("es-CO"), n1 = v => v.toLocaleString("es-CO",{maximumFractionDigits:1}), n2 = v => v.toLocaleString("es-CO",{maximumFractionDigits:2}), a2 = v => v.toFixed(2).replace(".",",");
function renderPago(){
  document.getElementById("pgN").textContent = EXTRA.filtro.facturas_modeladas || 293;
  document.getElementById("pgMetrics").innerHTML = EXTRA.metr.map(m=>`<div style="margin:9px 0"><div style="display:flex;justify-content:space-between;font-size:.8rem"><span>${m.modelo} <span style="color:var(--text-secondary)">· ${m.validacion.startsWith("Temporal")?"temporal":"hogares no vistos"}</span></span><strong>${a2(m.AUC)} (${a2(m.AUC_IC95_inf)}–${a2(m.AUC_IC95_sup)})</strong></div><div class="bar-track" style="height:7px"><div class="bar-fill" style="width:${m.AUC*100}%%;background:${m.modelo.startsWith("Regresión logística")&&!m.modelo.includes("+")?"#0D7377":"#9BA7A3"}"></div></div></div>`).join("");
  document.getElementById("pgCoef").innerHTML = EXTRA.coef.map(c=>`<div style="display:flex;justify-content:space-between;font-size:.82rem;margin:6px 0"><span>${c.variable.replace(/_/g," ")}</span><strong>odds ×${a2(c.odds_ratio_por_1sd)} por 1 DE</strong></div>`).join("");
  document.getElementById("pgHomes").innerHTML = EXTRA.mora.map(m=>{const col=m.p>=.5?"#D9532F":m.p>=.25?"#F2B705":"#1B9C5E";return `<div style="cursor:pointer;margin:7px 0" onclick="selectHome('${m.id}');document.getElementById('hogares').scrollIntoView({behavior:'smooth'})"><div style="display:flex;justify-content:space-between;font-size:.82rem"><span><span class="home-id-badge">${m.id}</span> ${m.n}</span><strong>${pc1(m.p)}</strong></div><div class="bar-track" style="height:7px"><div class="bar-fill" style="width:${m.p*100}%%;background:${col}"></div></div></div>`}).join("");
}
function renderAporte(){
  const g=EXTRA.glob, k=(l,v,s)=>`<div class="mini-stat"><div class="mini-stat-label">${l}</div><div class="mini-stat-val">${v}</div><div style="font-size:.74rem;color:var(--text-secondary)">${s}</div></div>`;
  const e=EXTRA.esc.find(x=>x.adopcion==0.10&&x.factor_representatividad==1.0);
  document.getElementById("apKpis").innerHTML = k("kW evitados en punta ("+g.hora_punta_coincidente+":00)",n2(g.kW_evitados_en_punta)+" <span>kW</span>",`${n2(g.demanda_punta_sin_ruta_kW)} → ${n2(g.demanda_punta_con_ruta_kW)} kW (−${n1(g.pct_reduccion_en_punta)} %%)`)
   + k("Ahorro de energía",n1(g.ahorro_kwh_mes)+" <span>kWh/mes</span>",`${g.ahorro_gwh_6_meses.toLocaleString("es-CO",{maximumFractionDigits:5})} GWh en 6 meses`)
   + k("Clientes en riesgo por alza",g.clientes_en_riesgo_alza_tarifaria+" <span>de 22</span>",`${n1(g.pct_clientes_en_riesgo)} %% (IC 95 %% ${n0(g.pct_en_riesgo_IC95_inf)}–${n0(g.pct_en_riesgo_IC95_sup)} %%)`)
   + k("Si EPM adopta al 10 %%",n1(e.MW_evitados_en_punta)+" <span>MW</span>",`${n1(e.GWh_ahorrados_6_meses)} GWh en 6 meses · supuesto`);
  const mx=Math.max(...EXTRA.horas.map(h=>h.kW_sin_ruta));
  document.getElementById("apHoras").innerHTML = '<div style="display:flex;align-items:flex-end;gap:3px;height:130px">'+EXTRA.horas.map(h=>`<div title="${h.hora}:00 · sin ruta ${h.kW_sin_ruta} kW, con ruta ${h.kW_con_ruta} kW" style="flex:1;position:relative;height:100%%"><div style="position:absolute;bottom:0;width:100%%;height:${h.kW_sin_ruta/mx*100}%%;background:${h.hora==g.hora_punta_coincidente?"#D9532F":"#C9D3D0"};border-radius:3px 3px 0 0"></div><div style="position:absolute;bottom:0;width:100%%;height:${h.kW_con_ruta/mx*100}%%;background:#0D7377;border-radius:3px 3px 0 0;opacity:.85"></div></div>`).join("")+'</div><div style="display:flex;justify-content:space-between;font-size:.7rem;color:var(--text-secondary)"><span>0 h</span><span>12 h</span><span>23 h</span></div><div style="font-size:.76rem;margin-top:6px"><span style="color:#D9532F">■</span> sin ruta (punta) &nbsp;<span style="color:#0D7377">■</span> con ruta</div>';
  document.getElementById("apEsc").innerHTML = '<table style="width:100%%;font-size:.8rem;border-collapse:collapse"><tr style="text-align:left;color:var(--text-secondary)"><th>Adopción</th><th>Repres.</th><th>MW punta</th><th>GWh 6 m</th></tr>'+EXTRA.esc.map(r=>`<tr><td>${pc1(r.adopcion)}</td><td>${r.factor_representatividad}</td><td><strong>${n1(r.MW_evitados_en_punta)}</strong></td><td>${n1(r.GWh_ahorrados_6_meses)}</td></tr>`).join("")+'</table><p style="font-size:.74rem;color:var(--text-secondary);margin-top:8px">Base: 2.835.290 usuarios de energía de EPM (cierre 2023, energiaestrategica.com, consultada 2-dic-2026). Representatividad 0,5–1,0 y adopción son supuestos.</p>';
}
function fichaExtra(h){
  const rc=h.riesgo_mora==="Alto"?"#D9532F":h.riesgo_mora==="Medio"?"#F2B705":"#1B9C5E";
  return `<div class="mini-stat-grid" style="margin-bottom:14px"><div class="mini-stat"><div class="mini-stat-label">Prob. de mora (modelo)</div><div class="mini-stat-val" style="color:${rc}">${pc1(h.prob_mora)} <span>${h.riesgo_mora}</span></div></div>
  <div class="mini-stat"><div class="mini-stat-label">Alza El Niño sin ruta</div><div class="mini-stat-val">+${fmtCOP(h.alza_cop)} <span>/mes (+${fmtNum(h.alza_pct)}%%)</span></div></div>
  <div class="mini-stat"><div class="mini-stat-label">Ahorro de energía con ruta</div><div class="mini-stat-val" style="color:var(--emerald)">${fmtNum(h.ahorro_kwh_mes)} <span>kWh/mes</span></div></div>
  <div class="mini-stat"><div class="mini-stat-label">Pico propio · kW evitado</div><div class="mini-stat-val">${h.hora_pico}:00 <span>${a2(h.kw_pico)} → ${a2(h.kw_pico_ruta)} kW</span></div></div></div>
  ${h.en_riesgo?'<div style="font-size:.8rem;padding:8px 10px;border-radius:10px;background:rgba(217,83,47,.09);margin-bottom:12px"><strong>Cliente en riesgo por alza tarifaria</strong> (P(mora) ≥ 50 %%). La ruta compensa el '+fmtNum(h.comp_pct,0)+' %% del alza.</div>':''}
  <div style="font-size:.78rem;color:var(--text-secondary);margin-bottom:12px"><strong>Señal de uso (inferencia, no certeza):</strong> ${h.uso}</div>
  <div style="font-size:.78rem;color:var(--text-secondary);margin-bottom:12px">Ruta técnica: ${h.ruta_tec}</div>
  <a href="outputs/fichas/fichas_hogares.html#${h.id}" target="_blank" style="font-size:.8rem;font-weight:700;color:var(--teal)">Abrir ficha imprimible / PDF de ${h.id} &rarr;</a>`;
}
/*/GEN*/
""" % json.dumps(extra, ensure_ascii=False)
src = src.replace("// ==================== EVENTOS E INTERACTIVIDAD", JS + "// ==================== EVENTOS E INTERACTIVIDAD", 1)
src = src.replace("${fichaExtra(h)}", "").replace("<!-- Ruta y Productos recomendados -->", "${fichaExtra(h)}<!-- Ruta y Productos recomendados -->", 1)
if "renderPago();" not in src:
    src = re.sub(r'(renderPortfolioBars\(\);\s*)(selectHome\("H15"\);)', r'\1renderPago(); renderAporte(); \2', src, count=1)
assert "renderPago(); renderAporte();" in src
# --- sección de transparencia: ya no está pendiente el modelo de pago
src = src.replace("conciliar los 9 casos con contradicción estado/fecha antes de predecir mora futura.", "conciliar los 9 casos con contradicción estado/fecha para reentrenar el modelo de mora con etiquetas verificadas.")
MP = "<strong>Modelo de salud de pago y aporte El Niño:</strong> AUC 0,83 (temporal), MW en punta, GWh y clientes en riesgo. "
src = src.replace(MP, "").replace("<strong>Escenarios de El Niño:</strong>", MP + "<strong>Escenarios de El Niño:</strong>", 1)
(R / "dashboard_pitch.html").write_text(src, encoding="utf-8")

# ================= FICHAS POR HOGAR (fuera del dashboard) =================
cols = ["id", "ice_actual", "cat_actual", "pilar_debil", "grupo_tec", "ruta", "ruta_tec", "productos", "cons_mes", "kwh_sin", "kwh_con", "ahorro_kwh_mes",
        "fac_sin", "fac_con", "ahorro_mes_cop", "ahorro_6m_cop", "prob_mora", "riesgo_mora", "alza_cop", "hora_pico", "kw_pico", "kw_pico_ruta", "accion", "uso"]
fd = pd.DataFrame(homes)[cols].sort_values("id"); fd["productos"] = fd.productos.map(" + ".join)
fd.to_csv(T / "fichas_por_hogar.csv", index=False, encoding="utf-8-sig")
e = html.escape; cop = lambda v: "$" + f"{v:,.0f}".replace(",", ".")
(R / "outputs" / "fichas").mkdir(parents=True, exist_ok=True)
pages = []
for h in sorted(homes, key=lambda x: x["id"]):
    bars = "".join(f'<div class="b"><span>{n}</span><i><b style="width:{v}%"></b></i><em>{v:.0f}</em></div>' for n, v in
        [("Salud de pago (35 %)", h["p_pago"]), ("Eficiencia de consumo (30 %)", h["p_ef"]), ("Hábitos de horario (20 %)", h["p_hor"]), ("Calidad de energía (15 %)", h["p_reac"])])
    pages.append(f"""<section class="p" id="{h['id']}"><h1>Hogar {h['id']} <small>ICE {h['ice_actual']:.1f} · {e(h['cat_actual'])}</small></h1>
<p class="s">{e(h['grupo_tec'])} · pilar más débil: {e(h['pilar_debil'])}</p><h2>Subíndices del ICE</h2>{bars}
<h2>Oportunidad de mejora (escenario El Niño: +8 % demanda, +25 % tarifa)</h2><table><tr><td>Consumo sin ruta → con ruta</td><td><b>{h['kwh_sin']:.1f} → {h['kwh_con']:.1f} kWh/mes</b> (ahorro {h['ahorro_kwh_mes']:.1f} kWh)</td></tr>
<tr><td>Factura sin ruta → con ruta</td><td><b>{cop(h['fac_sin'])} → {cop(h['fac_con'])}</b> (ahorro {cop(h['ahorro_mes_cop'])}/mes · {cop(h['ahorro_6m_cop'])} en 6 meses)</td></tr>
<tr><td>Alza tarifaria sin ruta</td><td>+{cop(h['alza_cop'])}/mes (+{h['alza_pct']:.1f} %)</td></tr><tr><td>Probabilidad de mora (modelo)</td><td><b>{h['prob_mora']*100:.0f} %</b> · riesgo {e(h['riesgo_mora'])}</td></tr>
<tr><td>Pico propio</td><td>{h['hora_pico']}:00 · {h['kw_pico']:.2f} → {h['kw_pico_ruta']:.2f} kW con ruta</td></tr></table>
<h2>Portafolio sugerido</h2><p><b>{e(h['ruta'])} · {e(h['ruta_tec'])}</b><br>{e(' · '.join(h['productos']) or 'Sin producto oficial priorizado')} · App Mi ICE EPM (propuesta del equipo)</p>
<p>{e(h['accion'])}</p><h2>Señal de uso (inferencia, no certeza)</h2><p>{e(h['uso'])}</p>
<p class="n">Ahorros simulados por el paquete completo de la ruta bajo supuestos del equipo; no son resultados de un piloto.</p></section>""")
css = """body{font:14px system-ui,sans-serif;color:#1A2421;margin:0;background:#eef2f1}.p{background:#fff;max-width:760px;margin:18px auto;padding:28px 34px;border-radius:14px;page-break-after:always}
h1{margin:0;font-size:26px}h1 small{font-size:14px;color:#0D7377;font-weight:600}h2{font-size:13px;text-transform:uppercase;letter-spacing:.05em;color:#0D7377;margin:20px 0 8px}.s{color:#5A6562}
.b{display:flex;align-items:center;gap:10px;margin:5px 0}.b span{width:210px}.b i{flex:1;height:8px;background:#E4EAE8;border-radius:5px}.b b{display:block;height:8px;background:#0D7377;border-radius:5px}.b em{width:30px;font-style:normal;font-weight:700}
table{width:100%;border-collapse:collapse}td{padding:6px 4px;border-bottom:1px solid #E4EAE8;vertical-align:top}.n{font-size:12px;color:#5A6562}@media print{body{background:#fff}.p{margin:0;border-radius:0;box-shadow:none}}"""
(R / "outputs" / "fichas" / "fichas_hogares.html").write_text(f'<!doctype html><html lang="es"><meta charset="utf-8"><title>Fichas por hogar · ICE EPM 2026</title><style>{css}</style><body>{"".join(pages)}</body></html>', encoding="utf-8")
print("OK: dashboard_pitch.html, outputs/fichas/fichas_hogares.html, outputs/tablas/fichas_por_hogar.csv")
