"""Ejecuta el pipeline completo en orden: python src/run_all.py [--saltar-gru]

Requiere los 6 CSV oficiales en data/ (no se publican en el repo).
--saltar-gru reutiliza outputs/modelos/gru_mejor_modelo.pt y las predicciones ya
generadas (el entrenamiento de la GRU es la etapa más lenta).
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
ETAPAS = [
    ("1. Exploración, firmas de consumo (perfiles)", "analisis_exploratorio.py"),
    ("2. ICE por hogar", "calculo_ice.py"),
    ("3. GRU de consumo (24 h)", "modelo_gru_consumo.py"),
    ("4. Rutas, portafolio y simulación El Niño", "rutas_nino_y_portafolio.py"),
    ("5. Salud de pago (modelo supervisado)", "modelo_salud_pago.py"),
    ("6. Aporte El Niño: MW en punta, GWh, clientes en riesgo", "aporte_nino_punta_y_riesgo.py"),
    ("7. Dashboard y fichas por hogar", "generar_dashboard_y_fichas.py"),
]

if __name__ == "__main__":
    saltar_gru = "--saltar-gru" in sys.argv
    for nombre, script in ETAPAS:
        if saltar_gru and script == "modelo_gru_consumo.py":
            print(f"== {nombre}: omitida (--saltar-gru)")
            continue
        print(f"\n== {nombre}")
        subprocess.run([sys.executable, str(SRC / script)], check=True, cwd=SRC.parent)
