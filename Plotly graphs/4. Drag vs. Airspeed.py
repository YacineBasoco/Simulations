import plotly.graph_objects as go
import numpy as np
import math

while True:
    diameter_model = float(input("Diameter (mm)= ")) / 1000
    if diameter_model <= 0:
        print("Error, the fan's diameter must be a number above 0.")
        continue
    else:
        break
scale = 5/diameter_model
diameter_real = diameter_model * scale
while True:
    EF = float(input("Efficiency factor = "))
    if EF <= 0 or EF >= 1:
        print("Error: Efficiency factor must be between 0 and 1.")
        continue
    else:
        break

while True:
    try:
        kmh_list = [0]

        rpm_model = int(input("What is the rpm?\n"))
        rpm = rpm_model / math.sqrt(scale)
        kmh = round((((rpm * math.pi * diameter_real) / 60) * EF) * 3.6, 2)
        kmh_list.append(kmh)

        print(f"km/h = {kmh_list}")
        print(f"1:{scale:.1f}")
        print(kmh)
        break

    except ValueError:
        print("Invalid input, please enter numbers only.")
        continue

ms = kmh/3.6
rho = 1.225
Cd = 0.3
A = 2.0

v = np.linspace(0, ms, 200)

Fd = 0.5 * rho * v**2 * Cd * A

fig = go.Figure()
fig.add_trace(go.Scatter(x=v, y=Fd, mode='lines', name='Drag Force'))

fig.update_layout(
    title='Drag Force vs Velocity',
    xaxis_title='Velocity (m/s)',
    yaxis_title='Drag Force (N)',
    template='plotly_dark'
)

fig.show()
