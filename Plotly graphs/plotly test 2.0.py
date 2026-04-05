import plotly.graph_objects as go
import numpy as np

rho = 1.225  # air density
A = 2.0      # area
v = np.linspace(0, 69.44, 200)

Cd_values = [0.2, 0.3, 0.4, 0.5]  # Different drag coefficients

fig = go.Figure()

for Cd in Cd_values:
    Fd = 0.5 * rho * v**2 * Cd * A
    fig.add_trace(go.Scatter(
        x=v,
        y=Fd,
        mode='lines',
        name=f'Cd = {Cd}'
    ))

fig.update_layout(
    title='Drag Force vs Velocity for Different Cd Values',
    xaxis_title='Velocity (m/s)',
    yaxis_title='Drag Force (N)',
    template='plotly_dark'
)

fig.show()
