import plotly.graph_objects as go
import numpy as np

rho = 1.225
A = 2.0
v = np.linspace(0, 69.44, 200)

Cd = 0.3

fig = go.Figure()

Fd = 0.5 * rho * v**2 * Cd * A
fig.add_trace(go.Scatter(x=v, y=Fd, mode='lines', name='Drag Force'))

fig.update_layout(
    title='Drag Force vs Velocity',
    xaxis_title='Velocity (m/s)',
    yaxis_title='Drag Force (N)',
    template='plotly_dark'
)

fig.show()
