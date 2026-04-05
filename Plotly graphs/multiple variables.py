import plotly.graph_objects as go
import numpy as np

v = np.linspace(0, 69.44, 200)

rho_values = [1.0, 1.225]
A_values = [1.0, 2.0]
Cd_values = [0.3, 0.4]

fig = go.Figure()

for rho in rho_values:
    for A in A_values:
        for Cd in Cd_values:
            Fd = 0.5 * rho * v**2 * Cd * A
            fig.add_trace(go.Scatter(
                x=v,
                y=Fd,
                mode='lines',
                name=f'ρ={rho}, A={A}, Cd={Cd}'
            ))

fig.update_layout(
    title='Drag Force vs Velocity (All Combos)',
    xaxis_title='Velocity (m/s)',
    yaxis_title='Drag Force (N)',
    template='plotly_dark'
)

fig.show()
