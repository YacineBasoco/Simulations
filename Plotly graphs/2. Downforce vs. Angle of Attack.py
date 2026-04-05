import plotly.graph_objects as go
import numpy as np

# Constants
rho = 1.225        # air density (kg/m^3)
v = 50             # velocity in m/s (about 180 km/h)
A = 1.5            # wing area in m^2

# Angle of attack (AoA) in degrees
angles_deg = np.linspace(-10, 20, 200)  # from slightly downforce-negative to high-positive
angles_rad = np.radians(angles_deg)

# Lift coefficient estimate (linear until stall)
Cl = 2 * np.pi * angles_rad

# Simulated Downforce (N)
downforce = 0.5 * rho * v**2 * Cl * A

# Plot
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=angles_deg,
    y=downforce,
    mode='lines',
    name='Downforce'
))

fig.update_layout(
    title='Downforce vs Angle of Attack',
    xaxis_title='Angle of Attack (degrees)',
    yaxis_title='Downforce (Newtons)',
    template='plotly_dark'
)

fig.show()
