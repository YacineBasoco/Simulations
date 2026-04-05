import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.colors as colors
from matplotlib.colors import LinearSegmentedColormap

class InterstellarBlackHole:
    def __init__(self, width=150, height=100, black_hole_mass=5.0):
        self.width = width
        self.height = height
        self.center_x = width // 2
        self.center_y = height // 2
        self.black_hole_mass = black_hole_mass
        self.initial_mass = black_hole_mass

        # Physical constants (in simulation units)
        self.G = 1.0  # Gravitational constant
        self.c = 10.0  # Speed of light

        # Calculate Schwarzschild radius: r_s = 2GM/c²
        self.schwarzschild_radius = 2 * self.G * self.black_hole_mass / (self.c**2)

        # ISCO radius (Innermost Stable Circular Orbit)
        self.isco_radius = 6 * self.G * self.black_hole_mass / (self.c**2)

        # Particle tracking
        self.particles_consumed = 0
        self.total_mass_accreted = 0.0

        # Time control
        self.time_speed = 1.0
        self.total_time = 0.0

        # Particles list (empty initially - spawn only on click)
        self.particles = []

        # For storing light paths (photon sphere visualization)
        self.light_paths = []

        # For accretion disk visualization
        self.disk_particles = []

    def add_particle(self, x, y, vx=0, vy=0, mass=None):
        """Add a single particle at the specified position"""
        if mass is None:
            mass = 0.005 * self.black_hole_mass

        # Add some initial velocity if none provided
        if vx == 0 and vy == 0:
            # Small random velocity
            angle = np.random.uniform(0, 2*np.pi)
            speed = np.random.uniform(0.1, 0.3)
            vx = np.cos(angle) * speed
            vy = np.sin(angle) * speed

        particle = {
            'x': x,
            'y': y,
            'vx': vx,
            'vy': vy,
            'mass': mass,
            'trail_x': [x],
            'trail_y': [y],
            'trail_max': 50  # Length of particle trail
        }
        self.particles.append(particle)

    def relativistic_acceleration(self, x, y, vx, vy):
        """Calculate acceleration using GR-like physics"""
        dx = x - self.center_x
        dy = y - self.center_y
        r = np.sqrt(dx**2 + dy**2)

        # Avoid division by zero
        r = np.maximum(r, 0.01)

        # Unit vector pointing towards black hole
        r_hat_x = -dx / r
        r_hat_y = -dy / r

        # Base gravitational acceleration
        a_magnitude = self.G * self.black_hole_mass / (r**2)

        # Enhanced effects near the black hole for dramatic realism
        r_s = self.schwarzschild_radius

        if r < r_s * 2:
            # Very strong acceleration near event horizon
            enhancement = (r_s * 2 / r)**1.5
            a_magnitude *= enhancement
        elif r < r_s * 5:
            # Moderate enhancement in intermediate region
            enhancement = 1 + (r_s * 5 - r) / (r_s * 3)
            a_magnitude *= enhancement

        # Calculate acceleration components
        ax = a_magnitude * r_hat_x
        ay = a_magnitude * r_hat_y

        # Add frame dragging effect (rotation around black hole)
        if r > r_s and r < r_s * 10:
            # Stronger frame dragging closer to black hole
            frame_drag_strength = 0.3 * (r_s * 10 - r) / (r_s * 9)

            # Perpendicular velocity component (tangential)
            perp_x = -r_hat_y
            perp_y = r_hat_x

            ax += frame_drag_strength * perp_x
            ay += frame_drag_strength * perp_y

        return ax, ay

    def update_particles(self, dt=0.015):
        """Update all particles using relativistic physics"""
        dt *= self.time_speed
        self.total_time += dt

        particles_to_remove = []

        for i, particle in enumerate(self.particles):
            # Get current position and velocity
            x, y = particle['x'], particle['y']
            vx, vy = particle['vx'], particle['vy']

            # Calculate distance from black hole
            dx = x - self.center_x
            dy = y - self.center_y
            r = np.sqrt(dx**2 + dy**2)

            # Check if particle is consumed by black hole
            if r < self.schwarzschild_radius * 1.05:
                self.particles_consumed += 1
                self.total_mass_accreted += particle['mass']
                self.black_hole_mass += particle['mass']

                # Update Schwarzschild radius
                self.schwarzschild_radius = 2 * self.G * self.black_hole_mass / (self.c**2)
                self.isco_radius = 6 * self.G * self.black_hole_mass / (self.c**2)

                particles_to_remove.append(i)
                continue

            # Check if particle is out of bounds
            if x < 0 or x >= self.width or y < 0 or y >= self.height:
                particles_to_remove.append(i)
                continue

            # Calculate relativistic acceleration
            ax, ay = self.relativistic_acceleration(x, y, vx, vy)

            # Update velocity
            particle['vx'] += ax * dt
            particle['vy'] += ay * dt

            # Apply speed limit (can't exceed speed of light)
            speed = np.sqrt(particle['vx']**2 + particle['vy']**2)
            if speed > 0.8 * self.c:
                factor = (0.8 * self.c) / speed
                particle['vx'] *= factor
                particle['vy'] *= factor

            # Update position
            particle['x'] += particle['vx'] * dt
            particle['y'] += particle['vy'] * dt

            # Update trail
            particle['trail_x'].append(particle['x'])
            particle['trail_y'].append(particle['y'])

            # Limit trail length
            if len(particle['trail_x']) > particle['trail_max']:
                particle['trail_x'].pop(0)
                particle['trail_y'].pop(0)

        # Remove consumed or out-of-bounds particles
        for i in reversed(particles_to_remove):
            self.particles.pop(i)

    def calculate_accretion_disk_3d_view(self):
        """Calculate 3D-perspective view of accretion disk showing top, bottom, and side"""
        # Create coordinate grids
        x_coords = np.linspace(0, self.width, self.width)
        y_coords = np.linspace(0, self.height, self.height)
        X, Y = np.meshgrid(x_coords, y_coords)

        # Distance from black hole center
        dx = X - self.center_x
        dy = Y - self.center_y

        disk_intensity = np.zeros((self.height, self.width))

        # Disk parameters
        inner_radius = self.isco_radius
        outer_radius = self.isco_radius * 6
        disk_thickness = self.isco_radius * 0.8

        # Calculate 3D radial distance (accounting for perspective)
        # We're looking at the disk from a slight angle, not pure side view
        r_3d = np.sqrt(dx**2 + (dy * 0.3)**2)  # Compress Y for perspective

        # Height from disk plane (with perspective correction)
        height_from_center = np.abs(dy - self.center_y)

        # Create multiple disk regions for 3D effect

        # Main disk (equatorial plane)
        equatorial_mask = (r_3d >= inner_radius) & (r_3d <= outer_radius) & (height_from_center <= disk_thickness)

        # Upper and lower disk extensions (showing thickness)
        upper_disk_y = self.center_y + disk_thickness * 0.7
        lower_disk_y = self.center_y - disk_thickness * 0.7

        # Upper disk region
        upper_mask = (r_3d >= inner_radius * 1.1) & (r_3d <= outer_radius * 0.9) & \
                    (np.abs(Y - upper_disk_y) <= disk_thickness * 0.3)

        # Lower disk region
        lower_mask = (r_3d >= inner_radius * 1.1) & (r_3d <= outer_radius * 0.9) & \
                    (np.abs(Y - lower_disk_y) <= disk_thickness * 0.3)

        # Combine all disk regions
        total_disk_mask = equatorial_mask | upper_mask | lower_mask

        if np.any(total_disk_mask):
            # Calculate temperature and intensity for each region
            r_values = r_3d[total_disk_mask]
            y_values = Y[total_disk_mask]

            # Base temperature profile (hotter closer to black hole)
            radial_temp = (r_values / inner_radius)**(-0.75)

            # Height-based attenuation (equatorial plane is brightest)
            height_factor = np.abs(y_values - self.center_y)
            height_attenuation = np.exp(-height_factor**2 / (disk_thickness**2 * 0.3))

            # Different intensities for different regions
            intensity = np.zeros_like(r_values)

            # Equatorial region (brightest)
            equatorial_points = total_disk_mask & equatorial_mask
            if np.any(equatorial_points):
                eq_r = r_3d[equatorial_points]
                eq_temp = (eq_r / inner_radius)**(-0.75)
                eq_height = np.abs(Y[equatorial_points] - self.center_y)
                eq_attenuation = np.exp(-eq_height**2 / (disk_thickness**2 * 0.5))
                disk_intensity[equatorial_points] = eq_temp * eq_attenuation

            # Upper disk region (dimmer)
            upper_points = total_disk_mask & upper_mask
            if np.any(upper_points):
                up_r = r_3d[upper_points]
                up_temp = (up_r / inner_radius)**(-0.75) * 0.6  # Dimmer
                up_height = np.abs(Y[upper_points] - upper_disk_y)
                up_attenuation = np.exp(-up_height**2 / (disk_thickness**2 * 0.3))
                disk_intensity[upper_points] = up_temp * up_attenuation

            # Lower disk region (dimmer)
            lower_points = total_disk_mask & lower_mask
            if np.any(lower_points):
                low_r = r_3d[lower_points]
                low_temp = (low_r / inner_radius)**(-0.75) * 0.6  # Dimmer
                low_height = np.abs(Y[lower_points] - lower_disk_y)
                low_attenuation = np.exp(-low_height**2 / (disk_thickness**2 * 0.3))
                disk_intensity[lower_points] = low_temp * low_attenuation

            # Add turbulence across all regions
            turbulence = 1 + 0.2 * np.sin(self.total_time * 2 + r_3d * 0.3) * \
                        np.cos(self.total_time * 1.8 + Y * 0.2)
            disk_intensity[total_disk_mask] *= turbulence[total_disk_mask]

            # Normalize
            if np.max(disk_intensity) > 0:
                disk_intensity = disk_intensity / np.max(disk_intensity)

        return disk_intensity

    def generate_photon_sphere_3d(self):
        """Generate 3D photon sphere showing orbital light paths from multiple angles"""
        self.light_paths = []

        # Photon sphere is at 1.5 * schwarzschild_radius
        photon_radius = 1.5 * self.schwarzschild_radius

        # Generate multiple rings at different orientations to show 3D structure

        # Equatorial ring (main ring in the disk plane)
        num_points = 60
        angles = np.linspace(0, 2*np.pi, num_points)

        # Main equatorial photon ring
        path_x = self.center_x + photon_radius * np.cos(angles)
        path_y = self.center_y + photon_radius * 0.15 * np.sin(angles)  # Slightly flattened

        # Add dynamic oscillation
        oscillation = 0.8 * np.sin(self.total_time * 1.5)
        path_y += oscillation * 0.3

        equatorial_path = list(zip(path_x, path_y))
        self.light_paths.append(equatorial_path)

        # Upper tilted ring (showing 3D structure)
        upper_radius = photon_radius * 0.9
        upper_angles = np.linspace(0, 2*np.pi, 50)

        # Tilted perspective for upper ring
        upper_x = self.center_x + upper_radius * np.cos(upper_angles)
        upper_y = self.center_y + upper_radius * 0.4 * np.sin(upper_angles) + photon_radius * 0.3

        # Add different oscillation phase
        upper_oscillation = 0.6 * np.sin(self.total_time * 1.2 + np.pi/3)
        upper_y += upper_oscillation * 0.2

        upper_path = list(zip(upper_x, upper_y))
        self.light_paths.append(upper_path)

        # Lower tilted ring
        lower_radius = photon_radius * 0.9
        lower_angles = np.linspace(0, 2*np.pi, 50)

        lower_x = self.center_x + lower_radius * np.cos(lower_angles)
        lower_y = self.center_y + lower_radius * 0.4 * np.sin(lower_angles) - photon_radius * 0.3

        # Different oscillation for lower ring
        lower_oscillation = 0.6 * np.sin(self.total_time * 1.2 - np.pi/3)
        lower_y += lower_oscillation * 0.2

        lower_path = list(zip(lower_x, lower_y))
        self.light_paths.append(lower_path)

        # Add some perpendicular rings to show the full 3D structure
        # Vertical ring (side view of a ring perpendicular to the disk)
        perp_angles = np.linspace(0, 2*np.pi, 40)
        perp_radius = photon_radius * 0.8

        # This ring appears as a more vertical ellipse
        perp_x = self.center_x + perp_radius * 0.3 * np.cos(perp_angles)
        perp_y = self.center_y + perp_radius * 0.8 * np.sin(perp_angles)

        # Rotate this ring slightly over time
        rotation_phase = self.total_time * 0.5
        cos_rot = np.cos(rotation_phase)
        sin_rot = np.sin(rotation_phase)

        # Apply rotation
        centered_x = perp_x - self.center_x
        centered_y = perp_y - self.center_y

        rotated_x = centered_x * cos_rot - centered_y * sin_rot * 0.3
        rotated_y = centered_x * sin_rot * 0.3 + centered_y * cos_rot

        perp_x = rotated_x + self.center_x
        perp_y = rotated_y + self.center_y

        perpendicular_path = list(zip(perp_x, perp_y))
        self.light_paths.append(perpendicular_path)

    def set_time_speed(self, speed):
        """Set the time speed multiplier"""
        self.time_speed = max(0.1, min(speed, 10.0))

def visualize_interstellar_black_hole():
    """Create the Interstellar-style black hole visualization"""
    sim = InterstellarBlackHole(width=150, height=100, black_hole_mass=8.0)

    # Create figure with black background
    fig, ax = plt.subplots(figsize=(15, 10), facecolor='black')
    ax.set_facecolor('black')

    plt.title('Interactive Black Hole - Side View (Interstellar Style)\n'
              'Click to add particles | [1-9] Speed | [0] Normal | [c] Clear particles',
              color='white', fontsize=14, pad=20)
    plt.axis('off')

    # Create colormap for accretion disk
    colors_disk = [
        (0, 0, 0, 0),        # Transparent
        (0.3, 0.1, 0, 0.6),  # Dark red
        (0.8, 0.2, 0, 0.8),  # Red
        (1, 0.5, 0, 0.9),    # Orange
        (1, 0.8, 0.2, 1),    # Yellow
        (1, 1, 0.8, 1),      # Bright yellow
        (0.8, 0.8, 1, 1)     # Blue-white (hottest)
    ]
    cmap_disk = LinearSegmentedColormap.from_list('accretion_disk', colors_disk)

    # Initialize plot elements
    particle_plots = []  # Will hold individual particle plots
    trail_plots = []     # Will hold particle trails

    # Initialize accretion disk
    disk_intensity = sim.calculate_accretion_disk_3d_view()
    disk_img = ax.imshow(disk_intensity, cmap=cmap_disk, alpha=0.8,
                         extent=[0, sim.width, 0, sim.height],
                         origin='lower', aspect='auto')

    # Black hole (event horizon) - now showing 3D perspective
    from matplotlib.patches import Ellipse
    # Main event horizon (equatorial view)
    event_horizon = Ellipse((sim.center_x, sim.center_y),
                           sim.schwarzschild_radius * 2,
                           sim.schwarzschild_radius * 0.8,  # Less flattened to show thickness
                           facecolor='black', edgecolor='gray',
                           linewidth=2, zorder=10, alpha=0.9)
    ax.add_patch(event_horizon)

    # Add upper and lower "caps" to show the 3D structure of the black hole
    upper_cap = Ellipse((sim.center_x, sim.center_y + sim.schwarzschild_radius * 0.6),
                       sim.schwarzschild_radius * 1.6,
                       sim.schwarzschild_radius * 0.3,
                       facecolor='black', edgecolor='dimgray',
                       linewidth=1, zorder=9, alpha=0.7)
    ax.add_patch(upper_cap)

    lower_cap = Ellipse((sim.center_x, sim.center_y - sim.schwarzschild_radius * 0.6),
                       sim.schwarzschild_radius * 1.6,
                       sim.schwarzschild_radius * 0.3,
                       facecolor='black', edgecolor='dimgray',
                       linewidth=1, zorder=9, alpha=0.7)
    ax.add_patch(lower_cap)

    # Photon sphere visualization - now with more rings
    photon_plots = []
    for _ in range(4):  # 4 rings to show 3D structure
        line, = ax.plot([], [], '-', color='yellow', alpha=0.3, linewidth=1)
        photon_plots.append(line)

    # Info text
    info_text = ax.text(5, sim.height-5, "", color='white', fontsize=11,
                       ha='left', va='top', weight='bold',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor='black', alpha=0.7))

    time_text = ax.text(sim.center_x, 5, "", color='yellow', fontsize=10,
                       ha='center', va='bottom',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor='black', alpha=0.7))

    # Click handler
    def on_click(event):
        if event.inaxes == ax and event.xdata and event.ydata:
            # Add particle at click location
            x, y = event.xdata, event.ydata

            # Add some initial velocity towards or around the black hole
            dx = sim.center_x - x
            dy = sim.center_y - y
            r = np.sqrt(dx**2 + dy**2)

            if r > sim.schwarzschild_radius * 2:
                # Give it some orbital velocity
                orbital_speed = np.sqrt(sim.G * sim.black_hole_mass / r) * 0.7
                # Perpendicular to radial direction
                vx = -dy / r * orbital_speed + np.random.uniform(-0.1, 0.1)
                vy = dx / r * orbital_speed + np.random.uniform(-0.1, 0.1)

                # Add slight inward spiral
                spiral_factor = 0.1
                vx += dx / r * spiral_factor
                vy += dy / r * spiral_factor
            else:
                # Close to black hole - give it random velocity
                vx = np.random.uniform(-1, 1)
                vy = np.random.uniform(-1, 1)

            sim.add_particle(x, y, vx, vy)

    # Key handler
    def on_key_press(event):
        if event.key.isdigit():
            speed = int(event.key)
            sim.set_time_speed(1.0 if speed == 0 else speed)
        elif event.key == 'c':
            sim.particles.clear()
            # Clear visual elements
            for plot in particle_plots:
                plot.remove()
            particle_plots.clear()
            for plot in trail_plots:
                plot.remove()
            trail_plots.clear()
        elif event.key == 'r':
            # Reset simulation
            sim.__init__(sim.width, sim.height, sim.initial_mass)
            for plot in particle_plots:
                plot.remove()
            particle_plots.clear()
            for plot in trail_plots:
                plot.remove()
            trail_plots.clear()

    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key_press)

    def update(frame):
        # Update physics
        sim.update_particles()

        # Update black hole size - all components
        event_horizon.width = sim.schwarzschild_radius * 2
        event_horizon.height = sim.schwarzschild_radius * 0.8

        # Update the 3D caps
        upper_cap.width = sim.schwarzschild_radius * 1.6
        upper_cap.height = sim.schwarzschild_radius * 0.3
        upper_cap.center = (sim.center_x, sim.center_y + sim.schwarzschild_radius * 0.6)

        lower_cap.width = sim.schwarzschild_radius * 1.6
        lower_cap.height = sim.schwarzschild_radius * 0.3
        lower_cap.center = (sim.center_x, sim.center_y - sim.schwarzschild_radius * 0.6)

        # Update particle visualization
        # Remove old particle plots if particle count changed
        while len(particle_plots) > len(sim.particles):
            particle_plots.pop().remove()
        while len(trail_plots) > len(sim.particles):
            trail_plots.pop().remove()

        # Add new particle plots if needed
        while len(particle_plots) < len(sim.particles):
            particle_plot, = ax.plot([], [], 'o', color='cyan', alpha=0.9,
                                   markersize=6, zorder=5)
            particle_plots.append(particle_plot)

            trail_plot, = ax.plot([], [], '-', color='cyan', alpha=0.4,
                                linewidth=2, zorder=3)
            trail_plots.append(trail_plot)

        # Update particle positions and trails
        for i, particle in enumerate(sim.particles):
            if i < len(particle_plots):
                particle_plots[i].set_data([particle['x']], [particle['y']])
                trail_plots[i].set_data(particle['trail_x'], particle['trail_y'])

        # Update accretion disk
        if frame % 5 == 0:  # Update less frequently for performance
            disk_intensity = sim.calculate_accretion_disk_3d_view()
            disk_img.set_data(disk_intensity)

        # Update photon sphere
        if frame % 10 == 0:
            sim.generate_photon_sphere_3d()

        # Update photon sphere visualization
        for i, path in enumerate(sim.light_paths):
            if i < len(photon_plots) and path:
                xs, ys = zip(*path)
                photon_plots[i].set_data(xs, ys)

        # Clear unused photon plots
        for i in range(len(sim.light_paths), len(photon_plots)):
            photon_plots[i].set_data([], [])

        # Update info display
        mass_growth = (sim.black_hole_mass / sim.initial_mass - 1) * 100
        active_particles = len(sim.particles)

        info_text.set_text(
            f"Black Hole Mass Growth: +{mass_growth:.1f}%\n"
            f"Active Particles: {active_particles}\n"
            f"Particles Consumed: {sim.particles_consumed}\n"
            f"Event Horizon Radius: {sim.schwarzschild_radius:.2f}"
        )

        time_text.set_text(
            f"Time Speed: {sim.time_speed:.1f}× | Simulation Time: {sim.total_time:.1f}s"
        )

        elements = [disk_img, event_horizon, upper_cap, lower_cap, info_text, time_text]
        elements.extend(particle_plots)
        elements.extend(trail_plots)
        elements.extend(photon_plots)

        return elements

    # Set up the plot
    ax.set_xlim(0, sim.width)
    ax.set_ylim(0, sim.height)
    ax.set_aspect('equal')

    # Create animation
    ani = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)

    plt.tight_layout()
    plt.show()

    return ani

if __name__ == "__main__":
    ani = visualize_interstellar_black_hole()