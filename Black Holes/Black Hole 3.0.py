import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.colors as colors
from matplotlib.colors import LinearSegmentedColormap
from scipy.integrate import solve_ivp

class GeneralRelativisticBlackHole:
    def __init__(self, size=100, black_hole_mass=5.0, particle_count=300):
        self.size = size
        self.center = size // 2
        self.black_hole_mass = black_hole_mass
        self.particle_count = particle_count

        # Physical constants (in simulation units)
        self.G = 1.0  # Gravitational constant
        self.c = 10.0  # Speed of light

        # Calculate Schwarzschild radius: r_s = 2GM/c²
        self.schwarzschild_radius = 2 * self.G * self.black_hole_mass / (self.c**2)
        self.initial_mass = black_hole_mass  # Store initial mass

        # ISCO radius (Innermost Stable Circular Orbit)
        # For Schwarzschild black hole: 6GM/c²
        self.isco_radius = 6 * self.G * self.black_hole_mass / (self.c**2)

        # Ergosphere (for Kerr black hole with spin)
        self.spin = 0.9  # Dimensionless spin parameter (0 to 1)
        self.ergosphere_radius = self.schwarzschild_radius * (1 + np.sqrt(1 - self.spin**2))

        # Particle tracking
        self.particles_consumed = 0
        self.total_mass_accreted = 0.0

        # Time control
        self.time_speed = 1.0
        self.total_time = 0.0

        # Initialize gravitational field & coordinate grids
        self.x, self.y = np.meshgrid(np.linspace(0, size-1, size), np.linspace(0, size-1, size))

        # Create particles
        self.init_particles()

        # For storing light paths
        self.light_paths = []

    def init_particles(self):
        """Initialize particles with proper relativistic orbital mechanics"""
        # Initialize particles in a circular distribution around the black hole
        angles = np.random.uniform(0, 2*np.pi, self.particle_count)

        # FIXED: Place particles much closer to see absorption
        # Start some particles close to the event horizon for dramatic effect
        min_radius = self.schwarzschild_radius * 1.2  # Just outside event horizon
        max_radius = min(self.size / 4, self.schwarzschild_radius * 8)  # Reasonable outer limit

        # Mix of close and far particles for variety
        close_particles = int(self.particle_count * 0.3)  # 30% close to black hole
        far_particles = self.particle_count - close_particles

        close_radii = np.random.uniform(min_radius, self.schwarzschild_radius * 2, close_particles)
        far_radii = np.random.uniform(self.schwarzschild_radius * 3, max_radius, far_particles)
        radii = np.concatenate([close_radii, far_radii])

        # Shuffle the radii array to mix close and far particles
        np.random.shuffle(radii)

        self.particles = {
            'x': self.center + radii * np.cos(angles),
            'y': self.center + radii * np.sin(angles),
            'vx': np.zeros(self.particle_count),
            'vy': np.zeros(self.particle_count),
            'active': np.ones(self.particle_count, dtype=bool),
            'mass': np.ones(self.particle_count) * 0.01 * self.black_hole_mass  # Increased mass
        }

        # Calculate proper relativistic orbital velocities
        for i in range(self.particle_count):
            dx = self.particles['x'][i] - self.center
            dy = self.particles['y'][i] - self.center
            r = np.sqrt(dx**2 + dy**2)

            # FIXED: More realistic orbital velocities
            if r > self.schwarzschild_radius * 1.5:
                # Stable circular orbit velocity with some randomness
                v_orbital = np.sqrt(self.G * self.black_hole_mass / r) * np.random.uniform(0.8, 1.2)

                # Add some inward spiral for particles close to the black hole
                spiral_factor = 0.1 if r < self.schwarzschild_radius * 3 else 0.0

                # Orthogonal velocity for orbit
                self.particles['vx'][i] = -dy / r * v_orbital - spiral_factor * dx / r
                self.particles['vy'][i] = dx / r * v_orbital - spiral_factor * dy / r
            else:
                # Very close particles get strong inward velocity
                v_inward = np.sqrt(self.G * self.black_hole_mass / r) * 0.5
                self.particles['vx'][i] = -dx / r * v_inward
                self.particles['vy'][i] = -dy / r * v_inward

    def spawn_particle_at_border(self):
        """Spawn a new particle at the border of the simulation"""
        # Choose which border to spawn from
        border = np.random.randint(0, 4)

        # FIXED: Spawn particles with more reasonable velocities toward the black hole
        speed = np.random.uniform(0.05, 0.2) * self.c  # Reduced initial speed

        if border == 0:  # Top
            x = np.random.uniform(self.size * 0.2, self.size * 0.8)
            y = self.size - 1
            # Point toward black hole with some randomness
            dx = self.center - x
            dy = self.center - y
            angle = np.arctan2(dy, dx) + np.random.uniform(-0.5, 0.5)
        elif border == 1:  # Right
            x = self.size - 1
            y = np.random.uniform(self.size * 0.2, self.size * 0.8)
            dx = self.center - x
            dy = self.center - y
            angle = np.arctan2(dy, dx) + np.random.uniform(-0.5, 0.5)
        elif border == 2:  # Bottom
            x = np.random.uniform(self.size * 0.2, self.size * 0.8)
            y = 0
            dx = self.center - x
            dy = self.center - y
            angle = np.arctan2(dy, dx) + np.random.uniform(-0.5, 0.5)
        else:  # Left
            x = 0
            y = np.random.uniform(self.size * 0.2, self.size * 0.8)
            dx = self.center - x
            dy = self.center - y
            angle = np.arctan2(dy, dx) + np.random.uniform(-0.5, 0.5)

        vx = np.cos(angle) * speed
        vy = np.sin(angle) * speed
        mass = 0.01 * self.black_hole_mass

        return x, y, vx, vy, mass

    def relativistic_acceleration(self, x, y, vx, vy):
        """Calculate acceleration using GR-like approximation"""
        dx = x - self.center
        dy = y - self.center
        r = np.sqrt(dx**2 + dy**2)

        # FIXED: Avoid division by zero more carefully
        r = np.maximum(r, 0.01)

        # Unit vector pointing to the particle
        r_hat_x = dx / r
        r_hat_y = dy / r

        # Calculate velocity magnitude
        v = np.sqrt(vx**2 + vy**2)

        # GR correction factors
        r_s = self.schwarzschild_radius

        # FIXED: Stronger acceleration closer to black hole
        # Base Newtonian acceleration magnitude
        a_newton = self.G * self.black_hole_mass / (r**2)

        # Apply stronger effects close to the black hole
        if r < r_s * 3:
            # Very strong acceleration near event horizon
            enhancement_factor = (r_s * 3 / r)**2
            a_newton *= enhancement_factor
        elif r < r_s * 6:
            # Moderate enhancement in intermediate region
            enhancement_factor = 1 + (r_s * 6 - r) / (r_s * 3)
            a_newton *= enhancement_factor

        # Direction of acceleration (towards black hole)
        ax = -a_newton * r_hat_x
        ay = -a_newton * r_hat_y

        # FIXED: Add velocity-dependent damping to prevent unrealistic orbits
        drag_coefficient = 0.02
        ax -= drag_coefficient * vx
        ay -= drag_coefficient * vy

        return ax, ay

    def update_particles(self, dt=0.01):
        """Update particle positions using relativistic physics"""
        # FIXED: Use smaller time step for better stability
        effective_dt = dt * self.time_speed * 0.5  # Reduced time step
        self.total_time += effective_dt

        # Get indices of active particles
        active_indices = np.where(self.particles['active'])[0]

        if len(active_indices) == 0:
            # Reinitialize particles if all are consumed
            self.init_particles()
            return

        # Calculate accelerations for all active particles
        for idx in active_indices:
            x = self.particles['x'][idx]
            y = self.particles['y'][idx]
            vx = self.particles['vx'][idx]
            vy = self.particles['vy'][idx]

            # Get relativistic acceleration
            ax, ay = self.relativistic_acceleration(x, y, vx, vy)

            # Update velocities
            self.particles['vx'][idx] += ax * effective_dt
            self.particles['vy'][idx] += ay * effective_dt

        # FIXED: Apply speed limits more carefully
        for idx in active_indices:
            speed = np.sqrt(self.particles['vx'][idx]**2 + self.particles['vy'][idx]**2)
            if speed > 0.9 * self.c:
                # Normalize to max speed
                factor = (0.9 * self.c) / speed
                self.particles['vx'][idx] *= factor
                self.particles['vy'][idx] *= factor

        # Update positions
        self.particles['x'][active_indices] += self.particles['vx'][active_indices] * effective_dt
        self.particles['y'][active_indices] += self.particles['vy'][active_indices] * effective_dt

        # FIXED: Check absorption with slightly larger radius for better visibility
        dx = self.particles['x'][active_indices] - self.center
        dy = self.particles['y'][active_indices] - self.center
        r = np.sqrt(dx**2 + dy**2)

        # Particles are consumed if they get very close to the event horizon
        absorption_radius = self.schwarzschild_radius * 1.1  # Slightly larger for visibility
        consumed = r < absorption_radius
        consumed_indices = active_indices[consumed]

        # Process consumed particles
        if len(consumed_indices) > 0:
            self.particles_consumed += len(consumed_indices)

            # Calculate total mass added
            total_consumed_mass = np.sum(self.particles['mass'][consumed_indices])
            self.total_mass_accreted += total_consumed_mass

            # Update black hole mass
            self.black_hole_mass += total_consumed_mass

            # Update Schwarzschild radius based on new mass
            self.schwarzschild_radius = 2 * self.G * self.black_hole_mass / (self.c**2)
            self.isco_radius = 6 * self.G * self.black_hole_mass / (self.c**2)
            self.ergosphere_radius = self.schwarzschild_radius * (1 + np.sqrt(1 - self.spin**2))

            # Deactivate consumed particles
            self.particles['active'][consumed_indices] = False

            # Respawn consumed particles at the border
            for i in consumed_indices:
                x, y, vx, vy, mass = self.spawn_particle_at_border()
                self.particles['x'][i] = x
                self.particles['y'][i] = y
                self.particles['vx'][i] = vx
                self.particles['vy'][i] = vy
                self.particles['mass'][i] = mass
                self.particles['active'][i] = True

        # Check for particles outside boundaries and respawn them
        out_of_bounds = (
            (self.particles['x'][active_indices] < 0) |
            (self.particles['x'][active_indices] >= self.size) |
            (self.particles['y'][active_indices] < 0) |
            (self.particles['y'][active_indices] >= self.size)
        )

        oob_indices = active_indices[out_of_bounds]
        for i in oob_indices:
            x, y, vx, vy, mass = self.spawn_particle_at_border()
            self.particles['x'][i] = x
            self.particles['y'][i] = y
            self.particles['vx'][i] = vx
            self.particles['vy'][i] = vy
            self.particles['mass'][i] = mass

    def simulate_light_ray(self, start_x, start_y, angle, max_steps=200):
        """Simulate a light ray path using GR geodesic approximation"""
        path = [(start_x, start_y)]
        x, y = start_x, start_y

        # Initialize light ray velocity
        vx = np.cos(angle) * self.c
        vy = np.sin(angle) * self.c

        dt = 0.005

        for _ in range(max_steps):
            dx = x - self.center
            dy = y - self.center
            r = np.sqrt(dx**2 + dy**2)

            if r < self.schwarzschild_radius or x < 0 or x >= self.size or y < 0 or y >= self.size:
                break

            r_s = self.schwarzschild_radius

            if r > r_s:
                r_hat_x = dx / r
                r_hat_y = dy / r

                deflection_strength = 2 * r_s / r
                perp_x = -r_hat_y
                perp_y = r_hat_x

                v_dot_perp = vx * perp_x + vy * perp_y

                vx += deflection_strength * v_dot_perp * perp_x * dt * self.c
                vy += deflection_strength * v_dot_perp * perp_y * dt * self.c

                v_magnitude = np.sqrt(vx**2 + vy**2)
                vx = vx / v_magnitude * self.c
                vy = vy / v_magnitude * self.c

            x += vx * dt
            y += vy * dt
            path.append((x, y))

        return path

    def generate_light_paths(self, num_rays=16):
        """Generate multiple light ray paths"""
        self.light_paths = []

        for i in range(num_rays):
            angle = 2 * np.pi * i / num_rays
            distances = [self.schwarzschild_radius * factor for factor in [5, 10, 15]]

            for distance in distances:
                start_x = self.center + distance * np.cos(angle)
                start_y = self.center + distance * np.sin(angle)

                if (0 <= start_x < self.size and 0 <= start_y < self.size):
                    target_angle = np.arctan2(self.center - start_y, self.center - start_x)
                    ray_angle = target_angle + np.random.uniform(-0.2, 0.2)

                    path = self.simulate_light_ray(start_x, start_y, ray_angle)
                    if len(path) > 2:
                        self.light_paths.append(path)

    def calculate_accretion_disk(self):
        """Calculate accretion disk visualization"""
        y, x = np.indices((self.size, self.size))
        dx = x - self.center
        dy = y - self.center
        r = np.sqrt(dx**2 + dy**2)

        disk_intensity = np.zeros((self.size, self.size))

        inner_radius = self.isco_radius
        outer_radius = self.isco_radius * 4
        disk_mask = (r >= inner_radius) & (r <= outer_radius)

        if np.any(disk_mask):
            r_disk = r[disk_mask]
            temperature = (r_disk / inner_radius)**(-0.6)
            disk_intensity[disk_mask] = temperature**3

            if np.max(disk_intensity) > 0:
                disk_intensity = disk_intensity / np.max(disk_intensity)

        return disk_intensity

    def set_time_speed(self, speed):
        """Set the time speed multiplier"""
        self.time_speed = max(0.1, min(speed, 10.0))

def visualize_relativistic_black_hole(fast_mode=True, black_hole_mass=8.0):
    """Visualize the black hole simulation"""
    sim = GeneralRelativisticBlackHole(size=120, black_hole_mass=black_hole_mass, particle_count=200)

    fig, ax = plt.subplots(figsize=(10, 10), facecolor='black')
    ax.set_facecolor('black')
    plt.title('Black Hole Particle Absorption Simulation\n[1-9] Speed | [0] Normal | [r] Reset',
              color='white', fontsize=14)
    plt.axis('off')

    # Create colormap
    colors_disk = [
        (0, 0, 0, 0),        # Transparent
        (0.6, 0, 0, 1),      # Red
        (1, 0.3, 0, 1),      # Orange
        (1, 0.7, 0, 1),      # Yellow
        (1, 1, 1, 1),        # White
        (0.7, 0.7, 1, 1)     # Blue-white
    ]
    cmap_disk = LinearSegmentedColormap.from_list('accretion_disk', colors_disk)

    # Initialize plot elements
    particle_plot, = ax.plot([], [], 'o', color='cyan', alpha=0.8, markersize=4)

    # Light paths
    light_plots = [ax.plot([], [], '-', color='yellow', alpha=0.4, linewidth=1)[0]
                  for _ in range(20)]

    # Accretion disk
    disk_intensity = sim.calculate_accretion_disk()
    disk_img = ax.imshow(disk_intensity, cmap=cmap_disk,
                         extent=[0, sim.size, 0, sim.size], origin='lower')

    # Black hole visualization
    circle = plt.Circle((sim.center, sim.center), sim.schwarzschild_radius,
                       color='black', zorder=10)
    ax.add_patch(circle)

    # Info text
    info_text = ax.text(5, sim.size-15, "", color='white', fontsize=12,
                       ha='left', va='top', weight='bold')
    time_text = ax.text(sim.center, sim.size-5, "", color='yellow',
                       fontsize=11, ha='center', va='top')

    sim.generate_light_paths(num_rays=8)

    def on_key_press(event):
        if event.key.isdigit():
            speed = int(event.key)
            sim.set_time_speed(1.0 if speed == 0 else speed)
        elif event.key == 'r':
            sim.__init__(sim.size, sim.initial_mass, sim.particle_count)
            sim.generate_light_paths(num_rays=8)

    fig.canvas.mpl_connect('key_press_event', on_key_press)

    def update(frame):
        # Update physics multiple times per frame for smooth absorption
        for _ in range(3):
            sim.update_particles(dt=0.008)

        # Update visual elements
        circle.set_radius(sim.schwarzschild_radius)

        active_indices = np.where(sim.particles['active'])[0]
        if len(active_indices) > 0:
            particle_plot.set_data(sim.particles['x'][active_indices],
                                  sim.particles['y'][active_indices])
        else:
            particle_plot.set_data([], [])

        # Update info display
        mass_growth = (sim.black_hole_mass / sim.initial_mass - 1) * 100
        info_text.set_text(
            f"Black Hole Mass Growth: +{mass_growth:.1f}%\n"
            f"Particles Absorbed: {sim.particles_consumed}\n"
            f"Event Horizon: {sim.schwarzschild_radius:.2f}"
        )

        time_text.set_text(f"Time Speed: {sim.time_speed:.1f}× | Sim Time: {sim.total_time:.1f}")

        # Update accretion disk less frequently
        if frame % 15 == 0:
            disk_intensity = sim.calculate_accretion_disk()
            disk_img.set_data(disk_intensity)

        # Update light paths less frequently
        if frame % 25 == 0:
            sim.generate_light_paths(num_rays=8)

        # Update light plots
        for i, light_path in enumerate(sim.light_paths):
            if i < len(light_plots):
                if light_path:
                    xs, ys = zip(*light_path)
                    light_plots[i].set_data(xs, ys)
                else:
                    light_plots[i].set_data([], [])

        for i in range(len(sim.light_paths), len(light_plots)):
            light_plots[i].set_data([], [])

        return [particle_plot, disk_img, circle, info_text, time_text] + light_plots

    ani = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)
    ax.set_xlim(0, sim.size)
    ax.set_ylim(0, sim.size)
    plt.tight_layout()
    plt.show()
    return ani

if __name__ == "__main__":
    ani = visualize_relativistic_black_hole(fast_mode=True, black_hole_mass=8.0)