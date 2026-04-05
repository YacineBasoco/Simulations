import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.colors as colors
from matplotlib.colors import LinearSegmentedColormap
from scipy.integrate import solve_ivp

class GeneralRelativisticBlackHole:
    def __init__(self, size=100, black_hole_mass=5.0, particle_count=300):  # Changed default mass to 5.0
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

        # Initialize gravitational field & coordinate grids
        self.x, self.y = np.meshgrid(np.linspace(0, size-1, size), np.linspace(0, size-1, size))

        # Create particles
        self.init_particles()

        # For storing light paths
        self.light_paths = []

    # The rest of the class implementation remains unchanged
    def init_particles(self):
        """Initialize particles with proper relativistic orbital mechanics"""
        # Initialize particles in a circular distribution around the black hole
        angles = np.random.uniform(0, 2*np.pi, self.particle_count)

        # Place particles outside the ISCO radius to have stable orbits
        low = self.isco_radius * 1.1
        high = self.size / 3

        # Safety check to prevent ValueError: low >= high
        if low >= high:
            print(f"Warning: ISCO radius too large compared to simulation size. Adjusting particle distribution.")
            # Use a fallback range that's guaranteed to work
            low = self.schwarzschild_radius * 1.5
            high = max(low + 1.0, self.size / 4)

        radii = np.random.uniform(low, high, self.particle_count)

        self.particles = {
            'x': self.center + radii * np.cos(angles),
            'y': self.center + radii * np.sin(angles),
            'vx': np.zeros(self.particle_count),
            'vy': np.zeros(self.particle_count),
            'active': np.ones(self.particle_count, dtype=bool),
            'mass': np.ones(self.particle_count) * 0.0001 * self.black_hole_mass  # Each particle has a tiny fraction of black hole mass
        }

        # Calculate proper relativistic orbital velocities
        for i in range(self.particle_count):
            dx = self.particles['x'][i] - self.center
            dy = self.particles['y'][i] - self.center
            r = np.sqrt(dx**2 + dy**2)

            # Relativistic orbital velocity calculation
            # v = sqrt(GM/r) * correction_factor
            # The correction factor approaches 1 far from black hole and changes near it
            r_s = self.schwarzschild_radius

            if r > 3 * r_s:  # Outside the photon sphere
                # Calculate the relativistic correction to Keplerian velocity
                # This is an approximation of GR effects on orbital velocity
                correction = np.sqrt(1 / (1 - r_s/r))
                v_orbital = np.sqrt(self.G * self.black_hole_mass / r) * correction

                # Orthogonal velocity for orbit
                self.particles['vx'][i] = -dy / r * v_orbital
                self.particles['vy'][i] = dx / r * v_orbital
            else:
                # Inside unstable orbit region: give them inward spiral trajectory
                # These will quickly fall into the black hole
                v_orbital = np.sqrt(self.G * self.black_hole_mass / r) * 0.7

                # Add slight inward velocity component
                self.particles['vx'][i] = -dy / r * v_orbital - 0.1 * dx / r
                self.particles['vy'][i] = dx / r * v_orbital - 0.1 * dy / r

    def spawn_particle_at_border(self):
        """Spawn a new particle at the border of the simulation with realistic velocities"""
        # Choose which border to spawn from (0=top, 1=right, 2=bottom, 3=left)
        border = np.random.randint(0, 4)

        # Particles should initially move at realistic speeds (significant fraction of c)
        speed = np.random.uniform(0.1, 0.5) * self.c

        if border == 0:  # Top
            x = np.random.uniform(0, self.size)
            y = self.size - 1
            angle = np.random.uniform(3*np.pi/4, 5*np.pi/4)  # Mostly downward
            vx = np.cos(angle) * speed
            vy = np.sin(angle) * speed
        elif border == 1:  # Right
            x = self.size - 1
            y = np.random.uniform(0, self.size)
            angle = np.random.uniform(5*np.pi/4, 7*np.pi/4)  # Mostly leftward
            vx = np.cos(angle) * speed
            vy = np.sin(angle) * speed
        elif border == 2:  # Bottom
            x = np.random.uniform(0, self.size)
            y = 0
            angle = np.random.uniform(7*np.pi/4, 9*np.pi/4)  # Mostly upward
            vx = np.cos(angle) * speed
            vy = np.sin(angle) * speed
        else:  # Left
            x = 0
            y = np.random.uniform(0, self.size)
            angle = np.random.uniform(np.pi/4, 3*np.pi/4)  # Mostly rightward
            vx = np.cos(angle) * speed
            vy = np.sin(angle) * speed

        # Create with standard particle mass
        mass = 0.0001 * self.black_hole_mass

        return x, y, vx, vy, mass

    def relativistic_acceleration(self, x, y, vx, vy):
        """Calculate acceleration using GR-like approximation in Schwarzschild geometry"""
        dx = x - self.center
        dy = y - self.center
        r = np.sqrt(dx**2 + dy**2)

        # Avoid division by zero
        r = np.maximum(r, 0.1)

        # Unit vector pointing to the particle
        r_hat_x = dx / r
        r_hat_y = dy / r

        # Calculate velocity magnitude
        v = np.sqrt(vx**2 + vy**2)

        # Unit vector in velocity direction
        if v > 0:
            v_hat_x = vx / v
            v_hat_y = vy / v
        else:
            v_hat_x = 0
            v_hat_y = 0

        # GR correction factors
        # Schwarzschild metric effects on acceleration
        r_s = self.schwarzschild_radius

        # Base Newtonian acceleration magnitude
        a_newton = self.G * self.black_hole_mass / (r**2)

        # GR correction factor for acceleration
        # This increases effective gravity near the black hole
        # In real GR, this would come from solving geodesic equations
        gamma_factor = 1.0
        if r > r_s:  # Only apply outside event horizon
            # Simplified GR correction that increases effective gravity near black hole
            # and accounts for relativistic effects like precession
            gr_factor = 1.0 + 3.0 * r_s / r

            # Apply relativistic effects based on velocity
            if v > 0:
                # Calculate relativistic gamma factor
                beta = v / self.c
                if beta < 0.9999:  # Avoid numerical issues
                    gamma_factor = 1.0 / np.sqrt(1.0 - beta**2)
                else:
                    gamma_factor = 100.0  # Cap at a high value

                # Relativistic mass increase effect on acceleration
                a_newton = a_newton / gamma_factor

            # Combine factors
            a_magnitude = a_newton * gr_factor
        else:
            # Inside event horizon - strong acceleration towards center
            a_magnitude = a_newton * 10.0

        # Direction of acceleration (towards black hole)
        ax = -a_magnitude * r_hat_x
        ay = -a_magnitude * r_hat_y

        # Simulate frame-dragging effect near ergosphere
        if r < self.ergosphere_radius and r > r_s:
            # Calculate tangential vector (perpendicular to radial)
            t_hat_x = -r_hat_y
            t_hat_y = r_hat_x

            # Frame-dragging strength (increases closer to black hole)
            drag_strength = self.spin * (self.ergosphere_radius - r) / (self.ergosphere_radius - r_s)
            drag_strength = min(drag_strength, 0.1)  # Limit the effect for stability

            # Add tangential acceleration component
            ax += drag_strength * a_magnitude * t_hat_x
            ay += drag_strength * a_magnitude * t_hat_y

        return ax, ay

    def update_particles(self, dt=0.01):
        """Update particle positions using relativistic physics"""
        # Get indices of active particles
        active_indices = np.where(self.particles['active'])[0]

        if len(active_indices) == 0:
            # Reinitialize particles if all are consumed
            self.init_particles()
            return

        # Calculate accelerations for all active particles
        ax = np.zeros(len(active_indices))
        ay = np.zeros(len(active_indices))

        for i, idx in enumerate(active_indices):
            x = self.particles['x'][idx]
            y = self.particles['y'][idx]
            vx = self.particles['vx'][idx]
            vy = self.particles['vy'][idx]

            # Get relativistic acceleration
            ax[i], ay[i] = self.relativistic_acceleration(x, y, vx, vy)

        # Update velocities with relativistic effects
        self.particles['vx'][active_indices] += ax * dt
        self.particles['vy'][active_indices] += ay * dt

        # Apply relativistic velocity limits
        # In relativity, objects can't exceed the speed of light
        speeds = np.sqrt(self.particles['vx'][active_indices]**2 +
                         self.particles['vy'][active_indices]**2)

        # Find particles exceeding speed of light
        exceeding_light = speeds > 0.99 * self.c

        if np.any(exceeding_light):
            # Normalize velocity to speed of light
            idx_exceeding = active_indices[exceeding_light]
            for idx in idx_exceeding:
                v = np.sqrt(self.particles['vx'][idx]**2 + self.particles['vy'][idx]**2)
                self.particles['vx'][idx] = self.particles['vx'][idx] / v * 0.99 * self.c
                self.particles['vy'][idx] = self.particles['vy'][idx] / v * 0.99 * self.c

        # Update positions
        self.particles['x'][active_indices] += self.particles['vx'][active_indices] * dt
        self.particles['y'][active_indices] += self.particles['vy'][active_indices] * dt

        # Check which particles are consumed by black hole
        dx = self.particles['x'][active_indices] - self.center
        dy = self.particles['y'][active_indices] - self.center
        r = np.sqrt(dx**2 + dy**2)

        # Particles are consumed if they cross the event horizon
        consumed = r < self.schwarzschild_radius
        consumed_indices = active_indices[consumed]

        # Process consumed particles
        if len(consumed_indices) > 0:
            self.particles_consumed += len(consumed_indices)

            # Calculate total mass added
            total_consumed_mass = np.sum(self.particles['mass'][consumed_indices])
            self.total_mass_accreted += total_consumed_mass

            # Update black hole mass - black hole grows by absorbing particle mass
            self.black_hole_mass += total_consumed_mass

            # Update Schwarzschild radius based on new mass
            self.schwarzschild_radius = 2 * self.G * self.black_hole_mass / (self.c**2)

            # Update ISCO radius
            self.isco_radius = 6 * self.G * self.black_hole_mass / (self.c**2)

            # Update ergosphere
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

        # Check for particles outside boundaries
        out_of_bounds = (
            (self.particles['x'][active_indices] < 0) |
            (self.particles['x'][active_indices] >= self.size) |
            (self.particles['y'][active_indices] < 0) |
            (self.particles['y'][active_indices] >= self.size)
        )

        # Respawn out-of-bounds particles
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

        # Initialize light ray velocity (always moves at speed c)
        vx = np.cos(angle) * self.c
        vy = np.sin(angle) * self.c

        # Smaller step size for light simulation accuracy
        dt = 0.005

        for _ in range(max_steps):
            # Calculate distance from black hole center
            dx = x - self.center
            dy = y - self.center
            r = np.sqrt(dx**2 + dy**2)

            # Check if light ray has been captured by black hole or left the simulation
            if r < self.schwarzschild_radius or x < 0 or x >= self.size or y < 0 or y >= self.size:
                break

            # Light follows null geodesics in curved spacetime
            # We'll use an approximation based on the Schwarzschild metric
            r_s = self.schwarzschild_radius

            # Calculate gravitational effect on light path
            if r > r_s:
                # Unit vector in radial direction (from black hole to ray)
                r_hat_x = dx / r
                r_hat_y = dy / r

                # Light deflection using simplified GR approximation
                # Based on the gravitational deflection angle formula
                # This mimics the effect of light following geodesics
                deflection_strength = 2 * r_s / r

                # Calculate perpendicular direction
                perp_x = -r_hat_y
                perp_y = r_hat_x

                # Project current velocity onto perpendicular direction
                v_dot_perp = vx * perp_x + vy * perp_y

                # Apply deflection
                # Light bends more sharply closer to the black hole
                vx += deflection_strength * v_dot_perp * perp_x * dt * self.c
                vy += deflection_strength * v_dot_perp * perp_y * dt * self.c

                # Normalize to maintain constant speed c
                v_magnitude = np.sqrt(vx**2 + vy**2)
                vx = vx / v_magnitude * self.c
                vy = vy / v_magnitude * self.c

                # Add frame-dragging effect for spinning black hole
                if r < self.ergosphere_radius:
                    # Calculate tangential vector
                    t_hat_x = -r_hat_y
                    t_hat_y = r_hat_x

                    # Frame-dragging strength
                    drag_strength = self.spin * (self.ergosphere_radius - r) / (self.ergosphere_radius - r_s) * 0.1

                    # Add drag effect
                    vx += drag_strength * self.c * t_hat_x
                    vy += drag_strength * self.c * t_hat_y

                    # Re-normalize velocity
                    v_magnitude = np.sqrt(vx**2 + vy**2)
                    vx = vx / v_magnitude * self.c
                    vy = vy / v_magnitude * self.c

            # Update position
            x += vx * dt
            y += vy * dt
            path.append((x, y))

        return path

    def generate_light_paths(self, num_rays=16):
        """Generate multiple light ray paths at various distances"""
        self.light_paths = []

        # Generate rays coming from different directions and distances
        for i in range(num_rays):
            angle = 2 * np.pi * i / num_rays

            # Create rays at varying distances
            distances = [self.schwarzschild_radius * factor for factor in [5, 10, 20]]

            for distance in distances:
                start_x = self.center + distance * np.cos(angle)
                start_y = self.center + distance * np.sin(angle)

                # Only generate if the starting point is in bounds
                if (0 <= start_x < self.size and 0 <= start_y < self.size):
                    # Calculate angle pointing somewhat toward the black hole
                    target_angle = np.arctan2(self.center - start_y, self.center - start_x)

                    # Add some deviation to see lensing effects
                    ray_angle = target_angle + np.random.uniform(-0.2, 0.2)

                    # Simulate ray path
                    path = self.simulate_light_ray(start_x, start_y, ray_angle)
                    if len(path) > 2:  # Only keep paths with decent length
                        self.light_paths.append(path)

    def calculate_accretion_disk(self):
        """Calculate a physically accurate accretion disk based on temperature profile"""
        # Create a coordinate grid
        y, x = np.indices((self.size, self.size))

        # Calculate radial distance from center for all points
        dx = x - self.center
        dy = y - self.center
        r = np.sqrt(dx**2 + dy**2)

        # Initialize disk intensity array
        disk_intensity = np.zeros((self.size, self.size))
        temperature = np.zeros((self.size, self.size))

        # Define accretion disk boundaries
        # Inner edge is at ISCO (Innermost Stable Circular Orbit)
        # For Schwarzschild black hole: ISCO = 6GM/c²
        inner_radius = self.isco_radius
        outer_radius = self.isco_radius * 5  # Typical accretion disk extent

        # Define disk mask
        disk_mask = (r >= inner_radius) & (r <= outer_radius)

        if np.any(disk_mask):
            # Temperature profile in a realistic accretion disk follows T ∝ r^(-3/4)
            # Normalized to peak at the inner edge
            r_disk = r[disk_mask]
            temperature[disk_mask] = (r_disk / inner_radius)**(-0.75)

            # Calculate intensity based on temperature (Stefan-Boltzmann law: I ∝ T^4)
            disk_intensity[disk_mask] = temperature[disk_mask]**4

            # Normalize intensity
            if np.max(disk_intensity) > 0:
                disk_intensity = disk_intensity / np.max(disk_intensity)

            # Apply relativistic Doppler and gravitational redshift effects
            # Calculate orbital velocity at each radius (relativistic)
            orbital_velocity = np.zeros_like(r)
            valid_r = (r > self.schwarzschild_radius)

            # Calculate relativistic orbital velocities
            orbital_velocity[valid_r] = np.sqrt(self.G * self.black_hole_mass / r[valid_r])

            # Calculate angle from x-axis for each point
            theta = np.arctan2(dy, dx)

            # Calculate Doppler shift factor based on line-of-sight velocity
            # We'll simulate viewing from a 45-degree inclination
            doppler_factor = np.ones_like(r)
            doppler_mask = disk_mask & valid_r

            if np.any(doppler_mask):
                # Line of sight velocity component
                v_los = orbital_velocity[doppler_mask] * np.sin(theta[doppler_mask]) * np.sin(np.pi/4)

                # Doppler factor: sqrt((1-v/c)/(1+v/c))
                beta = v_los / self.c
                doppler_factor[doppler_mask] = np.sqrt((1 - beta) / (1 + beta))

                # Enhance blue-shifted regions and dim red-shifted regions
                # We'll also check whether v_los is positive or negative
                blueshifted = (v_los > 0)
                redshifted = (v_los <= 0)

                # Apply Doppler boosting
                disk_intensity[doppler_mask][blueshifted] *= doppler_factor[doppler_mask][blueshifted]**4
                disk_intensity[doppler_mask][redshifted] *= doppler_factor[doppler_mask][redshifted]**2

        return disk_intensity

def visualize_relativistic_black_hole(fast_mode=True, black_hole_mass=5.0):  # Added black_hole_mass parameter with default of 5.0
    """Visualize the black hole simulation"""
    # Create black hole simulation
    if fast_mode:
        # Smaller simulation for faster rendering
        sim = GeneralRelativisticBlackHole(size=100, black_hole_mass=black_hole_mass, particle_count=300)
    else:
        # Larger simulation for better quality
        sim = GeneralRelativisticBlackHole(size=200, black_hole_mass=black_hole_mass, particle_count=600)

    # Initialize the plot
    fig_size = 8 if fast_mode else 10
    fig, ax = plt.subplots(figsize=(fig_size, fig_size), facecolor='black')
    ax.set_facecolor('black')
    plt.title('General Relativistic Black Hole Simulation', color='white', fontsize=16)
    plt.axis('off')

    # Create custom colormap for accretion disk
    # More physically accurate colors based on temperature
    # Hotter inner regions (white/blue) to cooler outer regions (red/orange)
    colors_disk = [
        (0, 0, 0, 0),        # Transparent for no disk
        (0.6, 0, 0, 1),      # Deep red (coolest)
        (1, 0.3, 0, 1),      # Orange-red
        (1, 0.7, 0, 1),      # Yellow-orange
        (1, 1, 1, 1),        # White (hot)
        (0.7, 0.7, 1, 1)     # Blue-white (hottest)
    ]
    cmap_disk = LinearSegmentedColormap.from_list('accretion_disk', colors_disk)

    # Initial plots
    particle_plot, = ax.plot([], [], 'o', color='cyan', alpha=0.7, markersize=3 if fast_mode else 2)

    # Light paths
    num_light_rays = 16 if fast_mode else 32
    light_plots = [ax.plot([], [], '-', color='yellow', alpha=0.3, linewidth=1)[0]
                  for _ in range(num_light_rays)]

    # Calculate accretion disk
    disk_intensity = sim.calculate_accretion_disk()
    interp = 'nearest' if fast_mode else 'bilinear'
    disk_img = ax.imshow(disk_intensity, cmap=cmap_disk,
                         extent=[0, sim.size, 0, sim.size], origin='lower',
                         interpolation=interp)

    # Plot black hole (event horizon)
    circle = plt.Circle((sim.center, sim.center), sim.schwarzschild_radius, color='black', zorder=10)
    ax.add_patch(circle)

    # Plot ergosphere (if spinning black hole)
    if sim.spin > 0:
        ergosphere = plt.Circle((sim.center, sim.center), sim.ergosphere_radius,
                               color='black', alpha=0.3, zorder=9)
        ax.add_patch(ergosphere)
    else:
        ergosphere = None

    # Add text display for black hole info
    info_text = ax.text(5, 5, "", color='white', fontsize=10, ha='left', va='bottom')
    physics_text = ax.text(sim.size-5, 5, "", color='white', fontsize=8, ha='right', va='bottom')

    # Generate initial light paths
    sim.generate_light_paths(num_rays=len(light_plots)//3)  # Divide by 3 because we're plotting from different distances

    def init():
        """Initialize the animation"""
        particle_plot.set_data([], [])
        for lp in light_plots:
            lp.set_data([], [])
        ax.set_xlim(0, sim.size)
        ax.set_ylim(0, sim.size)
        info_text.set_text("")
        physics_text.set_text("")
        return [particle_plot] + light_plots + [disk_img, circle, info_text, physics_text]

    def update(frame):
        """Update the animation for each frame"""
        # Update physics at smaller time steps for stability
        steps_per_frame = 3 if fast_mode else 5
        dt = 0.01 / steps_per_frame

        for _ in range(steps_per_frame):
            sim.update_particles(dt=dt)

        # Update black hole radius (based on mass changes)
        circle.set_radius(sim.schwarzschild_radius)

        # Update ergosphere (if present)
        if ergosphere is not None:
            ergosphere.set_radius(sim.ergosphere_radius)

        # Get active particles
        active_indices = np.where(sim.particles['active'])[0]
        particle_plot.set_data(sim.particles['x'][active_indices],
                              sim.particles['y'][active_indices])

        # Update display text
        mass_ratio = sim.black_hole_mass / sim.initial_mass
        info_text.set_text(
            f"Schwarzschild Radius: {sim.schwarzschild_radius:.2f}\n"
            f"Black Hole Mass: {mass_ratio:.2f}× initial\n"
            f"Particles Consumed: {sim.particles_consumed}"
        )

        physics_text.set_text(
            f"ISCO Radius: {sim.isco_radius:.2f}\n"
            f"Spin Parameter: {sim.spin:.1f}\n"
            f"Ergosphere Radius: {sim.ergosphere_radius:.2f}"
        )

        # Regenerate accretion disk occasionally
        if frame % 20 == 0:
            disk_intensity = sim.calculate_accretion_disk()
            disk_img.set_data(disk_intensity)

        # Regenerate light paths less frequently
        if frame % 40 == 0:
            sim.generate_light_paths(num_rays=len(light_plots)//3)

        # Update light path plots
        for i, light_path in enumerate(sim.light_paths):
            if i < len(light_plots):
                xs, ys = zip(*light_path) if light_path else ([], [])
                light_plots[i].set_data(xs, ys)

        # Clear unused light plots
        for i in range(len(sim.light_paths), len(light_plots)):
            light_plots[i].set_data([], [])

        plots = [particle_plot] + light_plots + [disk_img, circle, info_text, physics_text]
        if ergosphere is not None:
            plots.append(ergosphere)

        return plots

    # Create animation
    interval = 30 if fast_mode else 50  # milliseconds
    ani = FuncAnimation(fig, update, init_func=init, blit=True, interval=interval)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # You can adjust the black hole mass here
    visualize_relativistic_black_hole(fast_mode=True, black_hole_mass=10.0)  # Starting with a black hole 10x the original size