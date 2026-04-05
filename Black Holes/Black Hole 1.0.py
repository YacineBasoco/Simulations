import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.colors as colors
from matplotlib.colors import LinearSegmentedColormap

class BlackHoleSimulation:
    def __init__(self, size=100, schwarzschild_radius=5, particle_count=300):
        self.size = size
        self.schwarzschild_radius = schwarzschild_radius
        self.initial_radius = schwarzschild_radius  # Store initial radius for growth calculation
        self.particle_count = particle_count
        self.center = size // 2
        self.particles_consumed = 0
        self.growth_factor = 0.05  # How much the black hole grows per particle
        self.max_radius = size // 2  # Maximum radius before "absorbing the page"

        # Initialize gravitational field
        self.x, self.y = np.meshgrid(np.linspace(0, size-1, size), np.linspace(0, size-1, size))
        self.distances = np.sqrt((self.x - self.center)**2 + (self.y - self.center)**2)

        # Create particles
        self.init_particles()

        # For storing light paths
        self.light_paths = []

        # Momentum decay factor (particles slowly lose energy)
        self.momentum_decay = 0.995

    def init_particles(self):
        # Initialize particles in a circular distribution around the black hole
        angles = np.random.uniform(0, 2*np.pi, self.particle_count)
        radii = np.random.uniform(self.schwarzschild_radius*2, self.size//2, self.particle_count)

        self.particles = {
            'x': self.center + radii * np.cos(angles),
            'y': self.center + radii * np.sin(angles),
            'vx': np.random.uniform(-0.5, 0.5, self.particle_count),
            'vy': np.random.uniform(-0.5, 0.5, self.particle_count),
            'active': np.ones(self.particle_count, dtype=bool)
        }

        # Add some orbital velocity to make it more interesting
        for i in range(self.particle_count):
            dx = self.particles['x'][i] - self.center
            dy = self.particles['y'][i] - self.center
            r = np.sqrt(dx**2 + dy**2)

            # Orthogonal velocity for orbit
            self.particles['vx'][i] += -dy / r * np.sqrt(10 / max(r, 1))
            self.particles['vy'][i] += dx / r * np.sqrt(10 / max(r, 1))

    def spawn_particle_at_border(self):
        """Spawn a new particle at the border of the simulation"""
        # Choose which border to spawn from (0=top, 1=right, 2=bottom, 3=left)
        border = np.random.randint(0, 4)

        if border == 0:  # Top
            x = np.random.uniform(0, self.size)
            y = self.size - 1
            vx = np.random.uniform(-0.7, 0.7)
            vy = np.random.uniform(-1.5, -0.2)
        elif border == 1:  # Right
            x = self.size - 1
            y = np.random.uniform(0, self.size)
            vx = np.random.uniform(-1.5, -0.2)
            vy = np.random.uniform(-0.7, 0.7)
        elif border == 2:  # Bottom
            x = np.random.uniform(0, self.size)
            y = 0
            vx = np.random.uniform(-0.7, 0.7)
            vy = np.random.uniform(0.2, 1.5)
        else:  # Left
            x = 0
            y = np.random.uniform(0, self.size)
            vx = np.random.uniform(0.2, 1.5)
            vy = np.random.uniform(-0.7, 0.7)

        return x, y, vx, vy

    def gravitational_force(self, x, y):
        dx = x - self.center
        dy = y - self.center
        r = np.sqrt(dx**2 + dy**2)

        # Avoid division by zero
        r = np.maximum(r, 0.1)

        # Force magnitude (inverse square law with a cutoff for numerical stability)
        force_magnitude = 50 / (r**2)

        # Force direction (towards black hole)
        fx = -force_magnitude * dx / r
        fy = -force_magnitude * dy / r

        return fx, fy

    def update_particles(self):
        # Vectorized version for faster computation
        active_indices = np.where(self.particles['active'])[0]

        if len(active_indices) == 0:
            # Reinitialize particles if all are consumed
            self.init_particles()
            return

        # Calculate gravitational forces on all active particles at once
        x = self.particles['x'][active_indices]
        y = self.particles['y'][active_indices]

        # Calculate distances from black hole center
        dx = x - self.center
        dy = y - self.center
        r = np.sqrt(dx**2 + dy**2)
        r = np.maximum(r, 0.1)  # Avoid division by zero

        # Calculate force magnitude
        force_magnitude = 50 / (r**2)

        # Force components
        fx = -force_magnitude * dx / r
        fy = -force_magnitude * dy / r

        # Update velocities
        self.particles['vx'][active_indices] += fx * 0.01
        self.particles['vy'][active_indices] += fy * 0.01

        # Apply momentum decay (particles slowly lose energy)
        self.particles['vx'][active_indices] *= self.momentum_decay
        self.particles['vy'][active_indices] *= self.momentum_decay

        # Update positions
        self.particles['x'][active_indices] += self.particles['vx'][active_indices]
        self.particles['y'][active_indices] += self.particles['vy'][active_indices]

        # Check which particles are consumed by black hole
        r_new = np.sqrt((self.particles['x'][active_indices] - self.center)**2 +
                        (self.particles['y'][active_indices] - self.center)**2)
        consumed = r_new < self.schwarzschild_radius

        # Count newly consumed particles and grow black hole
        newly_consumed = active_indices[consumed]
        if len(newly_consumed) > 0:
            self.particles_consumed += len(newly_consumed)
            # Grow the black hole
            self.schwarzschild_radius = self.initial_radius + self.growth_factor * self.particles_consumed

            # Deactivate consumed particles
            self.particles['active'][newly_consumed] = False

            # Respawn consumed particles at the border
            for i in newly_consumed:
                x, y, vx, vy = self.spawn_particle_at_border()
                self.particles['x'][i] = x
                self.particles['y'][i] = y
                self.particles['vx'][i] = vx
                self.particles['vy'][i] = vy
                self.particles['active'][i] = True

        # Check which particles are outside boundaries
        out_of_bounds = (
            (self.particles['x'][active_indices] < 0) |
            (self.particles['x'][active_indices] >= self.size) |
            (self.particles['y'][active_indices] < 0) |
            (self.particles['y'][active_indices] >= self.size)
        )

        # Respawn out-of-bounds particles at a different border
        oob_indices = active_indices[out_of_bounds]
        for i in oob_indices:
            x, y, vx, vy = self.spawn_particle_at_border()
            self.particles['x'][i] = x
            self.particles['y'][i] = y
            self.particles['vx'][i] = vx
            self.particles['vy'][i] = vy

    def is_too_large(self):
        """Check if the black hole has grown too large"""
        return self.schwarzschild_radius >= self.max_radius

    def simulate_light_ray(self, start_x, start_y, angle):
        """Simulate a light ray path near the black hole"""
        path = [(start_x, start_y)]
        x, y = start_x, start_y
        vx = np.cos(angle) * 2  # Light travels faster than particles
        vy = np.sin(angle) * 2

        for _ in range(100):  # Max 100 steps
            # Calculate gravitational force
            fx, fy = self.gravitational_force(x, y)

            # Update velocity (light bends due to gravity)
            vx += fx * 0.005
            vy += fy * 0.005

            # Normalize velocity (light speed remains constant)
            speed = np.sqrt(vx**2 + vy**2)
            vx = vx / speed * 2
            vy = vy / speed * 2

            # Update position
            x += vx
            y += vy
            path.append((x, y))

            # Check if light is consumed by black hole
            dx = x - self.center
            dy = y - self.center
            r = np.sqrt(dx**2 + dy**2)

            if r < self.schwarzschild_radius or x < 0 or x >= self.size or y < 0 or y >= self.size:
                break

        return path

    def generate_light_paths(self, num_rays=8):
        """Generate multiple light ray paths"""
        self.light_paths = []
        for i in range(num_rays):
            angle = 2 * np.pi * i / num_rays
            start_x = self.center + self.size//3 * np.cos(angle)
            start_y = self.center + self.size//3 * np.sin(angle)
            path = self.simulate_light_ray(start_x, start_y, angle + np.pi)  # Ray pointing inward
            self.light_paths.append(path)

    def calculate_accretion_disk(self):
        """Calculate intensity for accretion disk visualization using vectorized operations"""
        # Create a coordinate grid
        y, x = np.indices((self.size, self.size))

        # Calculate radial distance from center for all points
        dx = x - self.center
        dy = y - self.center
        r = np.sqrt(dx**2 + dy**2)

        # Initialize disk intensity
        disk_intensity = np.zeros((self.size, self.size))

        # Define accretion disk boundaries with vectorized operations
        disk_mask = (r > self.schwarzschild_radius) & (r < self.schwarzschild_radius * 5)

        # Calculate intensity for points in the disk
        disk_points = r[disk_mask]
        intensity = 1.0 - (disk_points - self.schwarzschild_radius) / (self.schwarzschild_radius * 4)
        disk_intensity[disk_mask] = intensity**2

        return disk_intensity

# Main visualization code
def visualize_black_hole(fast_mode=True):
    # Create a black hole simulation with optimized parameters for speed
    if fast_mode:
        # Smaller simulation with fewer but larger particles
        sim = BlackHoleSimulation(size=100, schwarzschild_radius=5, particle_count=300)
    else:
        # Original settings for higher quality
        sim = BlackHoleSimulation(size=200, schwarzschild_radius=8, particle_count=2000)

    # Initialize the plot with smaller figure size for faster rendering
    fig_size = 8 if fast_mode else 10
    fig, ax = plt.subplots(figsize=(fig_size, fig_size), facecolor='black')
    ax.set_facecolor('black')
    plt.title('Black Hole Simulation', color='white', fontsize=16)
    plt.axis('off')

    # Create custom colormap for accretion disk
    colors_disk = [(0, 0, 0, 0), (0.8, 0, 0, 1), (1, 0.5, 0, 1), (1, 1, 1, 1)]
    cmap_disk = LinearSegmentedColormap.from_list('accretion_disk', colors_disk)

    # Initial plots with larger particle size
    particle_plot, = ax.plot([], [], 'o', color='cyan', alpha=0.7, markersize=4)

    # Fewer light paths for faster rendering
    num_light_rays = 8 if fast_mode else 16
    light_plots = [ax.plot([], [], '-', color='yellow', alpha=0.3, linewidth=1)[0]
                  for _ in range(num_light_rays)]

    # Calculate accretion disk intensity
    disk_intensity = sim.calculate_accretion_disk()
    # Use faster interpolation
    interp = 'nearest' if fast_mode else 'bilinear'
    disk_img = ax.imshow(disk_intensity, cmap=cmap_disk,
                         extent=[0, sim.size, 0, sim.size], origin='lower', interpolation=interp)

    # Plot black hole (event horizon)
    circle = plt.Circle((sim.center, sim.center), sim.schwarzschild_radius, color='black', zorder=10)
    ax.add_patch(circle)

    # Add text display for black hole info
    info_text = ax.text(5, 5, "", color='white', fontsize=10, ha='left', va='bottom')

    # Generate initial light paths
    sim.generate_light_paths(num_rays=len(light_plots))

    # Counter for consumed particles
    particles_consumed = 0

    def init():
        # Initialize plots
        particle_plot.set_data([], [])
        for lp in light_plots:
            lp.set_data([], [])
        ax.set_xlim(0, sim.size)
        ax.set_ylim(0, sim.size)
        info_text.set_text("")
        return [particle_plot] + light_plots + [disk_img, circle, info_text]

    def update(frame):
        # Update particle positions - do multiple updates per frame for faster visual speed
        steps_per_frame = 3 if fast_mode else 1
        for _ in range(steps_per_frame):
            sim.update_particles()

        # Update black hole size
        circle.set_radius(sim.schwarzschild_radius)

        # Check if black hole has grown too large
        if sim.is_too_large():
            plt.close(fig)
            print("Simulation ended: Black hole has consumed the universe!")
            return [particle_plot] + light_plots + [disk_img, circle, info_text]

        # Get active particles
        active_indices = np.where(sim.particles['active'])[0]
        particle_plot.set_data(sim.particles['x'][active_indices],
                              sim.particles['y'][active_indices])

        # Update display text
        info_text.set_text(f"Black Hole Radius: {sim.schwarzschild_radius:.1f}\nParticles Consumed: {sim.particles_consumed}")

        # Regenerate accretion disk if the black hole has grown significantly
        if frame % 20 == 0:
            disk_intensity = sim.calculate_accretion_disk()
            disk_img.set_data(disk_intensity)

        # Regenerate light paths less frequently
        regen_interval = 40 if fast_mode else 20
        if frame % regen_interval == 0:
            sim.generate_light_paths(num_rays=len(light_plots))

        # Update light path plots
        for i, light_path in enumerate(sim.light_paths):
            if i < len(light_plots):
                xs, ys = zip(*light_path) if light_path else ([], [])
                light_plots[i].set_data(xs, ys)

        return [particle_plot] + light_plots + [disk_img, circle, info_text]

    # Create animation with faster interval and fewer frames
    interval = 20 if fast_mode else 50  # Milliseconds between frames (lower = faster)
    ani = FuncAnimation(fig, update, init_func=init, blit=True, interval=interval)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    visualize_black_hole(fast_mode=True)  # Set to True for faster performance