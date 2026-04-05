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
        self.schwarzschild_radius = 2 * self.G * self.black_hole_mass / (self.c ** 2)
        self.initial_schwarzschild = self.schwarzschild_radius

        # ISCO radius (Innermost Stable Circular Orbit)
        self.isco_radius = 6 * self.G * self.black_hole_mass / (self.c ** 2)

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

        # Zoom control
        self.zoom_level = 1.0
        self.view_center_x = self.center_x
        self.view_center_y = self.center_y

    def generate_warped_gravity_grid(self):
        """Generate a warped spacetime grid showing gravitational effects"""
        # Create base grid
        grid_spacing = max(self.width, self.height) / 20

        # Horizontal lines (showing time dilation/length contraction)
        horizontal_lines = []
        y_positions = np.arange(0, self.height, grid_spacing)

        for y_pos in y_positions:
            x_points = np.linspace(0, self.width, 100)
            y_points = np.full_like(x_points, y_pos)

            # Warp the grid based on distance from black hole
            for i in range(len(x_points)):
                dx = x_points[i] - self.center_x
                dy = y_points[i] - self.center_y
                r = np.sqrt(dx ** 2 + dy ** 2)

                if r > self.schwarzschild_radius * 1.1:
                    # Gravitational warping effect
                    warp_strength = (self.schwarzschild_radius * 5) / (r + self.schwarzschild_radius)

                    # Bend towards black hole (stronger closer to it)
                    bend_factor = warp_strength * 0.3
                    y_points[i] += bend_factor * (-dy / r) * np.sin(self.total_time * 0.5 + r * 0.1)

                    # Add slight curvature
                    curve_strength = warp_strength * 0.5
                    y_points[i] += curve_strength * np.sin((x_points[i] - self.center_x) * 0.05)

            horizontal_lines.append((x_points, y_points))

        # Vertical lines (showing spatial warping)
        vertical_lines = []
        x_positions = np.arange(0, self.width, grid_spacing)

        for x_pos in x_positions:
            y_points = np.linspace(0, self.height, 100)
            x_points = np.full_like(y_points, x_pos)

            # Warp the vertical grid lines
            for i in range(len(y_points)):
                dx = x_points[i] - self.center_x
                dy = y_points[i] - self.center_y
                r = np.sqrt(dx ** 2 + dy ** 2)

                if r > self.schwarzschild_radius * 1.1:
                    # Gravitational warping effect
                    warp_strength = (self.schwarzschild_radius * 5) / (r + self.schwarzschild_radius)

                    # Bend towards black hole
                    bend_factor = warp_strength * 0.3
                    x_points[i] += bend_factor * (-dx / r) * np.sin(self.total_time * 0.5 + r * 0.1)

                    # Add radial compression effect near black hole
                    compression = warp_strength * 0.4
                    x_points[i] += compression * np.sin((y_points[i] - self.center_y) * 0.05)

            vertical_lines.append((x_points, y_points))

        return horizontal_lines, vertical_lines

    def generate_gravitational_field_lines(self):
        """Generate enhanced field lines showing gravitational pull with warping"""
        field_lines = []

        # Create field lines starting from various points around the black hole
        num_lines = 16
        angles = np.linspace(0, 2 * np.pi, num_lines, endpoint=False)

        # Start field lines from multiple radii with different densities
        start_radii = [
            self.schwarzschild_radius * 6,
            self.schwarzschild_radius * 12,
            self.schwarzschild_radius * 20,
            self.schwarzschild_radius * 30
        ]

        for start_radius in start_radii:
            # More lines closer to the black hole
            density_factor = max(1, int(4 - start_radius / (self.schwarzschild_radius * 10)))
            current_angles = np.linspace(0, 2 * np.pi, num_lines * density_factor, endpoint=False)

            for angle in current_angles:
                # Starting point
                start_x = self.center_x + start_radius * np.cos(angle)
                start_y = self.center_y + start_radius * np.sin(angle)

                # Skip if starting point is outside view
                margin = max(self.width, self.height) * 0.2
                if (start_x < -margin or start_x > self.width + margin or
                        start_y < -margin or start_y > self.height + margin):
                    continue

                # Trace field line towards black hole with warping effects
                line_x = [start_x]
                line_y = [start_y]

                current_x, current_y = start_x, start_y

                # Trace the field line
                for step in range(150):
                    dx = current_x - self.center_x
                    dy = current_y - self.center_y
                    r = np.sqrt(dx ** 2 + dy ** 2)

                    # Stop if too close to black hole
                    if r < self.schwarzschild_radius * 1.2:
                        break

                    # Calculate enhanced field direction with curvature
                    field_strength = self.G * self.black_hole_mass / (r ** 2)

                    # Basic radial component
                    radial_x = -dx / r * field_strength * 0.25
                    radial_y = -dy / r * field_strength * 0.25

                    # Add frame dragging effect (spacetime rotation)
                    if r < self.schwarzschild_radius * 15:
                        drag_strength = (self.schwarzschild_radius * 15 - r) / (self.schwarzschild_radius * 14)
                        drag_strength *= 0.15

                        # Tangential component (perpendicular to radial)
                        tangent_x = -dy / r * drag_strength
                        tangent_y = dx / r * drag_strength

                        radial_x += tangent_x
                        radial_y += tangent_y

                    # Add warping oscillation to show spacetime distortion
                    warp_phase = self.total_time * 0.8 + r * 0.1 + angle
                    warp_strength = 0.05 * np.exp(-r / (self.schwarzschild_radius * 10))

                    warp_x = warp_strength * np.sin(warp_phase)
                    warp_y = warp_strength * np.cos(warp_phase * 1.3)

                    # Combine all effects
                    field_x = radial_x + warp_x
                    field_y = radial_y + warp_y

                    # Move along field line
                    current_x += field_x
                    current_y += field_y

                    line_x.append(current_x)
                    line_y.append(current_y)

                    # Stop if line goes out of bounds
                    if (current_x < -margin or current_x > self.width + margin or
                            current_y < -margin or current_y > self.height + margin):
                        break

                if len(line_x) > 8:  # Only add if line has sufficient points
                    field_lines.append((line_x, line_y))

        return field_lines

    def add_particle(self, x, y, vx=0, vy=0, mass=None, size=None):
        """Add a single particle at the specified position with variable size"""
        # Random size if not specified
        if size is None:
            size = np.random.uniform(0.5, 2.5)

        # Mass scales with size (volume ~ size^3, but we'll use size^2 for visibility)
        if mass is None:
            base_mass = 0.005 * self.black_hole_mass
            mass = base_mass * (size ** 2)

        # Add some initial velocity if none provided
        if vx == 0 and vy == 0:
            # Small random velocity
            angle = np.random.uniform(0, 2 * np.pi)
            speed = np.random.uniform(0.1, 0.3)
            vx = np.cos(angle) * speed
            vy = np.sin(angle) * speed

        particle = {
            'x': x,
            'y': y,
            'vx': vx,
            'vy': vy,
            'mass': mass,
            'size': size,  # Size multiplier for visual display
            'trail_x': [x],
            'trail_y': [y],
            'max_trail_length': 50  # Maximum number of trail points
        }
        self.particles.append(particle)

    def check_particle_collisions(self):
        """Check and handle collisions between particles"""
        particles_to_remove = set()
        particles_to_add = []

        for i in range(len(self.particles)):
            if i in particles_to_remove:
                continue

            for j in range(i + 1, len(self.particles)):
                if j in particles_to_remove:
                    continue

                p1 = self.particles[i]
                p2 = self.particles[j]

                # Calculate distance between particles
                dx = p2['x'] - p1['x']
                dy = p2['y'] - p1['y']
                dist = np.sqrt(dx ** 2 + dy ** 2)

                # Collision radius based on particle size
                collision_radius = (p1['size'] + p2['size']) * 0.3

                if dist < collision_radius and dist > 0:
                    # Particles collide - merge them
                    # Conservation of momentum
                    total_mass = p1['mass'] + p2['mass']
                    new_vx = (p1['mass'] * p1['vx'] + p2['mass'] * p2['vx']) / total_mass
                    new_vy = (p1['mass'] * p1['vy'] + p2['mass'] * p2['vy']) / total_mass

                    # Conservation of mass/energy - center of mass position
                    new_x = (p1['mass'] * p1['x'] + p2['mass'] * p2['x']) / total_mass
                    new_y = (p1['mass'] * p1['y'] + p2['mass'] * p2['y']) / total_mass

                    # New size based on combined mass (using square root for 2D visualization)
                    new_size = np.sqrt(p1['size'] ** 2 + p2['size'] ** 2)

                    # Mark particles for removal
                    particles_to_remove.add(i)
                    particles_to_remove.add(j)

                    # Create new merged particle
                    particles_to_add.append({
                        'x': new_x,
                        'y': new_y,
                        'vx': new_vx,
                        'vy': new_vy,
                        'mass': total_mass,
                        'size': new_size,
                        'trail_x': [new_x],
                        'trail_y': [new_y],
                        'max_trail_length': 50
                    })

                    break  # Move to next particle i

        # Remove collided particles (in reverse order to maintain indices)
        for i in sorted(particles_to_remove, reverse=True):
            self.particles.pop(i)

        # Add new merged particles
        self.particles.extend(particles_to_add)

    def relativistic_acceleration(self, x, y, vx, vy):
        """Calculate acceleration using GR-like physics"""
        dx = x - self.center_x
        dy = y - self.center_y
        r = np.sqrt(dx ** 2 + dy ** 2)

        # Avoid division by zero
        r = np.maximum(r, 0.01)

        # Unit vector pointing towards black hole
        r_hat_x = -dx / r
        r_hat_y = -dy / r

        # Base gravitational acceleration
        a_magnitude = self.G * self.black_hole_mass / (r ** 2)

        # Enhanced effects near the black hole for dramatic realism
        r_s = self.schwarzschild_radius

        if r < r_s * 2:
            # Very strong acceleration near event horizon
            enhancement = (r_s * 2 / r) ** 1.5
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
            r = np.sqrt(dx ** 2 + dy ** 2)

            # Check if particle is consumed by black hole
            if r < self.schwarzschild_radius * 1.05:
                self.particles_consumed += 1
                self.total_mass_accreted += particle['mass']
                self.black_hole_mass += particle['mass']

                # Update Schwarzschild radius as black hole grows
                self.schwarzschild_radius = 2 * self.G * self.black_hole_mass / (self.c ** 2)
                self.isco_radius = 6 * self.G * self.black_hole_mass / (self.c ** 2)

                particles_to_remove.append(i)
                continue

            # Check if particle is way out of bounds
            margin = max(self.width, self.height) * 0.1
            if (x < -margin or x > self.width + margin or
                    y < -margin or y > self.height + margin):
                particles_to_remove.append(i)
                continue

            # Calculate relativistic acceleration
            ax, ay = self.relativistic_acceleration(x, y, vx, vy)

            # Update velocity
            particle['vx'] += ax * dt
            particle['vy'] += ay * dt

            # Apply speed limit (can't exceed speed of light)
            speed = np.sqrt(particle['vx'] ** 2 + particle['vy'] ** 2)
            if speed > 0.8 * self.c:
                factor = (0.8 * self.c) / speed
                particle['vx'] *= factor
                particle['vy'] *= factor

            # Update position
            particle['x'] += particle['vx'] * dt
            particle['y'] += particle['vy'] * dt

            # Update trail based on speed
            # Calculate current speed for trail length
            current_speed = np.sqrt(particle['vx'] ** 2 + particle['vy'] ** 2)

            # Trail length based on speed (faster = longer trail)
            # Normalize speed to a reasonable range
            speed_factor = current_speed / self.c  # Relative to speed of light
            trail_length = int(10 + speed_factor * 40)  # 10-50 points based on speed
            trail_length = min(trail_length, particle['max_trail_length'])

            # Add current position to trail
            particle['trail_x'].append(particle['x'])
            particle['trail_y'].append(particle['y'])

            # Limit trail length based on current speed
            if len(particle['trail_x']) > trail_length:
                particle['trail_x'].pop(0)
                particle['trail_y'].pop(0)

        # Remove consumed or out-of-bounds particles
        for i in reversed(particles_to_remove):
            self.particles.pop(i)

        # Check for particle collisions
        self.check_particle_collisions()

    def calculate_accretion_disk_3d_view(self):
        """Calculate 3D-perspective view of accretion disk showing top, bottom, and side"""
        # Create coordinate grids
        width_points = self.width // 2
        height_points = self.height // 2

        x_coords = np.linspace(0, self.width, width_points)
        y_coords = np.linspace(0, self.height, height_points)
        X, Y = np.meshgrid(x_coords, y_coords)

        # Distance from black hole center
        dx = X - self.center_x
        dy = Y - self.center_y

        disk_intensity = np.zeros((height_points, width_points))

        # Disk parameters
        inner_radius = self.isco_radius
        outer_radius = self.isco_radius * 6
        disk_thickness = self.isco_radius * 0.8

        # Calculate 3D radial distance (accounting for perspective)
        # We're looking at the disk from a slight angle, not pure side view
        r_3d = np.sqrt(dx ** 2 + (dy * 0.3) ** 2)  # Compress Y for perspective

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
            radial_temp = (r_values / inner_radius) ** (-0.75)

            # Height-based attenuation (equatorial plane is brightest)
            height_factor = np.abs(y_values - self.center_y)
            height_attenuation = np.exp(-height_factor ** 2 / (disk_thickness ** 2 * 0.3))

            # Different intensities for different regions
            intensity = np.zeros_like(r_values)

            # Equatorial region (brightest)
            equatorial_points = total_disk_mask & equatorial_mask
            if np.any(equatorial_points):
                eq_r = r_3d[equatorial_points]
                eq_temp = (eq_r / inner_radius) ** (-0.75)
                eq_height = np.abs(Y[equatorial_points] - self.center_y)
                eq_attenuation = np.exp(-eq_height ** 2 / (disk_thickness ** 2 * 0.5))
                disk_intensity[equatorial_points] = eq_temp * eq_attenuation

            # Upper disk region (dimmer)
            upper_points = total_disk_mask & upper_mask
            if np.any(upper_points):
                up_r = r_3d[upper_points]
                up_temp = (up_r / inner_radius) ** (-0.75) * 0.6  # Dimmer
                up_height = np.abs(Y[upper_points] - upper_disk_y)
                up_attenuation = np.exp(-up_height ** 2 / (disk_thickness ** 2 * 0.3))
                disk_intensity[upper_points] = up_temp * up_attenuation

            # Lower disk region (dimmer)
            lower_points = total_disk_mask & lower_mask
            if np.any(lower_points):
                low_r = r_3d[lower_points]
                low_temp = (low_r / inner_radius) ** (-0.75) * 0.6  # Dimmer
                low_height = np.abs(Y[lower_points] - lower_disk_y)
                low_attenuation = np.exp(-low_height ** 2 / (disk_thickness ** 2 * 0.3))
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
        angles = np.linspace(0, 2 * np.pi, num_points)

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
        upper_angles = np.linspace(0, 2 * np.pi, 50)

        # Tilted perspective for upper ring
        upper_x = self.center_x + upper_radius * np.cos(upper_angles)
        upper_y = self.center_y + upper_radius * 0.4 * np.sin(upper_angles) + photon_radius * 0.3

        # Add different oscillation phase
        upper_oscillation = 0.6 * np.sin(self.total_time * 1.2 + np.pi / 3)
        upper_y += upper_oscillation * 0.2

        upper_path = list(zip(upper_x, upper_y))
        self.light_paths.append(upper_path)

        # Lower tilted ring
        lower_radius = photon_radius * 0.9
        lower_angles = np.linspace(0, 2 * np.pi, 50)

        lower_x = self.center_x + lower_radius * np.cos(lower_angles)
        lower_y = self.center_y + lower_radius * 0.4 * np.sin(lower_angles) - photon_radius * 0.3

        # Different oscillation for lower ring
        lower_oscillation = 0.6 * np.sin(self.total_time * 1.2 - np.pi / 3)
        lower_y += lower_oscillation * 0.2

        lower_path = list(zip(lower_x, lower_y))
        self.light_paths.append(lower_path)

        # Add some perpendicular rings to show the full 3D structure
        # Vertical ring (side view of a ring perpendicular to the disk)
        perp_angles = np.linspace(0, 2 * np.pi, 40)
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

    def set_zoom(self, zoom_delta):
        """Adjust zoom level"""
        old_zoom = self.zoom_level
        self.zoom_level *= (1.1 if zoom_delta > 0 else 0.9)
        self.zoom_level = max(0.5, min(self.zoom_level, 5.0))  # Clamp zoom
        return old_zoom != self.zoom_level


def visualize_interstellar_black_hole():
    """Create the Interstellar-style black hole visualization"""
    sim = InterstellarBlackHole(width=150, height=100, black_hole_mass=8.0)

    # Create figure with black background
    fig, ax = plt.subplots(figsize=(16, 11), facecolor='black')
    ax.set_facecolor('black')

    plt.title('Interactive Black Hole with Spacetime Warping\n'
              'Click to add particles | [1-9] Speed | [0] Normal | [c] Clear | [r] Reset | Scroll to zoom',
              color='white', fontsize=14, pad=20)
    plt.axis('off')

    # Create colormap for accretion disk
    colors_disk = [
        (0, 0, 0, 0),  # Transparent
        (0.3, 0.1, 0, 0.6),  # Dark red
        (0.8, 0.2, 0, 0.8),  # Red
        (1, 0.5, 0, 0.9),  # Orange
        (1, 0.8, 0.2, 1),  # Yellow
        (1, 1, 0.8, 1),  # Bright yellow
        (0.8, 0.8, 1, 1)  # Blue-white (hottest)
    ]
    cmap_disk = LinearSegmentedColormap.from_list('accretion_disk', colors_disk)

    # Initialize plot elements
    particle_plots = []  # Will hold individual particle plots
    trail_plots = []  # Will hold particle trails
    field_line_plots = []  # Will hold gravitational field lines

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

    # Initialize gravitational field lines
    for _ in range(50):  # Pre-allocate field line plots
        line, = ax.plot([], [], '-', color='cyan', alpha=0.15, linewidth=0.8, zorder=1)
        field_line_plots.append(line)

    # Info text
    info_text = ax.text(0.02, 0.98, "", color='white', fontsize=11,
                        ha='left', va='top', weight='bold', transform=ax.transAxes,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor='black', alpha=0.7))

    time_text = ax.text(0.5, 0.02, "", color='yellow', fontsize=10,
                        ha='center', va='bottom', transform=ax.transAxes,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor='black', alpha=0.7))

    zoom_text = ax.text(0.98, 0.02, "", color='cyan', fontsize=10,
                        ha='right', va='bottom', transform=ax.transAxes,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor='black', alpha=0.7))

    def update_view():
        """Update the view based on zoom level"""
        zoom = sim.zoom_level
        half_width = (sim.width / 2) / zoom
        half_height = (sim.height / 2) / zoom

        ax.set_xlim(sim.center_x - half_width, sim.center_x + half_width)
        ax.set_ylim(sim.center_y - half_height, sim.center_y + half_height)

    # Click handler
    def on_click(event):
        if event.inaxes == ax and event.xdata and event.ydata:
            # Add particle at click location
            x, y = event.xdata, event.ydata

            # Add some initial velocity towards or around the black hole
            dx = sim.center_x - x
            dy = sim.center_y - y
            r = np.sqrt(dx ** 2 + dy ** 2)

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

            # Add particle with random size
            sim.add_particle(x, y, vx, vy)

    # Scroll handler for zoom
    def on_scroll(event):
        if event.inaxes == ax:
            if sim.set_zoom(event.step):
                update_view()
                fig.canvas.draw_idle()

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
            update_view()

    # Connect event handlers
    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key_press)
    fig.canvas.mpl_connect('scroll_event', on_scroll)

    # Animation function
    def animate(frame):
        # Update simulation
        sim.update_particles()

        # Generate photon sphere paths
        sim.generate_photon_sphere_3d()

        # Update photon sphere visualization
        for i, line in enumerate(photon_plots):
            if i < len(sim.light_paths):
                path = sim.light_paths[i]
                if path:
                    x_coords, y_coords = zip(*path)
                    line.set_data(x_coords, y_coords)
            else:
                line.set_data([], [])

        # Update accretion disk
        disk_intensity = sim.calculate_accretion_disk_3d_view()
        disk_img.set_array(disk_intensity)

        # Update gravitational field lines
        field_lines = sim.generate_gravitational_field_lines()
        for i, line in enumerate(field_line_plots):
            if i < len(field_lines):
                line_x, line_y = field_lines[i]
                line.set_data(line_x, line_y)
            else:
                line.set_data([], [])

        # Remove old particle plots
        for plot in particle_plots[:]:
            plot.remove()
        particle_plots.clear()

        for plot in trail_plots[:]:
            plot.remove()
        trail_plots.clear()

        # Draw particles and their trails
        for particle in sim.particles:
            # Draw particle trail (opacity based on trail length/speed)
            if len(particle['trail_x']) > 1:
                trail_line, = ax.plot(particle['trail_x'], particle['trail_y'],
                                      '-', color='orange', alpha=0.6, linewidth=1.5)
                trail_plots.append(trail_line)

            # Draw particle with size based on particle size
            visual_size = 20 + particle['size'] * 20  # Scale visual size
            particle_plot = ax.scatter([particle['x']], [particle['y']],
                                       s=visual_size, c='white', marker='o',
                                       edgecolors='orange', linewidth=1, zorder=5)
            particle_plots.append(particle_plot)

        # Update event horizon size if black hole has grown
        event_horizon.width = sim.schwarzschild_radius * 2
        event_horizon.height = sim.schwarzschild_radius * 0.8

        upper_cap.width = sim.schwarzschild_radius * 1.6
        upper_cap.height = sim.schwarzschild_radius * 0.3
        upper_cap.center = (sim.center_x, sim.center_y + sim.schwarzschild_radius * 0.6)

        lower_cap.width = sim.schwarzschild_radius * 1.6
        lower_cap.height = sim.schwarzschild_radius * 0.3
        lower_cap.center = (sim.center_x, sim.center_y - sim.schwarzschild_radius * 0.6)

        # Update info text
        mass_growth = ((sim.black_hole_mass / sim.initial_mass) - 1) * 100
        info_text.set_text(f'Particles: {len(sim.particles)}\n'
                           f'Consumed: {sim.particles_consumed}\n'
                           f'BH Mass: {sim.black_hole_mass:.3f}\n'
                           f'Growth: +{mass_growth:.1f}%\n'
                           f'Speed: {sim.time_speed:.1f}x')

        # Update time text
        time_text.set_text(f'Simulation Time: {sim.total_time:.1f}s')

        # Update zoom text
        zoom_text.set_text(f'Zoom: {sim.zoom_level:.1f}x')

        return [disk_img, event_horizon, upper_cap, lower_cap, info_text, time_text, zoom_text] + \
            photon_plots + field_line_plots + particle_plots + trail_plots

    # Set up the plot with initial zoom
    update_view()
    ax.set_aspect('equal')

    # Start animation
    anim = FuncAnimation(fig, animate, interval=50, blit=False, cache_frame_data=False)

    # Show instructions
    print("=== Enhanced Interstellar Black Hole Simulation ===")
    print("Controls:")
    print("- Click anywhere to add particles (random sizes)")
    print("- Scroll to zoom in/out (centered on black hole)")
    print("- Press 1-9 to change time speed")
    print("- Press 0 for normal speed")
    print("- Press 'c' to clear all particles")
    print("- Press 'r' to reset simulation")
    print("\nFeatures:")
    print("- Trail length shows particle speed (longer = faster)")
    print("- Particles have different sizes and masses")
    print("- Particles collide and merge realistically")
    print("- Black hole grows as it consumes particles")
    print("\nWatch as particles spiral into the black hole!")

    plt.tight_layout()
    plt.show()


# Run the visualization
if __name__ == "__main__":
    visualize_interstellar_black_hole()