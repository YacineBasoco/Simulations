import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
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

        # Trajectory prediction and selection
        self.predicted_trajectory = None
        self.hover_position = None
        self.selected_particle = None
        self.selected_particle_trajectory = None
        self.last_trajectory_update = 0.0
        self.trajectory_update_interval = 0.1  # Update trajectory every 0.1 seconds
        self.right_mouse_pressed = False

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
        """Generate animated field lines that curve clockwise, respond to particles, and increase density with gravity"""
        field_lines = []

        # Define the boundary where gravitational influence becomes negligible
        surface_gravity = self.G * self.black_hole_mass / (self.schwarzschild_radius ** 2)
        threshold_gravity = surface_gravity * 0.001

        max_effective_radius = np.sqrt(self.G * self.black_hole_mass / threshold_gravity)
        max_view_radius = max(self.width, self.height) * 0.6
        max_effective_radius = min(max_effective_radius, max_view_radius)

        min_radius = self.schwarzschild_radius * 2.5

        # More shells for smoother density gradation
        num_shells = 8
        radii = np.logspace(np.log10(min_radius), np.log10(max_effective_radius), num_shells)

        for i, radius in enumerate(radii):
            # Much stronger density increase near black hole
            density_factor = (min_radius / radius) ** 2.0  # Increased exponent for more dramatic density
            base_lines = 32  # More base lines
            num_lines = max(12, int(base_lines * density_factor))

            # Line thickness based on gravity strength
            thickness = 1.2 * (min_radius / radius) ** 0.6
            thickness = max(0.4, min(1.5, thickness))

            # Animated angle offset for rotating field lines
            angle_offset = self.total_time * 0.3  # Clockwise rotation
            angles = np.linspace(0, 2 * np.pi, num_lines, endpoint=False) + angle_offset

            for angle in angles:
                # Starting point on this shell
                start_x = self.center_x + radius * np.cos(angle)
                start_y = self.center_y + radius * np.sin(angle)

                # Trace field line inward toward black hole
                line_x = [start_x]
                line_y = [start_y]

                current_x, current_y = start_x, start_y

                # Adaptive step size based on distance
                for step in range(200):
                    dx = current_x - self.center_x
                    dy = current_y - self.center_y
                    r = np.sqrt(dx ** 2 + dy ** 2)

                    # Stop if too close to event horizon
                    if r < self.schwarzschild_radius * 1.15:
                        break

                    # Calculate gravitational field direction (toward black hole)
                    r_hat_x = -dx / r
                    r_hat_y = -dy / r

                    # CLOCKWISE rotation component (perpendicular to radial)
                    tangent_x = dy / r  # Clockwise tangent
                    tangent_y = -dx / r

                    # Stronger frame dragging/rotation near black hole
                    if r < self.schwarzschild_radius * 15:
                        drag_strength = 0.3 * (1 - r / (self.schwarzschild_radius * 15)) ** 1.5
                        # Increase rotation effect
                        r_hat_x += tangent_x * drag_strength
                        r_hat_y += tangent_y * drag_strength

                    # Add particle gravitational warping
                    for particle in self.particles:
                        px, py = particle['x'], particle['y']
                        particle_dx = current_x - px
                        particle_dy = current_y - py
                        particle_r = np.sqrt(particle_dx ** 2 + particle_dy ** 2)

                        # Influence radius scales with particle size and mass
                        influence_radius = particle['size'] * 3.0 + particle['mass'] * 50

                        if particle_r < influence_radius and particle_r > 0.1:
                            # Particle pulls field lines toward it
                            warp_strength = (particle['mass'] * particle['size']) / (particle_r ** 2 + 0.1)
                            warp_strength = min(warp_strength, 0.5)  # Cap the warping

                            # Direction toward particle
                            particle_r_hat_x = -particle_dx / particle_r
                            particle_r_hat_y = -particle_dy / particle_r

                            # Add warping component
                            r_hat_x += particle_r_hat_x * warp_strength
                            r_hat_y += particle_r_hat_y * warp_strength

                    # Renormalize direction vector
                    norm = np.sqrt(r_hat_x ** 2 + r_hat_y ** 2)
                    if norm > 0:
                        r_hat_x /= norm
                        r_hat_y /= norm

                    # Step size scales with distance (smaller steps near black hole)
                    step_size = 0.12 * (r / self.schwarzschild_radius) ** 0.5
                    step_size = max(0.03, min(0.4, step_size))

                    # Move along field line
                    current_x += r_hat_x * step_size
                    current_y += r_hat_y * step_size

                    line_x.append(current_x)
                    line_y.append(current_y)

                if len(line_x) > 5:
                    # Return line_x, line_y, and thickness (3 values only)
                    field_lines.append((line_x, line_y, thickness))

        return field_lines

    def predict_particle_trajectory_from_state(self, x, y, vx, vy, max_steps=500):
        """Predict the trajectory of a particle from a specific state (position and velocity)"""
        r = np.sqrt((x - self.center_x) ** 2 + (y - self.center_y) ** 2)

        if r < self.schwarzschild_radius * 1.05:
            return None  # Too close

        trajectory = {'x': [], 'y': [], 'speeds': []}

        dt = 0.015

        # Simulate trajectory
        for step in range(max_steps):
            trajectory['x'].append(x)
            trajectory['y'].append(y)

            # Calculate speed for visualization
            speed = np.sqrt(vx ** 2 + vy ** 2)
            trajectory['speeds'].append(speed)

            # Check if consumed
            dx_bh = x - self.center_x
            dy_bh = y - self.center_y
            r = np.sqrt(dx_bh ** 2 + dy_bh ** 2)

            if r < self.schwarzschild_radius * 1.05:
                trajectory['fate'] = 'consumed'
                break

            # Check if escaped
            margin = max(self.width, self.height) * 0.1
            if (x < -margin or x > self.width + margin or
                    y < -margin or y > self.height + margin):
                # Check if actually escaping (speed > escape velocity)
                v_escape = np.sqrt(2 * self.G * self.black_hole_mass / r) if r > 0 else self.c
                if speed >= v_escape * 0.95:
                    trajectory['fate'] = 'escaped'
                else:
                    trajectory['fate'] = 'out_of_bounds'
                break

            # Calculate acceleration
            ax, ay = self.relativistic_acceleration(x, y, vx, vy)

            # Update velocity
            vx += ax * dt
            vy += ay * dt

            # Speed limit
            speed = np.sqrt(vx ** 2 + vy ** 2)
            if speed > 0.8 * self.c:
                factor = (0.8 * self.c) / speed
                vx *= factor
                vy *= factor

            # Update position
            x += vx * dt
            y += vy * dt

        else:
            # Max steps reached without clear fate
            trajectory['fate'] = 'orbiting'

        return trajectory

    def predict_particle_trajectory(self, start_x, start_y, max_steps=500):
        """Predict the trajectory of a particle if spawned at the given position"""
        # Calculate initial velocity (orbital + spiral like in add_particle)
        dx = self.center_x - start_x
        dy = self.center_y - start_y
        r = np.sqrt(dx ** 2 + dy ** 2)

        if r < self.schwarzschild_radius * 1.05:
            return None  # Too close to spawn

        # Set up initial conditions
        if r > self.schwarzschild_radius * 2:
            orbital_speed = np.sqrt(self.G * self.black_hole_mass / r) * 0.7
            vx = -dy / r * orbital_speed
            vy = dx / r * orbital_speed
            spiral_factor = 0.1
            vx += dx / r * spiral_factor
            vy += dy / r * spiral_factor
        else:
            vx = 0.0
            vy = 0.0

        return self.predict_particle_trajectory_from_state(start_x, start_y, vx, vy, max_steps)

    def update_selected_particle_trajectory(self):
        """Update the trajectory of the selected particle"""
        if self.selected_particle is not None and self.selected_particle in self.particles:
            particle = self.selected_particle
            # Predict trajectory from current particle state
            self.selected_particle_trajectory = self.predict_particle_trajectory_from_state(
                particle['x'], particle['y'], particle['vx'], particle['vy']
            )
            self.last_trajectory_update = self.total_time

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
            removed_particle = self.particles.pop(i)
            # If selected particle was removed, deselect it
            if removed_particle == self.selected_particle:
                self.selected_particle = None
                self.selected_particle_trajectory = None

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

                # If consumed particle was selected, deselect it
                if particle == self.selected_particle:
                    self.selected_particle = None
                    self.selected_particle_trajectory = None

                particles_to_remove.append(i)
                continue

            # Check if particle is way out of bounds
            margin = max(self.width, self.height) * 0.1
            if (x < -margin or x > self.width + margin or
                    y < -margin or y > self.height + margin):
                # If out-of-bounds particle was selected, deselect it
                if particle == self.selected_particle:
                    self.selected_particle = None
                    self.selected_particle_trajectory = None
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

        # Update selected particle trajectory periodically
        if self.selected_particle is not None:
            if self.total_time - self.last_trajectory_update >= self.trajectory_update_interval:
                self.update_selected_particle_trajectory()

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
        self.zoom_level *= (1.15 if zoom_delta > 0 else 0.85)  # Faster zoom
        self.zoom_level = max(0.005, min(self.zoom_level, 10.0))  # Much wider range
        return old_zoom != self.zoom_level


def visualize_interstellar_black_hole():
    """Create the Interstellar-style black hole visualization"""
    sim = InterstellarBlackHole(width=150, height=100, black_hole_mass=8.0)

    # Create figure with black background
    fig, ax = plt.subplots(figsize=(8, 6), facecolor='#121212')
    ax.set_facecolor('black')

    plt.title('Interactive Black Hole with Spacetime Warping\n'
              'Left Click: add particle | Right Click (hold): show trajectory | Left Click particle: select & view info\n'
              '[1-9] Speed | [0] Normal | [c] Clear | [r] Reset | Scroll to zoom',
              color='white', fontsize=8, pad=20)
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

    # Trajectory prediction plot
    trajectory_plot, = ax.plot([], [], '-', color='lime', alpha=0.8, linewidth=2, zorder=3)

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

    # Initialize gravitational field lines with varying thicknesses
    for _ in range(80):  # More lines to show density variations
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

    # Selected particle info text
    particle_info_text = ax.text(0.5, 0.95, "", color='lime', fontsize=9,
                                 ha='center', va='top', transform=ax.transAxes,
                                 bbox=dict(boxstyle="round,pad=0.5", facecolor='black', alpha=0.8))

    def update_view():
        """Update the view based on zoom level"""
        zoom = sim.zoom_level
        half_width = (sim.width / 2) / zoom
        half_height = (sim.height / 2) / zoom

        ax.set_xlim(sim.center_x - half_width, sim.center_x + half_width)
        ax.set_ylim(sim.center_y - half_height, sim.center_y + half_height)

    def get_world_size_for_zoom():
        """Calculate the visual size multiplier based on current zoom"""
        # Particle size should scale with zoom (get smaller when zooming out)
        # This makes particles appear proportional to the black hole
        return sim.zoom_level

    # Click handler
    def on_click(event):
        if event.inaxes == ax and event.xdata and event.ydata:
            x, y = event.xdata, event.ydata

            # Check if clicking on a particle (left click only)
            if event.button == 1:  # Left click
                clicked_particle = None
                min_dist = float('inf')

                for particle in sim.particles:
                    dx = particle['x'] - x
                    dy = particle['y'] - y
                    dist = np.sqrt(dx ** 2 + dy ** 2)
                    hit_radius = particle['size'] * 0.5

                    if dist < hit_radius and dist < min_dist:
                        min_dist = dist
                        clicked_particle = particle

                if clicked_particle:
                    # Select this particle
                    sim.selected_particle = clicked_particle
                    sim.update_selected_particle_trajectory()
                    return
                else:
                    # Deselect if clicking empty space
                    sim.selected_particle = None
                    sim.selected_particle_trajectory = None

            # Add particle at click location (only if not clicking on existing particle)
            if event.button == 1 and sim.selected_particle is None:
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

    # Mouse button press/release handlers for right-click trajectory
    def on_mouse_press(event):
        if event.inaxes == ax and event.button == 3:  # Right click
            sim.right_mouse_pressed = True

    def on_mouse_release(event):
        if event.button == 3:  # Right click released
            sim.right_mouse_pressed = False

    # Hover handler to show trajectory prediction on right-click hold
    def on_hover(event):
        if event.inaxes == ax and event.xdata and event.ydata:
            if sim.right_mouse_pressed:
                # Show trajectory prediction
                trajectory = sim.predict_particle_trajectory(event.xdata, event.ydata)

                if trajectory and len(trajectory['x']) > 0:
                    trajectory_plot.set_data(trajectory['x'], trajectory['y'])

                    fate = trajectory.get('fate', 'unknown')
                    fate_colors = {
                        'consumed': 'red',
                        'escaped': 'lime',
                        'orbiting': 'yellow',
                        'out_of_bounds': 'orange'
                    }
                    trajectory_plot.set_color(fate_colors.get(fate, 'white'))
                else:
                    trajectory_plot.set_data([], [])

                fig.canvas.draw_idle()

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
            sim.selected_particle = None
            sim.selected_particle_trajectory = None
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
    fig.canvas.mpl_connect('button_press_event', on_mouse_press)
    fig.canvas.mpl_connect('button_release_event', on_mouse_release)
    fig.canvas.mpl_connect('key_press_event', on_key_press)
    fig.canvas.mpl_connect('scroll_event', on_scroll)
    fig.canvas.mpl_connect('motion_notify_event', on_hover)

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

        # Update gravitational field lines with varying thickness
        field_lines = sim.generate_gravitational_field_lines()
        for i, line in enumerate(field_line_plots):
            if i < len(field_lines):
                line_x, line_y, thickness = field_lines[i]
                line.set_data(line_x, line_y)
                line.set_linewidth(thickness)
                # Thicker lines are more opaque
                line.set_alpha(0.1 + thickness * 0.1)
            else:
                line.set_data([], [])

        # Remove old particle plots
        for plot in particle_plots[:]:
            plot.remove()
        particle_plots.clear()

        for plot in trail_plots[:]:
            plot.remove()
        trail_plots.clear()

        # Get world size multiplier for zoom-proportional particle sizes
        size_multiplier = get_world_size_for_zoom()

        # Draw particles and their trails
        for particle in sim.particles:
            # Draw particle trail (opacity based on trail length/speed)
            if len(particle['trail_x']) > 1:
                trail_line, = ax.plot(particle['trail_x'], particle['trail_y'],
                                      '-', color='orange', alpha=0.6, linewidth=1.5)
                trail_plots.append(trail_line)

            # Draw particle with size scaled by zoom (proportional to black hole)
            base_visual_size = 20 + particle['size'] * 20  # Base visual size
            visual_size = base_visual_size * size_multiplier

            # Highlight selected particle
            if particle == sim.selected_particle:
                particle_plot = ax.scatter([particle['x']], [particle['y']],
                                           s=visual_size, c='lime', marker='o',
                                           edgecolors='yellow', linewidth=2, zorder=5)
            else:
                particle_plot = ax.scatter([particle['x']], [particle['y']],
                                           s=visual_size, c='white', marker='o',
                                           edgecolors='orange', linewidth=1, zorder=5)
            particle_plots.append(particle_plot)

        # Update selected particle trajectory and info
        if sim.selected_particle is not None and sim.selected_particle in sim.particles:
            particle = sim.selected_particle

            # Draw trajectory
            if sim.selected_particle_trajectory and len(sim.selected_particle_trajectory['x']) > 0:
                trajectory_plot.set_data(sim.selected_particle_trajectory['x'],
                                         sim.selected_particle_trajectory['y'])

                fate = sim.selected_particle_trajectory.get('fate', 'unknown')
                fate_colors = {
                    'consumed': 'red',
                    'escaped': 'lime',
                    'orbiting': 'yellow',
                    'out_of_bounds': 'orange'
                }
                trajectory_plot.set_color(fate_colors.get(fate, 'lime'))

            # Show particle info
            speed = np.sqrt(particle['vx'] ** 2 + particle['vy'] ** 2)
            speed_pct = (speed / sim.c) * 100

            dx = particle['x'] - sim.center_x
            dy = particle['y'] - sim.center_y
            r = np.sqrt(dx ** 2 + dy ** 2)

            if r > sim.schwarzschild_radius:
                v_escape = np.sqrt(2 * sim.G * sim.black_hole_mass / r)
                escape_pct = (v_escape / sim.c) * 100
                can_escape = speed >= v_escape * 0.95
                escape_status = "CAN ESCAPE" if can_escape else "TRAPPED"
            else:
                v_escape = sim.c
                escape_pct = 100
                escape_status = "INSIDE EVENT HORIZON"

            r_in_rs = r / sim.schwarzschild_radius

            particle_info = (f"SELECTED PARTICLE\n"
                             f"Mass: {particle['mass']:.4f} | Size: {particle['size']:.2f}\n"
                             f"Speed: {speed:.2f} ({speed_pct:.1f}% c) | Escape v: {v_escape:.2f} ({escape_pct:.1f}% c)\n"
                             f"Distance: {r_in_rs:.1f} Rs | Status: {escape_status}")

            particle_info_text.set_text(particle_info)
        else:
            # Clear trajectory and info if no particle selected
            if not sim.right_mouse_pressed:
                trajectory_plot.set_data([], [])
            particle_info_text.set_text("")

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

        return [disk_img, event_horizon, upper_cap, lower_cap, info_text, time_text, zoom_text, particle_info_text,
                trajectory_plot] + \
            photon_plots + field_line_plots + particle_plots + trail_plots

    # Set up the plot with initial zoom
    update_view()
    ax.set_aspect('equal')

    # Start animation
    anim = FuncAnimation(fig, animate, interval=50, blit=False, cache_frame_data=False)

    # Show instructions
    print("=== Enhanced Interstellar Black Hole Simulation ===")
    print("Controls:")
    print("- Left click: add particles OR select existing particle")
    print("- Right click (hold): show trajectory prediction at cursor")
    print("- Scroll to zoom in/out (particles scale proportionally)")
    print("- Press 1-9 to change time speed")
    print("- Press 0 for normal speed")
    print("- Press 'c' to clear all particles")
    print("- Press 'r' to reset simulation")
    print("\nPhysics:")
    print("- Field lines show gravitational influence (denser = stronger)")
    print("- Selected particle shows its predicted trajectory (perfect simulation)")
    print("- Trajectory updates every 0.1s to reflect mass changes")
    print("- Trajectory color indicates fate (red=consumed, green=escape, yellow=orbit)")
    print("- Escape velocity calculated: v_esc = √(2GM/r)")
    print("\nFeatures:")
    print("- Trail length shows particle speed (longer = faster)")
    print("- Particles have different sizes and masses")
    print("- Particles collide and merge realistically")
    print("- Black hole grows as it consumes particles")
    print("- Particles scale with zoom (appear smaller when zooming out)")
    print("\nWatch as particles spiral into the black hole!")

    plt.tight_layout()
    plt.show()


# Run the visualization
if __name__ == "__main__":
    visualize_interstellar_black_hole()