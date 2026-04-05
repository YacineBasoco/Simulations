import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

class CoyotePerformanceCalculator:
    def __init__(self, root):
        self.root = root
        self.root.title("Ford Coyote V8 Performance Calculator")
        self.root.geometry("1400x900")
        self.root.configure(bg='#1f2937')

        # Ford Coyote V8 4th Gen specifications (based on real dyno data)
        self.engine_specs = {
            'max_hp': 486,           # HP at crank
            'max_torque_lbft': 418,  # lb-ft at crank
            'max_torque_rpm': 4900,  # RPM where max torque occurs
            'max_hp_rpm': 7250,      # RPM where max HP occurs
            'redline_rpm': 7500,     # Engine redline
            'idle_rpm': 800          # Idle RPM
        }

        # Mustang GT 6-speed manual transmission gear ratios (realistic)
        self.gear_ratios = {
            1: 4.24,
            2: 2.54,
            3: 1.67,
            4: 1.24,
            5: 1.00,
            6: 0.69
        }

        # Fixed environmental parameters (average conditions)
        self.fixed_params = {
            'rho': 1.225,              # air density at sea level, 20°C (kg/m³)
            'temperature': 20.0,       # air temperature (°C)
            'altitude': 0.0,           # sea level (m)
            'humidity': 50.0,          # relative humidity (%)
            'wind_speed': 0.0,         # no wind (km/h)
            'engine_temp': 90.0,       # normal operating temperature (°C)
        }

        # Controllable vehicle parameters
        self.params = {
            # Aerodynamics (can be modified with body kits, spoilers, etc.)
            'Cd': tk.DoubleVar(value=0.32),            # drag coefficient
            'Cl': tk.DoubleVar(value=0.15),            # lift coefficient (downforce)
            'A': tk.DoubleVar(value=2.24),             # frontal area m²

            # Vehicle specs (can be modified)
            'mass': tk.DoubleVar(value=1760),          # mass kg
            'wheel_diameter': tk.DoubleVar(value=0.67), # wheel diameter in meters
            'final_drive': tk.DoubleVar(value=3.31),   # final drive ratio
            'drivetrain_eff': tk.DoubleVar(value=0.84), # drivetrain efficiency
            'rolling_coeff': tk.DoubleVar(value=0.015), # rolling resistance coefficient
            'gradient': tk.DoubleVar(value=0.0),       # road gradient (can choose roads)

            # Advanced aerodynamic parameters (tunable)
            'Cf': tk.DoubleVar(value=0.004),           # skin friction coefficient
            'wetted_area': tk.DoubleVar(value=18.5),   # total wetted surface area (m²)
            'pressure_coeff': tk.DoubleVar(value=0.8), # pressure coefficient (Cp)
            'base_pressure_coeff': tk.DoubleVar(value=-0.3), # base pressure coefficient
            'base_area': tk.DoubleVar(value=1.8),      # vehicle base area (m²)
            'ground_clearance': tk.DoubleVar(value=0.14), # ground clearance (m)
            'undertray_effect': tk.DoubleVar(value=0.05),  # undertray coefficient
            'cooling_drag_factor': tk.DoubleVar(value=0.02), # cooling drag factor

            # Mechanical parameters (can be modified)
            'tire_deformation': tk.DoubleVar(value=0.008), # tire deformation factor
            'bearing_friction': tk.DoubleVar(value=0.002), # bearing friction coefficient
            'brake_drag': tk.DoubleVar(value=0.001),   # residual brake drag
        }

        # Define realistic ranges for controllable parameters
        self.param_ranges = {
            # Aerodynamics
            'Cd': (0.25, 0.45), 'Cl': (0.05, 0.4), 'A': (1.8, 3.0),

            # Vehicle specs
            'mass': (1200, 2500), 'wheel_diameter': (0.55, 0.75),
            'final_drive': (2.5, 4.5), 'drivetrain_eff': (0.75, 0.95),
            'rolling_coeff': (0.008, 0.025), 'gradient': (-0.1, 0.1),

            # Advanced aerodynamics
            'Cf': (0.002, 0.008), 'wetted_area': (15.0, 25.0),
            'pressure_coeff': (0.5, 1.2), 'base_pressure_coeff': (-0.6, 0.0),
            'base_area': (1.2, 2.5), 'ground_clearance': (0.08, 0.25),
            'undertray_effect': (0.0, 0.15), 'cooling_drag_factor': (0.01, 0.05),

            # Mechanical
            'tire_deformation': (0.005, 0.015), 'bearing_friction': (0.001, 0.005),
            'brake_drag': (0.0, 0.003),
        }

        self.setup_ui()
        self.update_calculations()

    def setup_ui(self):
        # Main frame
        main_frame = tk.Frame(self.root, bg='#1f2937')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Title
        title_label = tk.Label(main_frame, text="Ford Coyote 5.0L V8 Performance Calculator",
                              font=('Arial', 18, 'bold'), fg='white', bg='#1f2937')
        title_label.pack(pady=(0, 10))

        # Engine specs display
        engine_frame = tk.Frame(main_frame, bg='#374151', relief=tk.RAISED, bd=2)
        engine_frame.pack(fill=tk.X, pady=(0, 10))

        engine_title = tk.Label(engine_frame, text="Ford's 4th Gen 5.0L Coyote V8 Specifications",
                               font=('Arial', 12, 'bold'), fg='#f59e0b', bg='#374151')
        engine_title.pack(pady=(6, 3))

        specs_text = f"Max Power: {self.engine_specs['max_hp']} HP @ {self.engine_specs['max_hp_rpm']} RPM  |  Max Torque: {self.engine_specs['max_torque_lbft']} lb-ft @ {self.engine_specs['max_torque_rpm']} RPM"
        specs_label = tk.Label(engine_frame, text=specs_text, font=('Arial', 10),
                              fg='white', bg='#374151')
        specs_label.pack(pady=(0, 6))

        # Create notebook for parameter categories
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.X, pady=(0, 10))

        # Configure notebook style
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TNotebook', background='#374151', borderwidth=0)
        style.configure('TNotebook.Tab', background='#4b5563', foreground='white',
                       padding=[12, 8], fontsize=10)

        self.create_parameter_tabs(notebook)

        # Info panel frame
        info_frame = tk.Frame(main_frame, bg='#1f2937')
        info_frame.pack(fill=tk.X, pady=(0, 10))
        self.create_info_panel(info_frame)

        # Charts frame - side by side
        charts_frame = tk.Frame(main_frame, bg='#1f2937')
        charts_frame.pack(fill=tk.BOTH, expand=True)

        # Create three charts
        left_chart_frame = tk.Frame(charts_frame, bg='#374151', relief=tk.RAISED, bd=2)
        left_chart_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        middle_chart_frame = tk.Frame(charts_frame, bg='#374151', relief=tk.RAISED, bd=2)
        middle_chart_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2.5)

        right_chart_frame = tk.Frame(charts_frame, bg='#374151', relief=tk.RAISED, bd=2)
        right_chart_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))

        self.create_force_chart(left_chart_frame)
        self.create_aerodynamic_chart(middle_chart_frame)
        self.create_power_chart(right_chart_frame)

    def create_parameter_tabs(self, notebook):
        # Vehicle Configuration Tab
        vehicle_frame = tk.Frame(notebook, bg='#374151')
        notebook.add(vehicle_frame, text='Vehicle Configuration')

        vehicle_params = [
            ('Vehicle Mass', 'mass', 'kg'),
            ('Final Drive Ratio', 'final_drive', 'ratio'),
            ('Drivetrain Efficiency', 'drivetrain_eff', 'decimal'),
            ('Rolling Resistance', 'rolling_coeff', 'Crr'),
            ('Road Gradient', 'gradient', 'decimal'),
            ('Wheel Diameter', 'wheel_diameter', 'm'),
        ]

        self.create_parameter_grid(vehicle_frame, vehicle_params, 3)

        # Aerodynamics Tab
        aero_frame = tk.Frame(notebook, bg='#374151')
        notebook.add(aero_frame, text='Aerodynamics')

        aero_params = [
            ('Drag Coefficient (Cd)', 'Cd', 'dimensionless'),
            ('Downforce Coeff. (Cl)', 'Cl', 'dimensionless'),
            ('Frontal Area (A)', 'A', 'm²'),
            ('Skin Friction Coeff. (Cf)', 'Cf', 'dimensionless'),
            ('Wetted Surface Area', 'wetted_area', 'm²'),
            ('Pressure Coefficient', 'pressure_coeff', 'Cp'),
            ('Base Pressure Coeff.', 'base_pressure_coeff', 'Cp_base'),
            ('Base Area', 'base_area', 'm²'),
            ('Ground Clearance', 'ground_clearance', 'm'),
            ('Undertray Effect', 'undertray_effect', 'coefficient'),
            ('Cooling Drag Factor', 'cooling_drag_factor', 'factor'),
        ]

        self.create_parameter_grid(aero_frame, aero_params, 4)

        # Mechanical Tab
        mech_frame = tk.Frame(notebook, bg='#374151')
        notebook.add(mech_frame, text='Mechanical')

        mech_params = [
            ('Tire Deformation', 'tire_deformation', 'factor'),
            ('Bearing Friction', 'bearing_friction', 'coefficient'),
            ('Brake Drag', 'brake_drag', 'coefficient'),
        ]

        self.create_parameter_grid(mech_frame, mech_params, 3)

    def create_parameter_grid(self, parent, params, cols):
        for i in range(cols):
            parent.grid_columnconfigure(i, weight=1)

        row = 0
        col = 0
        for label_text, param_key, unit in params:
            frame = tk.Frame(parent, bg='#374151')
            frame.grid(row=row, column=col, padx=6, pady=8, sticky='ew')

            # Label
            label = tk.Label(frame, text=label_text, font=('Arial', 8, 'bold'),
                           fg='white', bg='#374151', wraplength=80)
            label.pack(anchor='w')

            # Entry
            entry = tk.Entry(frame, textvariable=self.params[param_key],
                           font=('Arial', 9), width=8, bg='#4b5563', fg='white',
                           insertbackground='white')
            entry.pack(fill=tk.X, pady=(3, 2))
            entry.bind('<KeyRelease>', self.on_input_change)

            # Unit and range label
            min_val, max_val = self.param_ranges[param_key]
            range_text = f"{unit}\n({min_val}-{max_val})"
            unit_label = tk.Label(frame, text=range_text, font=('Arial', 6),
                                fg='#9ca3af', bg='#374151')
            unit_label.pack(anchor='w')

            col += 1
            if col >= cols:
                col = 0
                row += 1

    def create_info_panel(self, parent):
        info_boxes = tk.Frame(parent, bg='#1f2937')
        info_boxes.pack(fill=tk.X)

        # Create info boxes with metrics
        boxes_data = [
            ("Weight", "weight_value", "#10b981"),
            ("Top Speed", "max_speed_value", "#ef4444"),
            ("Wheel Power", "wheel_power_value", "#f59e0b"),
            ("Max Downforce", "downforce_value", "#3b82f6"),
            ("Skin Friction Drag", "skin_friction_value", "#8b5cf6"),
            ("Pressure Drag", "pressure_drag_value", "#06b6d4"),
        ]

        self.info_values = {}
        for i, (title, var_name, color) in enumerate(boxes_data):
            frame = tk.Frame(info_boxes, bg='#374151', relief=tk.RAISED, bd=2)
            frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2 if i > 0 else (0, 2))

            title_label = tk.Label(frame, text=title, font=('Arial', 9, 'bold'),
                                 fg=color, bg='#374151')
            title_label.pack(pady=(6, 2))

            value_label = tk.Label(frame, font=('Arial', 11, 'bold'),
                                 fg='white', bg='#374151')
            value_label.pack(pady=(0, 6))

            self.info_values[var_name] = value_label

            # Add gear info for top speed
            if var_name == "max_speed_value":
                gear_label = tk.Label(frame, font=('Arial', 7),
                                    fg='#9ca3af', bg='#374151')
                gear_label.pack(pady=(0, 6))
                self.info_values["max_speed_gear"] = gear_label

    def create_force_chart(self, parent):
        chart_title = tk.Label(parent, text="Total Force Analysis",
                              font=('Arial', 11, 'bold'), fg='white', bg='#374151')
        chart_title.pack(pady=(6, 0))

        plt.style.use('dark_background')
        self.fig1, self.ax1 = plt.subplots(figsize=(5, 3.5), facecolor='#374151')
        self.ax1.set_facecolor('#1f2937')

        self.canvas1 = FigureCanvasTkAgg(self.fig1, parent)
        self.canvas1.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

    def create_aerodynamic_chart(self, parent):
        chart_title = tk.Label(parent, text="Aerodynamic Force Breakdown",
                              font=('Arial', 11, 'bold'), fg='white', bg='#374151')
        chart_title.pack(pady=(6, 0))

        self.fig2, self.ax2 = plt.subplots(figsize=(5, 3.5), facecolor='#374151')
        self.ax2.set_facecolor('#1f2937')

        self.canvas2 = FigureCanvasTkAgg(self.fig2, parent)
        self.canvas2.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

    def create_power_chart(self, parent):
        chart_title = tk.Label(parent, text="Engine Power & Torque Curves",
                              font=('Arial', 11, 'bold'), fg='white', bg='#374151')
        chart_title.pack(pady=(6, 0))

        self.fig3, self.ax3 = plt.subplots(figsize=(5, 3.5), facecolor='#374151')
        self.ax3.set_facecolor('#1f2937')
        self.ax3_hp = self.ax3.twinx()

        self.canvas3 = FigureCanvasTkAgg(self.fig3, parent)
        self.canvas3.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

    def calculate_skin_friction_drag(self, speed_ms):
        """Calculate skin friction drag based on wetted surface area"""
        rho = self.fixed_params['rho']
        Cf = self.params['Cf'].get()
        wetted_area = self.params['wetted_area'].get()

        # Reynolds number effect on skin friction (simplified)
        reynolds_factor = 1.0 + 0.1 * np.log10(max(speed_ms * 10, 1))
        effective_Cf = Cf * reynolds_factor

        # Temperature effect on viscosity (fixed at 20°C)
        temp_factor = 1.0

        return 0.5 * rho * speed_ms**2 * effective_Cf * wetted_area

    def calculate_pressure_drag(self, speed_ms):
        """Calculate form/pressure drag including base pressure effects"""
        rho = self.fixed_params['rho']

        # Form drag from pressure coefficient
        A = self.params['A'].get()
        pressure_coeff = self.params['pressure_coeff'].get()
        form_drag = 0.5 * rho * speed_ms**2 * pressure_coeff * A

        # Base pressure drag
        base_pressure_coeff = self.params['base_pressure_coeff'].get()
        base_area = self.params['base_area'].get()
        base_drag = 0.5 * rho * speed_ms**2 * abs(base_pressure_coeff) * base_area

        return form_drag + base_drag

    def calculate_induced_drag(self, speed_ms):
        """Calculate induced drag from downforce generation"""
        rho = self.fixed_params['rho']
        Cl = self.params['Cl'].get()
        A = self.params['A'].get()

        # Simplified induced drag calculation
        # Assumes aspect ratio of approximately 1.5 for car
        aspect_ratio = 1.5
        efficiency_factor = 0.8  # Oswald efficiency factor

        induced_drag_coeff = (Cl**2) / (np.pi * aspect_ratio * efficiency_factor)
        return 0.5 * rho * speed_ms**2 * induced_drag_coeff * A

    def calculate_cooling_drag(self, speed_ms):
        """Calculate cooling system drag"""
        rho = self.fixed_params['rho']
        cooling_factor = self.params['cooling_drag_factor'].get()
        A = self.params['A'].get()

        # Temperature-dependent cooling requirement (fixed at normal operating temp)
        temp_factor = 1.0

        return 0.5 * rho * speed_ms**2 * cooling_factor * temp_factor * A

    def calculate_ground_effect(self, speed_ms):
        """Calculate ground effect and undertray contributions"""
        rho = self.fixed_params['rho']
        ground_clearance = self.params['ground_clearance'].get()
        undertray_effect = self.params['undertray_effect'].get()
        A = self.params['A'].get()

        # Ground effect becomes more significant at higher speeds and lower ride heights
        ground_factor = 1.0 / (1.0 + ground_clearance * 5)
        speed_factor = (speed_ms / 50) ** 1.5

        # Can be negative (additional downforce) or positive (additional drag)
        return 0.5 * rho * speed_ms**2 * undertray_effect * ground_factor * speed_factor * A

    def calculate_resistance_forces(self, speed_kmh):
        """Calculate resistance forces with controllable parameters only"""
        speed_ms = speed_kmh / 3.6
        rho = self.fixed_params['rho']

        # Mass and basic parameters
        mass = self.params['mass'].get()
        weight = mass * 9.81
        gradient = self.params['gradient'].get()

        # Aerodynamic forces
        skin_friction_drag = self.calculate_skin_friction_drag(speed_ms)
        pressure_drag = self.calculate_pressure_drag(speed_ms)
        induced_drag = self.calculate_induced_drag(speed_ms)
        cooling_drag = self.calculate_cooling_drag(speed_ms)
        ground_effect = self.calculate_ground_effect(speed_ms)

        # Total aerodynamic drag
        total_aero_drag = skin_friction_drag + pressure_drag + induced_drag + cooling_drag + abs(ground_effect)

        # Downforce calculation
        Cl = self.params['Cl'].get()
        A = self.params['A'].get()
        base_downforce = 0.5 * rho * speed_ms**2 * Cl * A
        ground_effect_downforce = max(0, -ground_effect)  # Only if ground effect adds downforce
        total_downforce = base_downforce + ground_effect_downforce

        # Rolling resistance
        rolling_coeff = self.params['rolling_coeff'].get()
        tire_deformation = self.params['tire_deformation'].get()

        # Speed-dependent rolling resistance
        speed_dependent_rolling = rolling_coeff * (1 + tire_deformation * (speed_ms / 30)**2)
        normal_force = weight + total_downforce
        rolling_resistance = speed_dependent_rolling * normal_force

        # Mechanical losses
        bearing_friction = self.params['bearing_friction'].get()
        brake_drag = self.params['brake_drag'].get()
        mechanical_losses = weight * (bearing_friction + brake_drag)

        # Gradient resistance
        gradient_resistance = weight * gradient

        # Total resistance
        total_resistance = total_aero_drag + rolling_resistance + mechanical_losses + gradient_resistance

        return {
            'skin_friction': skin_friction_drag,
            'pressure_drag': pressure_drag,
            'induced_drag': induced_drag,
            'cooling_drag': cooling_drag,
            'ground_effect': ground_effect,
            'total_aero': total_aero_drag,
            'rolling': rolling_resistance,
            'mechanical': mechanical_losses,
            'gradient': gradient_resistance,
            'downforce': total_downforce,
            'total': total_resistance
        }

    def calculate_engine_torque(self, rpm):
        """Calculate realistic engine torque based on Coyote V8 characteristics"""
        if rpm < self.engine_specs['idle_rpm'] or rpm > self.engine_specs['redline_rpm']:
            return 0

        max_torque = self.engine_specs['max_torque_lbft']
        max_torque_rpm = self.engine_specs['max_torque_rpm']
        redline = self.engine_specs['redline_rpm']
        idle_rpm = self.engine_specs['idle_rpm']

        if rpm <= 2000:
            torque_factor = 0.7 + 0.15 * (rpm - idle_rpm) / (2000 - idle_rpm)
        elif rpm <= max_torque_rpm:
            torque_factor = 0.85 + 0.15 * (rpm - 2000) / (max_torque_rpm - 2000)
        else:
            decay_factor = (rpm - max_torque_rpm) / (redline - max_torque_rpm)
            torque_factor = 1.0 - 0.25 * decay_factor ** 0.7

        return max_torque * max(torque_factor, 0.1)

    def rpm_to_speed_in_gear(self, rpm, gear):
        """Convert engine RPM to vehicle speed in specific gear"""
        if rpm <= 0 or gear not in self.gear_ratios:
            return 0

        wheel_diameter = self.params['wheel_diameter'].get()
        final_drive = self.params['final_drive'].get()
        gear_ratio = self.gear_ratios[gear]

        wheel_rpm = rpm / (final_drive * gear_ratio)
        wheel_circumference = np.pi * wheel_diameter
        speed_ms = (wheel_rpm * wheel_circumference) / 60
        return speed_ms * 3.6

    def speed_to_rpm_in_gear(self, speed_kmh, gear):
        """Convert vehicle speed to engine RPM in specific gear"""
        if speed_kmh <= 0 or gear not in self.gear_ratios:
            return 0

        speed_ms = speed_kmh / 3.6
        wheel_diameter = self.params['wheel_diameter'].get()
        final_drive = self.params['final_drive'].get()
        gear_ratio = self.gear_ratios[gear]

        wheel_circumference = np.pi * wheel_diameter
        wheel_rpm = (speed_ms * 60) / wheel_circumference
        engine_rpm = wheel_rpm * final_drive * gear_ratio

        return engine_rpm

    def calculate_max_speed(self):
        """Calculate theoretical maximum speed"""
        drivetrain_eff = self.params['drivetrain_eff'].get()

        crank_hp = self.engine_specs['max_hp']
        wheel_power_hp = crank_hp * drivetrain_eff
        wheel_power_watts = wheel_power_hp * 745.7

        max_speed = 0
        best_gear = 6

        for gear in [5, 6]:
            for speed in range(100, 400, 1):
                forces = self.calculate_resistance_forces(speed)
                power_required = forces['total'] * (speed / 3.6)

                if power_required <= wheel_power_watts:
                    rpm = self.speed_to_rpm_in_gear(speed, gear)
                    if rpm <= self.engine_specs['redline_rpm']:
                        if speed > max_speed:
                            max_speed = speed
                            best_gear = gear
                else:
                    break

        return max_speed, best_gear, wheel_power_hp

    def on_input_change(self, event=None):
        """Called when any input changes with validation"""
        for param_key, var in self.params.items():
            try:
                value = var.get()
                min_val, max_val = self.param_ranges[param_key]
                if value < min_val:
                    var.set(min_val)
                elif value > max_val:
                    var.set(max_val)
            except tk.TclError:
                continue

        self.root.after(50, self.update_calculations)

    def update_calculations(self):
        """Update all calculations and displays"""
        try:
            mass = self.params['mass'].get()
            weight = mass * 9.81

            max_speed_kmh, top_gear, wheel_power_hp = self.calculate_max_speed()

            speeds = np.linspace(0, min(max_speed_kmh + 50, 400), 200)

            # Calculate all forces
            all_forces = []
            for speed in speeds:
                forces = self.calculate_resistance_forces(speed)
                all_forces.append(forces)

            # Extract force components
            skin_friction_forces = [f['skin_friction'] for f in all_forces]
            pressure_drag_forces = [f['pressure_drag'] for f in all_forces]
            induced_drag_forces = [f['induced_drag'] for f in all_forces]
            cooling_drag_forces = [f['cooling_drag'] for f in all_forces]
            total_aero_forces = [f['total_aero'] for f in all_forces]
            rolling_forces = [f['rolling'] for f in all_forces]
            mechanical_forces = [f['mechanical'] for f in all_forces]
            gradient_forces = [f['gradient'] for f in all_forces]
            total_forces = [f['total'] for f in all_forces]
            downforces = [f['downforce'] for f in all_forces]

            # Calculate peak values for display
            max_downforce = max(downforces) if downforces else 0
            max_skin_friction = max(skin_friction_forces) if skin_friction_forces else 0
            max_pressure_drag = max(pressure_drag_forces) if pressure_drag_forces else 0

            # Update displays
            self.update_info_panel(weight, max_speed_kmh, top_gear, wheel_power_hp,
                                 max_downforce, max_skin_friction, max_pressure_drag)

            self.update_force_chart(speeds, total_aero_forces, rolling_forces,
                                  mechanical_forces, gradient_forces, total_forces)

            self.update_aerodynamic_chart(speeds, skin_friction_forces, pressure_drag_forces,
                                        induced_drag_forces, cooling_drag_forces)

            self.update_power_chart()

        except (tk.TclError, ValueError, ZeroDivisionError):
            pass

    def update_info_panel(self, weight, max_speed, top_gear, wheel_power,
                         max_downforce, max_skin_friction, max_pressure_drag):
        """Update the info panel values"""
        self.info_values['weight_value'].config(text=f"{weight:.0f} N")
        self.info_values['max_speed_value'].config(text=f"{max_speed:.0f} km/h")
        self.info_values['max_speed_gear'].config(text=f"(in {top_gear}th gear)")
        self.info_values['wheel_power_value'].config(text=f"{wheel_power:.0f} HP")
        self.info_values['downforce_value'].config(text=f"{max_downforce:.0f} N")
        self.info_values['skin_friction_value'].config(text=f"{max_skin_friction:.0f} N")
        self.info_values['pressure_drag_value'].config(text=f"{max_pressure_drag:.0f} N")

    def update_force_chart(self, speeds, total_aero_forces, rolling_forces,
                          mechanical_forces, gradient_forces, total_forces):
        """Update the total force analysis chart"""
        self.ax1.clear()

        self.ax1.plot(speeds, total_aero_forces, color='#ef4444', linewidth=2,
                     label='Total Aerodynamic')
        self.ax1.plot(speeds, rolling_forces, color='#10b981', linewidth=2,
                     label='Rolling Resistance')

        if max(mechanical_forces) > 10:
            self.ax1.plot(speeds, mechanical_forces, color='#8b5cf6', linewidth=2,
                         label='Mechanical Losses')

        if max(abs(f) for f in gradient_forces) > 10:
            self.ax1.plot(speeds, gradient_forces, color='#06b6d4', linewidth=2,
                         label='Gradient Resistance')

        self.ax1.plot(speeds, total_forces, color='#f59e0b', linewidth=3,
                     linestyle='--', label='Total Resistance')

        self.ax1.set_xlabel('Speed (km/h)', fontsize=9, color='white')
        self.ax1.set_ylabel('Force (N)', fontsize=9, color='white')
        self.ax1.grid(True, alpha=0.3, color='white')
        self.ax1.legend(loc='upper left', facecolor='#374151', edgecolor='white', fontsize=8)

        self.ax1.tick_params(colors='white', labelsize=7)
        for spine in self.ax1.spines.values():
            spine.set_color('white')

        self.canvas1.draw()

    def update_aerodynamic_chart(self, speeds, skin_friction, pressure_drag,
                                induced_drag, cooling_drag):
        """Update the aerodynamic force breakdown chart"""
        self.ax2.clear()

        self.ax2.plot(speeds, skin_friction, color='#ef4444', linewidth=2,
                     label='Skin Friction')
        self.ax2.plot(speeds, pressure_drag, color='#10b981', linewidth=2,
                     label='Pressure/Form Drag')
        self.ax2.plot(speeds, induced_drag, color='#3b82f6', linewidth=2,
                     label='Induced Drag')
        self.ax2.plot(speeds, cooling_drag, color='#f59e0b', linewidth=2,
                     label='Cooling Drag')

        # Calculate and plot total aerodynamic drag
        total_aero = [sf + pd + id + cd for sf, pd, id, cd in
                     zip(skin_friction, pressure_drag, induced_drag, cooling_drag)]
        self.ax2.plot(speeds, total_aero, color='#8b5cf6', linewidth=3,
                     linestyle='--', label='Total Aero Drag')

        self.ax2.set_xlabel('Speed (km/h)', fontsize=9, color='white')
        self.ax2.set_ylabel('Aerodynamic Force (N)', fontsize=9, color='white')
        self.ax2.grid(True, alpha=0.3, color='white')
        self.ax2.legend(loc='upper left', facecolor='#374151', edgecolor='white', fontsize=8)

        self.ax2.tick_params(colors='white', labelsize=7)
        for spine in self.ax2.spines.values():
            spine.set_color('white')

        self.canvas2.draw()

    def update_power_chart(self):
        """Update the engine power and torque curves"""
        self.ax3.clear()
        self.ax3_hp.clear()

        rpm_range = np.linspace(self.engine_specs['idle_rpm'],
                               self.engine_specs['redline_rpm'], 200)

        torque_values = [self.calculate_engine_torque(rpm) for rpm in rpm_range]
        hp_values = [(torque * rpm / 5252) for torque, rpm in zip(torque_values, rpm_range)]

        # Plot torque curve
        line1 = self.ax3.plot(rpm_range, torque_values, color='#f59e0b',
                             linewidth=2, label='Torque (lb-ft)')

        # Plot horsepower curve on secondary axis
        line2 = self.ax3_hp.plot(rpm_range, hp_values, color='#ef4444',
                                linewidth=2, label='Horsepower')

        # Mark peak points
        max_torque_idx = np.argmax(torque_values)
        max_hp_idx = np.argmax(hp_values)

        self.ax3.plot(rpm_range[max_torque_idx], torque_values[max_torque_idx],
                     'o', color='#f59e0b', markersize=6, markeredgecolor='white')
        self.ax3_hp.plot(rpm_range[max_hp_idx], hp_values[max_hp_idx],
                        'o', color='#ef4444', markersize=6, markeredgecolor='white')

        # Add peak value annotations
        self.ax3.annotate(f'{torque_values[max_torque_idx]:.0f} lb-ft\n@{rpm_range[max_torque_idx]:.0f} RPM',
                         xy=(rpm_range[max_torque_idx], torque_values[max_torque_idx]),
                         xytext=(10, 15), textcoords='offset points',
                         fontsize=7, color='#f59e0b',
                         bbox=dict(boxstyle='round,pad=0.3', facecolor='#374151',
                                  edgecolor='#f59e0b'))

        # Labels and styling
        self.ax3.set_xlabel('Engine RPM', fontsize=9, color='white')
        self.ax3.set_ylabel('Torque (lb-ft)', fontsize=9, color='#f59e0b')
        self.ax3_hp.set_ylabel('Horsepower', fontsize=9, color='#ef4444')

        self.ax3.tick_params(colors='white', labelsize=7)
        self.ax3_hp.tick_params(colors='white', labelsize=7)
        self.ax3.tick_params(axis='y', labelcolor='#f59e0b')
        self.ax3_hp.tick_params(axis='y', labelcolor='#ef4444')

        # Grid and legend
        self.ax3.grid(True, alpha=0.3, color='white')

        # Combined legend
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        self.ax3.legend(lines, labels, loc='center right', facecolor='#374151',
                       edgecolor='white', fontsize=8)

        # Style spines
        for spine in self.ax3.spines.values():
            spine.set_color('white')
        for spine in self.ax3_hp.spines.values():
            spine.set_color('white')

        self.canvas3.draw()

def main():
    root = tk.Tk()
    app = CoyotePerformanceCalculator(root)
    root.mainloop()

if __name__ == "__main__":
    main()