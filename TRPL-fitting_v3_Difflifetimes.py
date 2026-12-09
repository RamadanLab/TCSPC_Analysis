import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, curve_fit
import math
import pandas as pd
from gooey import Gooey, GooeyParser
import os

#### Old fitting functions, left alone from before ### 

def single_exponential(t, p):
    A1, tau1, C = p
    return A1 * np.exp(-(t / tau1)) + C

def double_exponential(t, p):
    A1, tau1, A2, tau2 = p
    return A1 * np.exp(-t / tau1) + A2 * np.exp(-t / tau2)

def stretched_exponential(t, p):
    A, tau, beta = p
    return A * np.exp(-((t / tau) ** beta))

def calculate_residuals(p, t, data, fit_function, residual_type, offset):
    fit = fit_function(t, p)
    
    # Handle data offset for log/sqrt stability
    data_proc = data if offset == 'no' else data + 0.01
    fit_proc = fit if offset == 'no' else fit + 0.01
    
    # Ensure no negative values for log/sqrt
    if residual_type in ['log', 'sqrt']:
        valid_mask = (data_proc > 0) & (fit_proc > 0)
        # If fit goes negative, return a large penalty or handle gracefully
        if not np.all(valid_mask):
             return np.ones_like(data) * 1e6 

    if residual_type == 'linear':
        return data_proc - fit_proc
    elif residual_type == 'log':
        return np.log10(data_proc) - np.log10(fit_proc)
    elif residual_type == 'sqrt':
        return np.sqrt(data_proc) - np.sqrt(fit_proc)
    else:
        raise ValueError("Unknown residual type")



### Now, we are including the fucntiosn to fit the decay as accurately as possible. This means just having a heap of exponentials added together - you can fit anything with enough exponentials!


def multi_exponential_sum(t, *p):
    """
    Arbitrary sum of exponentials + constant background.
    p structure: [C, A1, tau1, A2, tau2, ... An, taun]
    """
    params = np.array(p)
    C = params[0]
    y = np.full_like(t, C, dtype=float) # this takes the shape of the time axis, t, and fills it with the constant value, C. This is what we'll return (Constant + exp decay 1, + exp decay 2 + ...)
    
    # Iterate in pairs (Amplitude, Lifetime)
    for i in range(1, len(params), 2): # loop over however many expoentials we've chosen - default is 5.
        if i+1 < len(params):
            A = params[i]
            tau = params[i+1]
            y += A * np.exp(-t / tau)
    return y

def calculate_n0(power, rep_rate, spot_diameter, lambda_laser, thickness, alpha=1.0): # Kirchartz include a BD ratio, for beam dump ratio. I think that's to do with how much is absorbed, but not included here since not certain
    """
    Calculates initial carrier density (cm^-3).
    Everything we're taking in is in SI unit. Convert to cm-3 at the end. Alpha is the absorbed fraction, which we're assuming to be 1 given way above Eg.
    """
    hc = 1.98644586e-25 # J*m, taken from Google
    spot_radius = spot_diameter / 2
    spot_area = math.pi * (spot_radius ** 2) # m^2
    
    photon_energy = hc / lambda_laser # J
    
    power_per_pulse = power / rep_rate # J
    power_density_per_pulse = power_per_pulse / spot_area # J/m^2
    photons_per_pulse = power_density_per_pulse / photon_energy # m^-2
    
    # Initial density in m^-3
    n0_m3 = alpha * photons_per_pulse / thickness 
    
    # Convert to cm^-3 and apply beam dump ratio if needed
    n0_cm3 = n0_m3 * 1e-6 #convert to 1/cm3
    return n0_cm3



# okay now we are going to be adapting our old GUI to include the new functions. 


@Gooey(program_name="TCSPC Analysis Tool", advanced=True, default_size=(1000, 800), navigation='Tabbed')
def main():
    parser = GooeyParser(description="Tool for fitting and analyzing TCSPC data.")
    
    # Create Subparsers (Tabs)
    subs = parser.add_subparsers(help='Analysis Modes', dest='command')

    ##############################################################################################################
    ## Standard TCSPC fitting - unchanged from our normal code ## 
    ##############################################################################################################

    std_parser = subs.add_parser('Standard_Fitting', help='Standard Fit')
    
    std_parser.add_argument('data_file', widget='FileChooser', help='Path to the TCSPC data file (.dat/.txt).',gooey_options={'wildcard': '|*.dat'})
    std_parser.add_argument('--background_file', widget='FileChooser', help='Optional background file.', required=False)
    
    std_group = std_parser.add_argument_group("Fit Settings")
    std_group.add_argument('fit_function', choices=['single_exponential', 'double_exponential', 'stretched_exponential'], 
                        default='stretched_exponential', help='Choose the fitting function.')
    std_group.add_argument('residual_type', choices=['linear', 'log', 'sqrt'], default='linear', help='Minimization metric. Sqrt or Log give more emphasis to the end of the decay')
    std_group.add_argument('time_step', type=float, default=0.1, help='Time bin size (ns).')
    std_group.add_argument('--fit_range', nargs=2, type=float, default=[0, 200], help='Start and End time (ns).')
    std_group.add_argument('--offset', choices=['no','yes'], default='no', help='Add small offset to residuals (prevents log(0)).')

    ##############################################################################################################
    ## New tab for the differential lifetime fitting 
    ##############################################################################################################
    diff_parser = subs.add_parser('Differential_Lifetime', help='Diff. Lifetime & QFLS')
    
    #fiud the data files as before
    diff_parser.add_argument('data_file', widget='FileChooser', help='Path to the TCSPC data file.')
    diff_parser.add_argument('--background_file', widget='FileChooser', help='Optional background file.', required=False)

    # Physics Constants Group
    phys_group = diff_parser.add_argument_group("Semiconductor Parameters")
    phys_group.add_argument('--bandgap', type=float, default=1.6, help='Bandgap Energy (eV)')
    phys_group.add_argument('--Nc', type=float, default=2e18, help='Eff. DoS Conduction Band (cm^-3)')
    phys_group.add_argument('--Nv', type=float, default=2e18, help='Eff. DoS Valence Band (cm^-3)')
    phys_group.add_argument('--temp_k', type=float, default=298.0, help='Temperature (K)')

    # Laser/Optics Group (Required for QFLS calc)
    opt_group = diff_parser.add_argument_group(r"Laser \& Sample Parameters (Required for QFLS)")
    opt_group.add_argument('reprate', type=float, default=1.0, help='Laser Repetition Rate (MHz)')
    opt_group.add_argument('laser_wavelength', type=float, default=510, help='Laser Wavelength (nm)')
    opt_group.add_argument('laser_power', type=float, default=10, help='Average Laser Power (uW)')
    opt_group.add_argument('spot_diameter', type=float, default=500, help='Spot Diameter (um)')
    opt_group.add_argument('thickness', type=float, default=500, help='Sample Thickness (nm)')
    
    # Analysis Settings
    set_group = diff_parser.add_argument_group("Analysis Settings")
    set_group.add_argument('--num_exponentials', type=int, default=5, help='Number of exponentials for smoothing fit - necessary for the diff. lifetime')
    set_group.add_argument('--time_step', type=float, default=0.1, help='Time bin size (ns).')
    set_group.add_argument('--fit_range', nargs=2, type=float, default=[0, 1000], help='Fit range (ns).')

    args = parser.parse_args()

    ##############################################################################################################
    ## Load in the data
    ##############################################################################################################
    if args.data_file:
        try:
            # Try loading typical tabulated data as on our normal TCSPC
            data = np.loadtxt(args.data_file, delimiter='\t', skiprows=10, dtype=float, usecols=(0,))
            if args.background_file:
                bg = np.loadtxt(args.background_file, delimiter='\t', skiprows=10, dtype=float, usecols=(0,))
                data -= bg
                # stop any element becoming <0 
                for i, element in enumerate(data):
                    if element < 0:
                        data[i] = 0
                        
                
        except:
            # Fallback for simple csv/txt - shouldn't need this but just in case fitting someone else's data (though not sure how well Gooey handles try: ... except: ...)
            data = np.loadtxt(args.data_file)
    
    # Normalize and Time Axis
    # Find peak
    peak_idx = np.argmax(data)
    intensity = data[peak_idx:]
    
    # Common Time axis creation
    time = np.arange(len(intensity)) * args.time_step
    
    # Slicing based on fit_range
    start_time, end_time = args.fit_range
    mask = (time >= start_time) & (time <= end_time)
    
    time_fit = time[mask]
    intensity_fit = intensity[mask]
    
    # Normalise
    intensity_norm = intensity_fit / np.max(intensity_fit)

    ##############################################################################################################
    ## Standard TCSPC fitting - unchanged from our normal code ## 
    ##############################################################################################################
    if args.command == 'Standard_Fitting':
        
        if args.fit_function == 'single_exponential':
            p0 = [1, 100, 0] # guesses for A, tau, C
            bounds = ([0, 0, 0], [10, np.inf, np.inf]) # limits (lower an upper bounds)
            fit_func = single_exponential
        elif args.fit_function == 'double_exponential':
            p0 = [0.5, 100, 0.5, 500] # A1, tau1, A2, tau2
            bounds = ([0, 0, 0, 0], [np.inf, np.inf, np.inf, np.inf]) # the infinite limits are a lil dodgy I think. Let's come back if needed
            fit_func = double_exponential
        elif args.fit_function == 'stretched_exponential':
            p0 = [1, 100, 0.7] #A, tau, beta
            bounds = ([0, 0, 0], [np.inf, np.inf, 1])
            fit_func = stretched_exponential

        print(f"Fitting {args.fit_function} with {args.residual_type} residuals...")
        
        result = least_squares(calculate_residuals, p0, 
                               args=(time_fit, intensity_norm, fit_func, args.residual_type, args.offset), 
                               bounds=bounds)
        
        params = result.x
        print("Fit Parameters:", params)
        
        # Calculate derived parameters
        lifetime_str = ""
        if args.fit_function == 'stretched_exponential':
            _, tau, beta = params
            lifetime = (tau / beta) * math.gamma(1 / beta)
            print("Avg Lifetime (ns):", lifetime)
            lifetime_str = f"Avg Lifetime: {lifetime:.2f} ns"
        elif args.fit_function == 'single_exponential':
            print("Lifetime (ns):", params[1])
            lifetime_str = f"Lifetime: {params[1]:.2f} ns"

        # Plot the figures
        plt.figure(figsize=(8, 6))
        plt.plot(time_fit, intensity_norm, 'o', markersize=2, alpha=0.3, label='Data')
        plt.plot(time_fit, fit_func(time_fit, params), 'k-', linewidth=2, label='Fit')
        plt.yscale('log')
        plt.xlabel("Time (ns)")
        plt.ylabel("Norm. Intensity")
        plt.title(f"Fit Result: {lifetime_str}")
        plt.legend()
        plt.show()

        if args.fit_function == 'stretched_exponential':
            _, tau, beta = params
            lifetime = (tau / beta) * math.gamma(1 / beta) # already calcualted htat, so could speed it up by not redoing
            print("Lifetime (ns):", lifetime)
            header_params = 'A, tau, beta'
            footer_params = 'Lifetime (ns) = ' + str(lifetime)
        elif args.fit_function == 'single_exponential':
            _, tau, _ = params
            print("Lifetime (ns):", tau)
            header_params = 'A, tau, C'
            footer_params = 'Lifetime (ns) = ' + str(tau)
        elif args.fit_function == 'double_exponential':
            _, tau1, _, tau2 = params
            print("Lifetime-1 (ns):", tau1, 'Lifetime-2 (ns):', tau2)
            header_params = 'A1, tau1, A2, tau2'
            footer_params = ''

        # Save Standard Results (Keep existing format)
        output_dir = os.path.dirname(args.data_file)
        base_name = os.path.basename(args.data_file)[:-4]
        fit_curve = fit_func(time_fit, params)
        np.savetxt(os.path.join(output_dir, f"{args.fit_function}_fit_{base_name}.txt"), 
                   np.column_stack((time_fit, fit_curve)), header="Time(ns), Intensity", delimiter=',')
        np.savetxt(os.path.join(output_dir, f"{args.fit_function}_params_{base_name}.txt"), params, header=header_params, footer=footer_params,  delimiter=',')


    ##############################################################################################################
    ## THis bit is for diff lifetime stuff
    ##############################################################################################################


    elif args.command == 'Differential_Lifetime':
        
        print("Starting Differential Lifetime Analysis...")
        
        # first we need to calculate the intrinsic carrier density - since QFLS = kT*ln(np/n_i^2) ; we'll assume n=p later

        kT = 1.380649e-23 * args.temp_k / 1.60217663e-19   # eV (approx 0.0257 at 298K); could speed up the code by doing k/q and just inputting that
        # Calculate intrinsic carrier density squared (ni^2)
        # ni^2 = Nc * Nv * exp(-Eg / kT)
        ni_sq = args.Nc * args.Nv * np.exp(-args.bandgap / kT)
        
        #Fit with Multi-Exponential to get smooth derivative
        n_exp = args.num_exponentials
        # Initial guess: Offset=0, then n_exp pairs of (Amp=1/n, Tau=variable)
        # This is a robust way to initialize: distribute taus logarithmically across the time range
        taus_guess = np.logspace(np.log10(args.time_step), np.log10(time_fit[-1]), n_exp)
        p0 = [0] # Background
        for t_g in taus_guess:
            p0.extend([1.0/n_exp, t_g]) # the initial amplitude guesses are 1/ the number of exponentioals we're using. And the tau guess are spaced out throughout the whole range. The fitting should deal with that though
            
        bounds_lower = [0] + [0]*(2*n_exp)
        bounds_upper = [np.inf] + [np.inf]*(2*n_exp)
        
        try:
            popt, pcov = curve_fit(multi_exponential_sum, time_fit, intensity_fit, p0=p0, bounds=(bounds_lower,bounds_upper), maxfev=50000) # curve_fit is from scipy. 
        except RuntimeError:
            print("Fit failed to converge. Try changing the fit range or number of exponentials.")
            return

        fit_curve = multi_exponential_sum(time_fit, *popt)
        
        #Calculate Differential Lifetime, tau_diff = -2 * (dt / d(ln(fit)))
        
        # We work in seconds for calculations, ns for display
        t_sec = time_fit * 1e-9
                
        #first, calculate the log
        ln_fit = np.log(fit_curve) # remeber np.log is the natural log - often confused me!

        # we will calculate the derivate using the finite difference method dy/dx = y{i+1} - yi / dx
        
        #difference between points on the time-axis. Note this just the same as the step which is taken as a user input. Changing that will speed itup
        dt = np.diff(t_sec)
        #now difference between points in ln(fit)
        d_ln_fit = np.diff(ln_fit)
        
        # Avoid division by zero
        d_ln_fit[d_ln_fit == 0] = 1e-10 # should never need to do this with a suitable fitting range
        
        # Calculate Tau Diff
        tau_diff = -2 * (dt / d_ln_fit) 




        
        # Next Calculate Carrier Density & QFLS
        # Calculate n0 (Initial carrier density)
        n0 = calculate_n0(args.laser_power*1e-6, args.reprate*1e6, args.spot_diameter*1e-6, 
                          args.laser_wavelength*1e-9, args.thickness*1e-9) # convert reprate from MHz to Hz, laser power from uW to W, spot diameter from um to m, laser wavelength from nm to m, and thickness from nm to m
        
        print(f"Calculated n0: {n0:.2e} cm^-3")

        # n(t) = sqrt(I_norm) * n0; this is becuase PL is prop to n*p, so with n=p, n^2 prop to I so, the sqrt of PL intensity is ~ carrier density. We norm that to the initial carrier density
        # Intensity needs to be normalized to its max for this scaling. We do that from the fitting fucntion so it isn't umping arounf loasd
        fit_norm = fit_curve / np.max(fit_curve) # we already normalised the initial PL intensity here, so this will not do much mos tlikely 
        
        # We align density arrays to the tau_diff size (which is len - 1) # we we're just averaging over adjacent data points
        fit_norm_mid = (fit_norm[:-1] + fit_norm[1:]) / 2 
        
        n_t = np.sqrt(fit_norm_mid) * n0
        
        # QFLS = kT * ln(n^2 / ni^2)
        # Handle cases where n_t might be 0 or ni_sq is effectively 0 - probabt not needed
        qfls = np.zeros_like(n_t)
        valid_n = n_t > 0
        if ni_sq > 0:
            qfls[valid_n] = kT * np.log((n_t[valid_n]**2) / ni_sq)
        

        ##############################################################################################################
        ## This bit is for plotting
        ##############################################################################################################

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        # axes[0].tick_params(right=True)
        # Plot 1: TCSPC Decay (Fit vs Data)
        axes[0].plot(time_fit, intensity_fit, 'kx', markersize=2, alpha=0.5, label='Raw Data') # alpha is transparency 
        axes[0].plot(time_fit, fit_curve, 'r-', linewidth=2, label=f'{n_exp}-Exp Fit')
        axes[0].set_yscale('log')
        axes[0].set_xlabel('Time (ns)')
        axes[0].set_ylabel('Intensity (counts)')
        axes[0].set_title('TRPL Fit')
        axes[0].legend()
        
        # Plot 2: Diff Lifetime vs Time
        # Filter outliers for cleaner plot
        axes[1].plot(time_fit[:-1], tau_diff*1e9, 'b-') 
        axes[1].set_xlabel('Time (ns)')
        axes[1].set_ylabel('Diff. Lifetime (ns)')
        axes[1].set_yscale('log')
        axes[1].set_title('Diff. Lifetime vs Time')
        # axes[1].grid(True, which="both", ls="-")

        # Plot 3: Diff Lifetime vs QFLS
        axes[2].plot(qfls, tau_diff*1e9, 'g-o', markersize=3)
        axes[2].set_xlabel('QFLS (eV)')
        axes[2].set_ylabel('Diff. Lifetime (ns)')
        axes[2].set_yscale('log')
        axes[2].set_title('QFLS-Dependent Lifetime')
        # axes[2].grid(True, which="both", ls="-")
        
        plt.tight_layout()
        plt.show()

        ##############################################################################################################
        ## Save the data
        ##############################################################################################################

        output_dir = os.path.dirname(args.data_file)
        base_name = os.path.basename(args.data_file).split('.')[0]

        # Create a DataFrame for easy saving
        # We need to trim arrays to match length (len-1)
        tau_diff_ns = 1e9 * tau_diff #convert to ns from s
        save_df = pd.DataFrame({
            'Time (ns)': time_fit[:-1],
            'PL Intensity': intensity_fit[:-1],
            'Fit': fit_curve[:-1],
            'Density (cm-3)': n_t,
            'QFLS (eV)': qfls,
            'Diff_Lifetime (ns)': tau_diff_ns
        })
        
        save_path = os.path.join(output_dir, f"DiffLifetime_Analysis_{base_name}.csv")
        save_df.to_csv(save_path, index=False)
        print(f"Analysis saved to: {save_path}")

if __name__ == "__main__":
    main()