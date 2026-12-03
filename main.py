'''
main.py


'''
import functions
import classes
import ic
import plot

import numpy as np
import matplotlib.pyplot as plt
import copy

import csv

def run_dynamic_simulation(
    x,
    y,
    sheet_strength_init,
    atwood_number,
    rt_accel,
    final_time,
    dt,
    wavenumber,
    delta,
    save_rate
    ):
    '''
    run_dynamic_simulation

    Simulates the vortex sheet roll-up governed by the Birkhoff-Rott equation,
    coupled with the vortex sheet strength evolution.
    Args:
        
    Returns:
        Instance of the VortexSheet class
    '''
    N = np.size(x)
    velocity_prev1 = np.full(N, np.nan, dtype=np.complex128)
    velocity_prev2 = np.full(N, np.nan, dtype=np.complex128)
    dt_prev1 = 0
    dt_prev2 = 0

    vs = classes.VortexSheet(
        x,
        y,
        np.full(N, np.nan),
        np.full(N, np.nan),
        sheet_strength_init
    )
    vs.sheet_str_accel = np.zeros(np.size(vs.z))
    vs.sheet_str_advect = np.zeros(np.size(vs.z))
    vs.sheet_str_stretch = np.zeros(np.size(vs.z))

    wavelength = 2*np.pi/wavenumber

    sim_history = []
    time_history = []

    time = 0
    sim_step = 0
    while(time < final_time):
        # Save for animation if applicable
        if(save_rate > 0):
            if(sim_step % save_rate == 0 and sim_step != 0):
                print(f"\n")
                print(f"A = {atwood_number}")
                print(f"Saved at SIM STEP {sim_step} @ t={time}")
                vs.circulation = np.sum(dGamma)
                print(f"Total Circulation = {vs.circulation}")
                print(f"Sheet size = {N} points")
                print(f"Timestep = {dt}")

                sim_history.append(copy.deepcopy(vs)) # NOTE this is fairly expensive and should be changed to only save data when wanted
                time_history.append(time)
        

        num_insert = 1
        while(num_insert > 0):
            num_insert,vs.z,vs.alpha,vs.sheet_strength,velocity_prev1,velocity_prev2,vs.sheet_str_accel,vs.sheet_str_advect,vs.sheet_str_stretch = functions.point_insertion(
                vs.z,
                vs.alpha,
                vs.sheet_strength,
                velocity_prev1,
                velocity_prev2,
                vs.sheet_str_accel,
                vs.sheet_str_advect,
                vs.sheet_str_stretch,
                wavelength,
                0.25*delta
            )
        N = np.size(vs.z)

        # Compute immediately available quantities at time t:
        # ds, d\Gamma, \hat{T}, U, dU/ds
        ds = functions.compute_ds(
            vs.z,
            wavelength
        )
        dGamma = vs.sheet_strength * ds
        vs.tangent_vector = functions.compute_tangent_vector(
            vs.z,
            ds,
            wavelength
        )
        vs.dzdt = functions.compute_sheet_velocity(
            vs.z,
            dGamma,
            wavenumber,
            delta
        )
        dUds = functions.compute_dUds(
            vs.dzdt,
            ds
        )

        # Compute the CFL number and choose dt based on that
        # If CFL is small, increase dt slightly;
        # If CFL is large, cut dt in half;
        # Then: take min value between dt and the time to the end of sim as dt

        CFL = 0.5*dt*np.max(np.abs(atwood_number*vs.sheet_strength)/ds)
        if(CFL < 0.05 and atwood_number != 0):
            dt = 1.25 * dt
        elif(CFL > 0.3):
            while(CFL > 0.3):
                dt = 0.5 * dt # NOTE this should be refined to repeatedly half dt until CFL is met.
                CFL = 0.5*dt*np.max(np.abs(atwood_number*vs.sheet_strength)/ds)
        if(dt < 1e-10): # if timestep too small, abort sim here
            return(sim_history, time_history)
        dt = np.minimum(dt, final_time-time)

        # Compute dU/dt
        # If we are on the 2nd or greater sim step, use BDF2
        # If we are on the 1st sim step, use BDF1
        # If we are on the 0th (initial) step, use analytical expression (later)
        if(sim_step >= 2):
            r = dt_prev1/dt_prev2
            c1 = (1+2*r)/(1+r)
            c2 = (1+r)
            c3 = (r*r)/(1+r)
            dUdt = (c1 * vs.dzdt - c2 * velocity_prev1 + c3 * velocity_prev2)/dt_prev1
        elif(sim_step == 1):
            dUdt = (vs.dzdt - velocity_prev1)/dt_prev1

        # Compute numerical flux dFds
        dFds = functions.compute_dFds(
            vs.sheet_strength,
            ds,
            atwood_number
        )

        # Compute the sheet strength derivative, d\gamma/dt

        term2 = -dFds
        term3 = -vs.sheet_strength * functions.complex_dot(dUds, vs.tangent_vector)
        
        if(sim_step != 0):
            term1 = -2 * atwood_number * (
                functions.complex_dot(dUdt, vs.tangent_vector)
                - functions.complex_dot(rt_accel, vs.tangent_vector)
            )
            dgammadt = term1 + term2 + term3
            vs.sheet_str_accel = vs.sheet_str_accel + dt * term1
            vs.sheet_str_advect = vs.sheet_str_advect + dt * term2
            vs.sheet_str_stretch = vs.sheet_str_stretch + dt * term3
        else:
            # If first sim step, use an analytical expression
            dgammadt = functions.compute_exact_dgammadt(
                vs.z,
                vs.dzdt,
                vs.sheet_strength,
                ds,
                dFds,
                dUds,
                vs.tangent_vector,
                atwood_number,
                rt_accel,
                wavenumber,
                delta
            )
            term1 = dgammadt - term2 - term3
            vs.sheet_str_accel = term1 * dt
            vs.sheet_str_advect = term2 * dt
            vs.sheet_str_stretch = term3 * dt        

        vs.sheet_strength = vs.sheet_strength + dt * dgammadt # NOTE this is a placeholder for potentially higher-order (2nd order) time integration, although the flux is still 1st order(?)
        
        if(sim_step >= 1):
            vs.z = functions.integrate_ab2_adaptive(
                vs.z,
                vs.dzdt,
                velocity_prev1,
                dt,
                dt_prev1
            )
        else:
            vs.z = functions.integrate_euler(
                vs.z,
                vs.dzdt,
                dt
            )
        velocity_prev2 = velocity_prev1.copy()
        velocity_prev1 = vs.dzdt.copy()
        dt_prev2 = dt_prev1
        dt_prev1 = dt

        sim_step += 1
        time = time + dt

    return(sim_history,time_history)


def main():
    N = 2000
    atwood_numbers = [0.6]
    shock_machs = [2.5]
    shock_thetas = [
        0,
        2.5 * np.pi / 180,
        5 * np.pi / 180,
        7.5 * np.pi / 180,
        10 * np.pi / 180
    ]

    for M_s in shock_machs:
        for A in atwood_numbers:
            for theta_s in shock_thetas:
                x = np.zeros(N)
                y = np.zeros(N)
                for i in range(N):
                    x[i] = i/N
                    y[i] = -0.025*np.cos(2*np.pi*x[i])
                z, dGammads = ic.light_to_heavy_smallamp(
                    M_s,
                    A,
                    theta_s,
                    1.4,
                    1,
                    x+1j*y
                )
                gamma0 = np.max(np.abs(dGammads))
                lambda0 = 1.0
                T = 2 * lambda0 / gamma0


                frames, times = run_dynamic_simulation(
                    z.real,
                    z.imag,
                    dGammads,
                    A,
                    0j,
                    T,
                    0.005,
                    2 * np.pi / lambda0,
                    0.1,
                    1,
                )

                print(f"Saving data for A={A}, Ms={M_s}, theta={np.rad2deg(theta_s)}")
                filename = f"plot_data/data/moderate_amp_data_A{A}_M{M_s}_theta{np.rad2deg(theta_s):g}.csv"

                with open(filename, "w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow([
                        "time", "point_index", "number_points", "alpha", "x", "y",
                        "sheet_strength", "accel_contribution",
                        "advect_contribution", "stretch_contribution",
                    ])

                    for time, frame in zip(times, frames):
                        for j in range(len(frame.z)):
                            writer.writerow([
                                time, j, len(frame.z), frame.alpha[j],
                                frame.z[j].real, frame.z[j].imag, frame.sheet_strength[j],
                                frame.sheet_str_accel[j], frame.sheet_str_advect[j],
                                frame.sheet_str_stretch[j],
                            ])


    return(0)

main()