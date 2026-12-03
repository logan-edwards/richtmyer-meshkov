'''
functions.py

This file contains the functions necessary for running the simulation.

Functions:
    complex_dot: Computes a dot product of complex numbers.
    K_delta_periodic: Computes the k-periodic Cauchy kernel.


Dependencies: numpy, numba
'''

import numpy as np
from numba import njit, prange, objmode
import time

@njit
def complex_dot(
    a, 
    b
    ):
    '''
    complex_dot

    This function computes a dot product when given two complex numbers

    Arguments:
        a (complex): a complex number
        b (complex): a complex number

    Returns:
        Dot product of a with b (scalar)
    '''
    return(np.real(a * np.conjugate(b)))

@njit
def K_delta_periodic(
    z, 
    k,
    delta
    ):
    '''
    K_delta_periodic

    This function computes the k-periodic Cauchy kernel.

    Arguments:
        z (complex): the denominator of the unregularized Cauchy kernel, i.e. 
        the spacing between two points on the vortex sheet.
        
        k (scalar): the wavenumber, i.e. 2*pi/wavelength

        delta (scalar): Smoothing term for the Cauchy kernel.

    Returns:
        Value of the regularized Cauchy kernel, interpreted as a velocity
        (complex) 
    '''

    # Note: this function needs division-by-0 checking still.

    wavelength = 2*np.pi / k
    x = np.real(z)
    y = np.imag(z)
    denominator = np.cosh(k*y) - np.cos(k*x) + delta**2
    K_delta = (-np.sinh(k*y) + 1j*np.sin(k*x)) / (2 * wavelength * denominator)
    return(K_delta)

@njit(parallel=True)
def compute_sheet_velocity(
    sheet_z,
    dGamma,
    k,
    delta
    ):
    '''
    compute_sheet_velocity

    This function evaluates the Birkhoff-Rott equation over the vortex sheet;
    i.e. this function computes the velocity of the points on the vortex sheet.

    Args:
        sheet_z (vector, complex): a vector of points discretizing the vortex
        sheet.

        dGamma (vector, real): a vector of circulation differentials, given by
        dGamma = gamma*ds, where gamma is the sheet strength.

        k: The wavenumber, i.e. 2*pi/wavelength

        delta: Smoothing term for the Cauchy kernel.
    
    Returns:
        Vector of sheet velocities (vector, complex)
    '''

    N = np.size(dGamma)
    sheet_dzdt = np.zeros(N, dtype=np.complex128)

    # Check the below code for race conditions; there shouldn't be a problem
    # from what I can tell because each i is a different point in memory.

    for i in prange(N):
        for j in range(N):
            sheet_dzdt[i] = sheet_dzdt[i] + K_delta_periodic(
                sheet_z[i] - sheet_z[j],
                k,
                delta
            ) * dGamma[j]

    return(sheet_dzdt)

@njit(parallel=True)
def compute_dFds(
    sheet_strength,
    ds,
    atwood_number
    ):
    # TODO: check if the loop for computing fluxes can be parallelized
    # TODO: comment the code better

    # NOTE this code assumes positive atwood number, i.e. A > 0

    N = np.size(sheet_strength)

    def f(gamma, A):
        return((A/4)*gamma**2)
    F = np.zeros(N)
    for i in range(0, N-1):
        gammaL = sheet_strength[i]
        gammaR = sheet_strength[i+1]
        if(gammaL < gammaR):
            if(gammaL <= 0 and gammaR >= 0):
                F[i] = 0
            else:
                F[i] = min(f(gammaL, atwood_number), f(gammaR, atwood_number))
        elif(gammaL > gammaR):
            F[i] = max(f(gammaL, atwood_number), f(gammaR, atwood_number))
        else:
            F[i] = f(gammaL, atwood_number)

    # Rightmost endpoint, which wraps
    gammaL = sheet_strength[N-1]
    gammaR = sheet_strength[0]
    if(gammaL < gammaR):
        if(gammaL <= 0 and gammaR >= 0):
            F[N-1] = 0
        else:
            F[N-1] = min(f(gammaL, atwood_number), f(gammaR, atwood_number))
    elif(gammaL > gammaR):
        F[N-1] = max(f(gammaL, atwood_number), f(gammaR, atwood_number))
    else:
        F[N-1] = f(gammaL, atwood_number)

    dFds = np.zeros(N)
    for i in range(1, N):
        dFds[i] = (F[i] - F[i-1])/ds[i]
    dFds[0] = (F[0] - F[N-1])/ds[0]

    return(dFds)

@njit(parallel=True)
def compute_dUds(
    dzdt,
    ds
    ):
    N = np.size(dzdt)
    dUds = np.zeros(N, dtype=np.complex128)
    for i in prange(1, N-1):
        dUds[i] = (dzdt[i+1] - dzdt[i-1]) / (2*ds[i])
    dUds[0] = (dzdt[1] - dzdt[N-1]) / (2*ds[0])
    dUds[N-1] = (dzdt[0] - dzdt[N-2]) / (2*ds[N-1])

    return(dUds)    


@njit(parallel=True)
def compute_exact_dgammadt(
    z,
    dzdt,
    sheet_strength,
    ds,
    dFds,
    dUds,
    tangent_vector,
    atwood_number,
    rt_accel,
    wavenumber,
    delta
    ):
    # CHECK THAT THE ASSIGNMENT OF DKDT IS CORRECT NOTE
    N=np.size(z)

    if(atwood_number == 0):
        R = -sheet_strength * complex_dot(dUds, tangent_vector)
        return(R)

    K = np.zeros((N,N), dtype=np.complex128)
    dKdt = np.zeros((N,N), dtype=np.complex128)
    ddsdt = np.zeros(N)
    for i in prange(1, N-1):
        ddsdt[i] = 0.5*complex_dot(tangent_vector[i],  (dzdt[i+1] - dzdt[i-1]))
    ddsdt[N-1] = 0.5*complex_dot(tangent_vector[N-1], (dzdt[0] - dzdt[N-2]))
    ddsdt[0] = 0.5*complex_dot(tangent_vector[0], (dzdt[1] - dzdt[N-1]))
    dUdt_sum = np.zeros(N, dtype=np.complex128)
    for i in prange(N):
        for j in range(N):
            K[i,j] = K_delta_periodic(z[i]-z[j], wavenumber, delta)
            x = np.real(z[i]-z[j])
            y = np.imag(z[i]-z[j])
            xdot = np.real(dzdt[i] - dzdt[j])
            ydot = np.imag(dzdt[i] - dzdt[j])
            Den = np.cosh(wavenumber * y) - np.cos(wavenumber * x) + delta**2
            Dendot = (
                wavenumber * np.sinh(wavenumber * y) * ydot
                + wavenumber * np.sin(wavenumber * x) * xdot
            )
            Num = -np.sinh(wavenumber * y) + 1j * np.sin(wavenumber * x)
            Numdot = (
                -wavenumber * np.cosh(wavenumber * y) * ydot
                + 1j * wavenumber * np.cos(wavenumber * x) * xdot
            )
            dKdt[i,j] = (Numdot * Den - Dendot * Num)/(4*np.pi*Den**2/wavenumber)
            dUdt_sum[i] = dUdt_sum[i] + (
                dKdt[i,j] * sheet_strength[j] * ds[j]
                + K[i,j] * sheet_strength[j] * ddsdt[j]
            )

    R = (
        2 * atwood_number * complex_dot(rt_accel, tangent_vector)
        - dFds
        - sheet_strength * complex_dot(dUds, tangent_vector)
        - 2 * atwood_number * complex_dot(dUdt_sum, tangent_vector)
    )

    coeffs = np.zeros((N,N))
    for i in prange(N):
        for j in range(N):
            coeffs[i,j] = complex_dot(tangent_vector[i], K[i,j] * ds[j])

    dgammadt = np.linalg.solve(2 * atwood_number * coeffs + np.identity(N), R)
    return(dgammadt)    

@njit
def point_insertion(
    z, 
    alpha,
    sheet_strength,
    dzdt_prev1, 
    dzdt_prev2,
    sheet_str_accel,
    sheet_str_advect,
    sheet_str_stretch,
    wavelength,
    tol
    ):
    N = np.size(z)

    # Identify indices which need points inserted
    insert_after = []
    for i in range(N-1):
        if(np.abs(z[i] - z[i+1]) > tol):
            insert_after.append(i)
    if(np.abs(z[N-1] - (z[0] + wavelength)) > tol):
        insert_after.append(N-1)

    number_inserted = len(insert_after)

    if(number_inserted == 0):
        return(0,z,alpha,sheet_strength,dzdt_prev1,dzdt_prev2,sheet_str_accel,sheet_str_advect,sheet_str_stretch)

    N_new = N + number_inserted
    z_new = np.empty(N_new, dtype=np.complex128)
    alpha_new = np.empty(N_new, dtype=np.float64)
    gamma_new = np.empty(N_new, dtype=np.float64)
    u1_new = np.empty(N_new, dtype=np.complex128)
    u2_new = np.empty(N_new, dtype=np.complex128)
    str_accel_new = np.empty(N_new, dtype=np.float64)
    str_advect_new = np.empty(N_new, dtype=np.float64)
    str_stretch_new = np.empty(N_new, dtype=np.float64)

    out = 0 # destination in expanded array
    k = 0 # identifies next requested insertion
    for i in range(N):
        z_new[out] = z[i]
        alpha_new[out] = alpha[i]
        gamma_new[out] = sheet_strength[i]
        u1_new[out] = dzdt_prev1[i]
        u2_new[out] = dzdt_prev2[i]
        str_accel_new[out] = sheet_str_accel[i]
        str_advect_new[out] = sheet_str_advect[i]
        str_stretch_new[out] = sheet_str_stretch[i]
        out = out + 1
        if(k < number_inserted and insert_after[k] == i):
            i0 = (i-1)%N
            i1 = i
            i2 = (i+1)%N
            i3 = (i+2)%N

            #a0 = alpha[i0]
            #a1 = alpha[i1]
            #a2 = alpha[i2]
            #a3 = alpha[i3]
            a0 = alpha[i0] + ((i - 1) // N)
            a1 = alpha[i1]
            a2 = alpha[i2] + ((i + 1) // N)
            a3 = alpha[i3] + ((i + 2) // N)

            
            alpha_insert = 0.5 * (a1 + a2)
            w0 = (
                (alpha_insert - a1) 
                * (alpha_insert - a2) 
                * (alpha_insert - a3) / ((a0 - a1) * (a0 - a2) * (a0 - a3))
            )
            w1 = (
                (alpha_insert - a0)
                * (alpha_insert - a2)
                * (alpha_insert - a3) / ((a1 - a0) * (a1-a2) * (a1 - a3))
            )
            w2 = (
                (alpha_insert - a0)
                * (alpha_insert - a1)
                * (alpha_insert - a3) / ((a2 - a0) * (a2 - a1) * (a2 - a3))
            )
            w3 = (
                (alpha_insert - a0)
                * (alpha_insert - a1)
                * (alpha_insert - a2) / ((a3 - a0) * (a3 - a1) * (a3 - a2))
            )

            #for i in [i0, i1, i2, i3]:
            #    if(np.real(z[i]) > wavelength):
            #        z[i] = z[i] - wavelength
            z0 = z[i0] + ((i - 1) // N) * wavelength
            z1 = z[i1]
            z2 = z[i2] + ((i + 1) // N) * wavelength
            z3 = z[i3] + ((i + 2) // N) * wavelength
            z_insert = w0 * z0 + w1 * z1 + w2 * z2 + w3 * z3
            gamma_insert = (
                w0 * sheet_strength[i0]
                + w1 * sheet_strength[i1]
                + w2 * sheet_strength[i2]
                + w3 * sheet_strength[i3]
            )
            u1_insert = (
                w0 * dzdt_prev1[i0]
                + w1 * dzdt_prev1[i1]
                + w2 * dzdt_prev1[i2]
                + w3 * dzdt_prev1[i3]
            )
            u2_insert = (
                w0 * dzdt_prev2[i0]
                + w1 * dzdt_prev2[i1]
                + w2 * dzdt_prev2[i2]
                + w3 * dzdt_prev2[i3]
            )
            accel_insert = (
                w0 * str_accel_new[i0]
                + w1 * str_accel_new[i1]
                + w2 * str_accel_new[i2]
                + w3 * str_accel_new[i3]
            )
            advect_insert = (
                w0 * str_advect_new[i0]
                + w1 * str_advect_new[i1]
                + w2 * str_advect_new[i2]
                + w3 * str_advect_new[i3]
            )
            stretch_insert = (
                w0 * str_stretch_new[i0]
                + w1 * str_stretch_new[i1]
                + w2 * str_stretch_new[i2]
                + w3 * str_stretch_new[i3]
            )

            z_new[out] = z_insert
            alpha_new[out] = alpha_insert
            gamma_new[out] = gamma_insert
            u1_new[out] = u1_insert
            u2_new[out] = u2_insert
            str_accel_new[out] = accel_insert
            str_advect_new[out] = advect_insert
            str_stretch_new[out] = stretch_insert
            
            out = out + 1
            k = k + 1
    return(N_new-N,z_new, alpha_new, gamma_new, u1_new, u2_new, str_accel_new, str_advect_new, str_stretch_new)

@njit(parallel=True)
def compute_ds(
    z,
    wavelength
    ):
    '''
    compute_ds

    This function computes the differential ds in sheet arclength using a line
    segment approximation. Improvements may involve a polynomial spline or
    similar procedure.

    Arguments:
        z (vector, complex): an array of the complex-valued position of points
        on the vortex sheet.

        wavelength (scalar): the wavelength over which motion is periodic.
    '''

    N = np.size(z)

    ds = np.zeros(N)
    for i in prange(1, N-1):
        ds[i] = 0.5 * np.abs(z[i+1] - z[i-1])
    ds[0] = 0.5 * np.abs(z[1] - (z[N-1] - wavelength))
    ds[N-1] = 0.5 * np.abs((z[0] + wavelength) - z[N-2])

    return(ds)

@njit(parallel=True)
def compute_tangent_vector(
    z,
    ds,
    wavelength
    ):
    '''
    
    '''
    N = np.size(z)

    tangent_vector = np.zeros(N, dtype=np.complex128)
    for i in prange(1, N-1):
        tangent_vector[i] = 0.5 * (z[i+1] - z[i-1]) / ds[i]
    tangent_vector[0] = 0.5 * (z[1] - (z[N-1] - wavelength)) / ds[0]
    tangent_vector[N-1] = 0.5 * ((z[0] + wavelength) - z[N-2]) / ds[N-1]

    return(tangent_vector)


@njit(parallel=True)
def integrate_euler(
    sheet_z,
    sheet_dzdt,
    dt
    ):
    '''
    integrate_euler

    This function uses Euler's method to update the sheet position with first-
    order accuracy. This should mainly be used for debugging, since the accuracy
    is insufficient for long-time study, and a more accurate integration scheme
    is cheap.

    Arguments:
        sheet_z (vector, complex): a vector of points discretizing the vortex
        sheet.

        sheet_dzdt (vector, complex): a vector of velocities at the current 
        timestep.

        dt (scalar): length of timestep.
    '''
    N = np.size(sheet_z)
    for i in prange(N):
        sheet_z[i] = sheet_z[i] + dt * sheet_dzdt[i]
    return(sheet_z)

@njit(parallel=True)
def integrate_ab2(
    sheet_z,
    sheet_dzdt,
    sheet_dzdt_prev,
    dt
    ):
    '''
    integrate_ab2
    
    This function uses 2nd order Adams-Bashforth to update the sheet position.
    This can be used for all steps beyond the first timestep.

    Arguments:
        sheet_z (vector, complex): a vector points discretizing the vortex
        sheet.

        sheet_dzdt (vector, complex): a vector of velocities at the current
        timestep.

        sheet_dzdt_prev (vector, complex): a vector of velocities at the prior
        timestep.

        dt (scalar): length of timestep.
    '''

    N = np.size(sheet_z)
    for i in prange(N):
        sheet_z[i] = sheet_z[i] + 0.5 * dt * (
            3*sheet_dzdt[i] - sheet_dzdt_prev[i]
        )
    return(sheet_z)

@njit(parallel=True)
def integrate_ab2_adaptive(
    sheet_z,
    sheet_dzdt,
    sheet_dzdt_prev,
    dt,
    dt_prev
    ):
    '''
    integrate_ab2_adaptive
    
    This function uses 2nd order Adams-Bashforth to update the sheet position.
    This can be used for all steps beyond the first timestep.

    Arguments:
        sheet_z (vector, complex): a vector points discretizing the vortex
        sheet.

        sheet_dzdt (vector, complex): a vector of velocities at the current
        timestep.

        sheet_dzdt_prev (vector, complex): a vector of velocities at the prior
        timestep.

        dt (scalar): length of timestep.
    '''

    r = dt/dt_prev
    N = np.size(sheet_z)
    for i in prange(N):
        sheet_z[i] = sheet_z[i] + dt * (
            (1.0 + 0.5 * r) * sheet_dzdt[i]
            - 0.5 * r * sheet_dzdt_prev[i]
        )
    return(sheet_z)