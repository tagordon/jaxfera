import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
from functools import partial
import numpy as np
import emcee

tol = 1e-10

@jax.custom_jvp
def kepler_solve(M, ecc):

    def body_func(S):
        S['err'] = -(S['E'] - ecc * jnp.sin(S['E']) - S['M']) / (1.0 - ecc * jnp.cos(S['E']))
        S['E'] += S['err']
        return S

    def cond_func(S):
        return jnp.abs(S['err'] > tol)

    def if_circular(M, ecc):

        cE = jnp.cos(M)
        sE = jnp.sin(M)
        tanfhalf = sE / (1.0 + cE)
        tanfhalf2 = tanfhalf * tanfhalf
        denom = 1.0 / (tanfhalf2 + 1.0)
        cosf = (1.0 - tanfhalf2) * denom
        sinf = 2 * tanfhalf * denom

        return cosf, sinf

    def if_not_circular(M, ecc):

        x = jnp.sqrt((1.0 + ecc) / (1.0 - ecc))

        S = {
            'err': 1.0,
            'E': M,
            'M': M
        }

        S = jax.lax.while_loop(cond_func, body_func, S)
        cE = jnp.cos(S['E'])
        tanfhalf = x * jnp.sin(S['E']) / (1.0 + cE)
        tanfhalf2 = tanfhalf * tanfhalf
        denom = 1.0 / (tanfhalf2 + 1.0)
        cosf = (1.0 - tanfhalf2) * denom
        sinf = 2 * tanfhalf * denom
        return cosf, sinf

    return jax.lax.cond(ecc < 1.0e-10, if_circular, if_not_circular, M, ecc)

@kepler_solve.defjvp
def kepler_solve_jvp(primals, tangents):

    M, ecc = primals
    M_dot, ecc_dot = tangents

    def body_func(S):

        cE = jnp.cos(S['E'])
        sE = jnp.sin(S['E'])
        
        denom = 1.0 / (1.0 - ecc * cE)
        S['err'] = -(S['E'] - ecc * sE - S['M']) * denom
        S['derr_decc'] = (
            -S['derr_decc'] * (1 + ecc**2) + (
                2 * S['derr_decc'] * ecc - S['E'] + S['M']
            ) * cE + sE + S['derr_decc'] * ecc * (S['E'] - S['M']) * sE
        ) * denom**2
        S['derr_dM'] = (
            1 - S['dE_dM'] * (1 + ecc**2) 
            + (2 * S['dE_dM'] - 1) * ecc * cE 
            + S['dE_dM'] * ecc * (S['E'] - S['M']) * sE
        ) * denom**2
        S['dE_decc'] += S['derr_decc']
        S['dE_dM'] += S['derr_dM']
        S['E'] += S['err']
        return S

    def cond_func(S):
        return jnp.abs(S['err'] > tol)

    def if_circular(M, ecc):

        cE = jnp.cos(M)
        sE = jnp.sin(M)
        tanfhalf = sE / (1.0 + cE)
        tanfhalf2 = tanfhalf * tanfhalf
        denom = 1.0 / (tanfhalf2 + 1.0)
        cosf = (1.0 - tanfhalf2) * denom
        sinf = 2 * tanfhalf * denom

        return cosf, sinf, -sinf**2 * 2, -sinf, sinf * cosf * 2, cosf

    def if_not_circular(M, ecc):

        x = jnp.sqrt((1.0 + ecc) / (1.0 - ecc))

        S = {
            'err': 1.0,
            'derr_decc': 0.0,
            'derr_dM': 0.0,
            'dE_decc': 0.0,
            'dE_dM': 1.0,
            'E': M,
            'M': M,
        }

        S = jax.lax.while_loop(cond_func, body_func, S)
        cE = jnp.cos(S['E'])
        sE = jnp.sin(S['E'])
        tanfhalf = x * sE / (1.0 + cE)
        tanfhalf2 = tanfhalf * tanfhalf
        denom = 1.0 / (tanfhalf2 + 1.0)
        cosf = (1.0 - tanfhalf2) * denom
        sinf = 2 * tanfhalf * denom
        otanf = (1.0 - tanfhalf2) / (2 * tanfhalf)

        dcosf_decc = -sE * (sE + (1 - ecc**2) * S['dE_decc']) / (ecc * cE - 1)**2
        dsinf_decc = (cE - ecc) * ((1 - ecc**2) * S['dE_decc'] + sE) / (
            jnp.sqrt((1 - ecc) * (1 + ecc)) * (ecc * cE - 1)**2
        )

        dcosf_dM = (ecc**2 - 1) * sE / (ecc * cE - 1)**2 * S['dE_dM']
        dsinf_dM = (ecc - 1) * (ecc - cE) * x / (ecc * cE - 1)**2 * S['dE_dM']
        
        return cosf, sinf, dcosf_decc, dcosf_dM, dsinf_decc, dsinf_dM

    cosf, sinf, dcosf_decc, dcosf_dM, dsinf_decc, dsinf_dM = jax.lax.cond(
        ecc < 1.0e-10, 
        if_circular, 
        if_not_circular, 
        M, ecc
    )

    return (cosf, sinf), (
        (dcosf_decc * ecc_dot + dcosf_dM * M_dot), 
        (dsinf_decc * ecc_dot + dsinf_dM * M_dot)
    )

def planet_coords(t, ap, t0p, ep, Pp, op, wp, ip):
    
    np = 2 * jnp.pi / Pp    
    
    cwp = jnp.cos(wp)
    swp = jnp.sin(wp)
    cip = jnp.cos(ip)

    comegap = jnp.cos(op)
    somegap = jnp.sin(op)

    #cosf, sinf = jax.vmap(kepler_solve, in_axes=(0, None))(np * (t - t0p), ep)
    cosf, sinf = kepler_solve(np * (t - t0p), ep)

    r = ap * (1.0 - ep * ep) / (1.0 + ep * cosf)
    cosfw = cwp * cosf - swp * sinf
    sinfw = swp * cosf + sinf * cwp
    xp = -r * (comegap * cosfw - somegap * sinfw * cim)
    yp = -r * (somegap * cosfw + comegap * sinfw * cim)
    zp = r * sinfw * jnp.sin(ip)

    return xp, yp, zp

def planet_velocities(t, ap, t0p, ep, Pp, op, wp, ip):
    
    np = 2 * jnp.pi / Pp    
    
    cwp = jnp.cos(wp)
    swp = jnp.sin(wp)
    cip = jnp.cos(ip)

    comegap = jnp.cos(op)
    somegap = jnp.sin(op)

    #cosf, sinf = jax.vmap(kepler_solve, in_axes=(0, None))(np * (t - t0p), ep)
    cosf, sinf = kepler_solve(np * (t - t0p), ep)

    r = ap * (1.0 - ep * ep) / (1.0 + ep * cosf)
    cosfw = cwp * cosf - swp * sinf
    sinfw = swp * cosf + sinf * cwp

    rdot = np * ap * ep * sinf / jnp.sqrt(1.0 - ep**2)
    rfdot = np * ap * (1 + ep * cosf) / jnp.sqrt(1.0 - ep**2)
    
    vxp = -rdot * (comegap * cosfw - somegap * sinfw * cip) + rfdot * (comegap * sinfw - somegap * cosfw * cip)
    vyp = -rdot * (somegap * cosfw + comegap * sinfw * cip) - rfdot * (somegap * sinfw + comegap * cosfw * cip)
    vzp = (rdot * sinfw + rfdot * cosfw) * jnp.sin(ip)

    return vxp, vyp, vzp

def planet_moon_coords(t, ap, t0p, ep, Pp, wp, ip, am, t0m, em, Pm, Om, wm, im, mm):
            
    np = 2 * jnp.pi / Pp    
    nm = 2 * jnp.pi / Pm

    cwp = jnp.cos(wp)
    swp = jnp.sin(wp)
    cip = jnp.cos(ip)
    
    comegam = jnp.cos(Om)
    somegam = jnp.sin(Om)
    cwm = jnp.cos(wm)
    swm = jnp.sin(wm)
    cim = jnp.cos(im)

    mrp = - 1.0 / (1.0 + mm)
    mrm = - mm * mrp

    #cosf, sinf = jax.vmap(kepler_solve, in_axes=(0, None))(np * (t - t0p), ep)
    cosf, sinf = kepler_solve(np * (t - t0p), ep)
    
    r = ap * (1.0 - ep * ep) / (1.0 + ep * cosf)
    cosfw = cwp * cosf - swp * sinf
    sinfw = swp * cosf + sinf * cwp
    xbc = -r * cosfw
    ybc = -r * sinfw * cip
    zbc = r * sinfw * jnp.sin(ip)
    
    #cosf, sinf = jax.vmap(kepler_solve, in_axes=(0, None))(nm * (t - t0m), em)
    cosf, sinf = kepler_solve(nm * (t - t0m), em)
    
    r = am * (1.0 - em * em) / (1.0 + em * cosf)
    cosfw = cwm * cosf - swm * sinf
    sinfw = swm * cosf + sinf * cwm
    x = -r * (comegam * cosfw - somegam * sinfw * cim)
    y = -r * (somegam * cosfw + comegam * sinfw * cim)
    z = r * sinfw * jnp.sin(im)
        
    xp = xbc + x * mrm
    yp = ybc + y * mrm
    zp = zbc + z * mrm

    xm = xbc + x * mrp
    ym = ybc + y * mrp
    zm = zbc + z * mrp

    return (xp, yp, zp), (xm, ym, zm)

@jax.jit
@jnp.vectorize
#@partial(jnp.vectorize, excluded=(1,))
def separations(t, ap, t0p, ep, Pp, wp, ip, am, t0m, em, Pm, Om, wm, im, mm):

    (xp, yp, _), (xm, ym, _) = planet_moon_coords(
        t, ap, t0p, ep, Pp, wp, ip, am, t0m, em, Pm, Om, wm, im, mm
    )
    
    bm = jnp.sqrt(xm**2 + ym**2)
    bp = jnp.sqrt(xp**2 + yp**2)
    bpm = jnp.sqrt((xm - xp)**2 + (ym - yp)**2)

    c, b, a = jnp.sort(jnp.array([bp, bpm, bm]))
    mu = b - (a - c)
    
    conditions = jnp.array([
        (bpm < 1e-15) | ((a - b + c) < 1e-15),
        a - c + b < 1e-15,
        True
    ])

    outcomes = [
        lambda: 0.0,
        lambda: jnp.pi,
        lambda: 2 * jnp.atan(
            jnp.sqrt(
                ((a - b) + c) * mu 
                / ((a + (b + c)) * ((a - c) + b))
            )
        )
    ]

    i = jnp.argwhere(conditions, size=1).squeeze()
    theta = jax.lax.switch(
        i, outcomes
    )
    return bp, bpm, theta