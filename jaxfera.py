import numpy as np
import jax
import jax.numpy as jnp
from functools import partial
from ellip.bulirsch import * 
jax.config.update('jax_enable_x64', True)

def Delta(a, b, c): 

    c, b, a = jnp.sort(jnp.array([a, b, c]))
    d = ((a + (b + c)) 
        * (c - (a - b)) 
        * (c + (a - b)) 
        * (a + (b - c)))
    return jnp.sqrt(d * (d > 0.0))

def phip(rp, rm, bpm):

    return jnp.atan2(
        Delta(rp, rm, bpm), 
        (rp - rm) * (rp + rm) + bpm * bpm
    )


def phim(rp, rm, bpm):

    return jnp.atan2(
        Delta(rp, rm, bpm), 
        (rm - rp) * (rm + rp) + bpm * bpm
    )

def kp(rp, bp):

    return jnp.atan2(
        Delta(1, rp, bp),
        (rp - 1) * (rp + 1) + bp * bp
    )

def kpstar(rp, bp):

    return jnp.atan2(
        Delta(1, rp, bp),
        (1 - rp) * (1 + rp) + bp * bp
    )

def km(rm, bm):

    return jnp.atan2(
        Delta(1, rm, bm),
        (rm - 1) * (rm + 1) + bm * bm
    )

def kmstar(rm, bm):

    return jnp.atan2(
        Delta(1.0, rm, bm),
        (1 - rm) * (1 + rm) + bm * bm
    )

def thetam(bp, bpm, theta):

    return jnp.atan2(bp * jnp.sin(theta), bpm - bp * jnp.cos(theta))

def thetapm(bp, bm, bpm):

    return jnp.atan2(
        Delta(bp, bm, bpm),
        (bm - bpm) * (bm + bpm) + bp * bp
    )

def phipp(theta, rp, rm, bpm):

    phi = theta + phip(rp, rm, bpm)
    return jax.lax.cond(
        phi > jnp.pi,
        lambda: phi - jnp.pi * 2,
        lambda: phi
    )

phipm = lambda theta, rp, rm, bpm: theta - phip(rp, rm, bpm)

def phimp(theta, rp, rm, bp, bpm):

    phi = thetam(bp, bpm, theta) + phim(rp, rm, bpm)
    return jax.lax.cond(
        phi > jnp.pi,
        lambda: phi - jnp.pi * 2,
        lambda: phi
    )
    
phimm = lambda theta, rp, rm, bp, bpm: thetam(bp, bpm, theta) - phim(rp, rm, bpm)

def d1(theta, rp, rm, bp, bm, bpm):

    return (
        rm * rm 
        + bm * bm 
        - 2 * rm * bm * jnp.cos(
            phimm(theta, rp, rm, bp, bpm)
        )
    )

def d2(theta, rp, rm, bp, bm, bpm):

    return (
        rm * rm 
        + bm * bm 
        - 2 * rm * bm * jnp.cos(
            phimp(theta, rp, rm, bp, bpm)
        )
    )

def limbflag_true(phi, r, b):

    r2 = r * r
    b2 = b * b
    bmr = b - r
    obmr = 1.0 / bmr
    bpr = b + r
    br = b * r
    
    sphi = jnp.sin(phi)
    sphihalf = jnp.sin(phi * 0.5)
    cphihalf = jnp.cos(phi * 0.5)
    tphihalf = sphihalf / cphihalf

    y = jnp.sqrt(br)
    oy = 1.0 / y
    x = b2 + r2 - 2 * br * jnp.cos(phi)
    ox = 1.0 / x
    o3 = 1.0 / 3

    alpha = 2 * y * (7 * r2 + b2 - 4) / 9
    beta = -(
        3 
        + 2*r*(
            b2 * b 
            + 5 * b2 * r 
            + 3*r*(-2 + r2) + b*(-4 + 7*r2))
    ) / 9 * 0.5 * oy
    gamma = bpr / 3 * 0.5 * oy * obmr
        
    m = (1 - bmr) * (1 + bmr) * 0.25 * oy * oy
    n = ((bmr + 1) * (bmr - 1)) * obmr * obmr
    sqomm = jnp.sqrt(1 - m)

    d = phi * o3 * 0.5 - jnp.atan(bpr * tphihalf * obmr) * o3
        
    ellippi = cel(sqomm, 1.0 - n, 1.0, 1.0)
    ellipe = cel(sqomm, 1.0, 1.0, (1.0 - m))
    ellipf = cel(sqomm, 1.0, 1.0, 1.0)
    eplusf = alpha * ellipe + beta * ellipf

    return eplusf + gamma * ellippi + d

def limbflag_false(phi, r, b):

    r2 = r * r
    b2 = b * b
    bmr = b - r
    obmr = 1.0 / bmr
    bpr = b + r
    br = b * r
    
    cphi = jnp.cos(phi)
    sphi = jnp.sin(phi)
    sphihalf = jnp.sin(phi * 0.5)
    cphihalf = jnp.cos(phi * 0.5)
    tphihalf = sphihalf / cphihalf

    y = jnp.sqrt(br)
    oy = 1.0 / y
    x = b2 + r2 - 2 * br * cphi
    ox = 1.0 / x
    o3 = 1.0 / 3

    alpha = 2 * y * (7 * r2 + b2 - 4) / 9
    beta = -(
        3 
        + 2*r*(
            b2 * b 
            + 5 * b2 * r 
            + 3*r*(-2 + r2) + b*(-4 + 7*r2))
    ) / 9 * 0.5 * oy
    gamma = bpr / 3 * 0.5 * oy * obmr
        
    m = (1 - bmr) * (1 + bmr) * 0.25 * oy * oy
    n = ((bmr + 1) * (bmr - 1)) * obmr * obmr
    sqomm = jnp.sqrt(1 - m)

    z = jnp.sqrt(1.0 - x)
    oz = 1.0 / z
    d = o3 * (
        phi * 0.5 
        - jnp.atan(bpr * tphihalf * obmr)
    ) - (2 * br / 9) * sphi * z
                                
    tans = 1.0 / jnp.sqrt(m / (sphihalf * sphihalf) - 1.0)
    ellippi = el3(tans, sqomm, 1.0 - n)
    ellipe = el2(tans, sqomm, 1.0, (1.0 - m))
    ellipf = el2(tans, sqomm, 1.0, 1.0)
        
    eplusf = alpha * ellipe + beta * ellipf

    return eplusf + gamma * ellippi + d

def brp_lt_1(phi, r, b):

    r2 = r * r
    b2 = b * b
    bmr = b - r
    obmr = 1.0 / bmr
    bpr = b + r
    br = b * r
    
    sphi = jnp.sin(phi)
    sphihalf = jnp.sin(phi * 0.5)
    cphihalf = jnp.cos(phi * 0.5)
    tphihalf = sphihalf / cphihalf

    y = jnp.sqrt(br)
    oy = 1.0 / y
    x = b2 + r2 - 2 * br * jnp.cos(phi)
    ox = 1.0 / x
    o3 = 1.0 / 3

    y = jnp.sqrt((1.0 - bmr) * (1.0 + bmr))
    oy = 1.0 / y
        
    alpha = (7 * r2 + b2 - 4.0) * y / 9
    beta = (
        r2 * r2 
        + b2 * b2 + r2 
        - b2 * (5.0 + 2 * r2) + 1.0
    ) / 9 * oy
    gamma = bpr * o3 * oy * obmr
                    
    n = -4 * br * obmr * obmr
    m = 4 * br * oy * oy
        
    sqomm = jnp.sqrt(1.0 - m)
        
    d = o3 * (
        phi * 0.5 
        - jnp.atan(bpr * tphihalf * obmr)
    ) - 2 * br / 9 * sphi * jnp.sqrt(1.0 - x)
         
    ellipe = el2(tphihalf, sqomm, 1.0, (1.0 - m))
    ellipf = el2(tphihalf, sqomm, 1.0, 1.0)

    return jax.lax.cond(
        b == r,
        lambda: alpha * ellipe + beta * ellipf + d,
        lambda: (
            alpha * ellipe 
            + beta * ellipf 
            + gamma * el3(tphihalf, sqomm, 1.0 - n) 
            + d
        )
    )

def Fincomplete(ld0, ld1, ld2, phi, r, b, limbflag):
    
    return (
        ld0 * 0.5 * (r * r * phi - b * r * jnp.sin(phi))
        + ld1 * jax.lax.cond(
            b + r > 1,
            lambda phi, r, b: jax.lax.cond(
                limbflag,
                limbflag_true,
                limbflag_false,
                phi, r, b
            ),
            brp_lt_1,
            phi, r, b
        )
        + ld2 * 0.25 * (
            r * (
                r * (2 * b * b + r * r) * phi 
                + b * (
                    -b * b 
                    - 3 * r * r 
                    + b * r * jnp.cos(phi)
                ) * jnp.sin(phi)
            )
        )
    )

def Fcomplete(ld0, ld1, ld2, phi, r, b, limbflag):
    
    r2 = r * r
    b2 = b * b
    bmr = b - r
    obmr = 1.0 / bmr
    bpr = b + r
    br = b * r
    o3 = 1.0 / 3.0

    x = jnp.sqrt((1.0 - bmr) * (1.0 + bmr))
    ox = 1.0 / x
            
    alpha = (7 * r2 + b2 - 4.0) / 9 * x
    beta = (
        r2 * r2 
        + b2 * b2 
        + r2 - b2 * (5.0 + 2 * r2) 
        + 1.0
    ) / 9 * ox        
            
    n = -4 * br * obmr * obmr
    m = 4 * br * ox * ox
            
    sqomm = jnp.sqrt(1.0 - m)

    ellippi = jnp.where(
        b == r,
        0.0,
        cel(sqomm, 1.0 - n, 1.0, 1.0)
    )
    sgn = jnp.where(
        b == r,
        0.0, 
        jnp.sign(bmr)
    )
    gamma = jnp.where(
        b == r,
        0.0,
        bpr * ox * o3 * obmr
    )

    ellipe = cel(sqomm, 1.0, 1.0, 1.0 - m)
    ellipf = cel(sqomm, 1.0, 1.0, 1.0)      
    eplusf = alpha * ellipe + beta * ellipf

    return (
        ld0 * r2 * jnp.pi / 2
        + ld1 * (eplusf + gamma * ellippi + jnp.pi / 6 * (1.0 - sgn))
        + ld2 * jnp.pi / 2 * r2 * (b2 + 0.5 * r2)
    )

def F(ld0, ld1, ld2, phi, r, b, limbflag):

    return jax.lax.cond(
        phi == jnp.pi,
        Fcomplete, 
        Fincomplete,
        ld0, ld1, ld2, phi, r, b, limbflag
    )

def Arc(ld0, ld1, ld2, phi1, phi2, r, b, limbflag1, limbflag2):

    conditions = jnp.array([
        (phi1 < 0) & (phi2 > 0),
        (phi1 < 0) & (phi2 < phi1),
        (phi1 < 0) & (phi2 >= phi1),
        (phi2 < 0),
        (phi2 <= phi1),
        True
    ])

    i = jnp.argwhere(conditions, size=1).squeeze()

    outcomes = [
        lambda: ( 
            F(ld0, ld1, ld2, phi2, r, b, limbflag2) 
            + F(ld0, ld1, ld2, -phi1, r, b, limbflag1)
        ),
        lambda: (
            2 * Fcomplete(ld0, ld1, ld2, 0.0, r, b, True) 
            + F(ld0, ld1, ld2, -phi1, r, b, limbflag1) 
            - F(ld0, ld1, ld2, -phi2, r, b, limbflag2)
        ),
        lambda: (
            -F(ld0, ld1, ld2, -phi2, r, b, limbflag2) 
            + F(ld0, ld1, ld2, -phi1, r, b, limbflag1)
        ),
        lambda: (
            2 * Fcomplete(ld0, ld1, ld2, 0.0, r, b, True) 
            - F(ld0, ld1, ld2, phi1, r, b, limbflag1) 
            - F(ld0, ld1, ld2, -phi2, r, b, limbflag2)
        ),
        lambda: (
            2 * Fcomplete(ld0, ld1, ld2, 0.0, r, b, True) 
            + F(ld0, ld1, ld2, phi2, r, b, limbflag2) 
            - F(ld0, ld1, ld2, phi1, r, b, limbflag1)
        ),
        lambda: (
             F(ld0, ld1, ld2, phi2, r, b, limbflag2) 
            - F(ld0, ld1, ld2, phi1, r, b, limbflag1)
        )
    ]
    return jax.lax.switch(
        i, outcomes
    )

def Fstar(ld0, ld1, ld2, phi):

    return ld0 * 0.5 * phi + ld1 * phi / 3 + ld2 * 0.25 * phi

@jax.jit
@jnp.vectorize
def flux(c1, c2, rp, rm, bp, bpm, theta):

    ld0 = 1.0 - c1 - 2 * c2
    ld1 = c1 + 2 * c2
    ld2 = c2

    f0 = ld0 * jnp.pi + ld1 * jnp.pi * 2 / 3 + ld2 * jnp.pi / 2
    of0 = 1.0 / f0

    cth = jnp.cos(theta)
    sth = jnp.sin(theta)
    bm = jnp.sqrt((bp - bpm)**2.0 + 2 * bp * bpm * (1.0 - cth))

    conditions = jnp.array([
        (bp > 1 + rp) & (bm > 1 + rm),
        bm > 1 + rm,
        bp > 1 + rp,
        rp > 1 + bp,
        rm > 1 + bm,
        bpm > rp + rm,
        bp > 1 + rp, # A and B
        bm > 1 + rm, # C
        bp + rp <= 1, # D, E, and F
        bm + rm <= 1, # case G and H
        bpm + rm <= rp, # case I 
        thetapm(bp, bm, bpm) + kmstar(rm, bm) <= kpstar(rp, bp), #cases J and K
        thetapm(bp, bm, bpm) + kpstar(rp, bp) <= kmstar(rm, bm),
        (d1(theta, rp, rm, bp, bm, bpm) > 1) & (d2(theta, rp, rm, bp, bm, bpm) > 1),
        (d1(theta, rp, rm, bp, bm, bpm) <= 1) & (d2(theta, rp, rm, bp, bm, bpm) <= 1),
        True
    ])

    i = jnp.argwhere(conditions, size=1).squeeze()
    
    outcomes = [
        lambda: 1.0,
        lambda: 1.0 - jnp.nan_to_num(jnp.where(
            bp < 1.0 - rp, 
            2 * Fcomplete(ld0, ld1, ld2, 0.0, rp, bp, True) * of0,
            2 * (
                Fstar(ld0, ld1, ld2, kpstar(rp, bp)) 
                + F(ld0, ld1, ld2, kp(rp, bp), rp, bp, True)
            ) * of0
        ), 0.0),
        lambda: 1.0 - jnp.nan_to_num(jnp.where(
            bm < 1.0 - rm,
            2 * Fcomplete(ld0, ld1, ld2, 0.0, rm, bm, True) * of0,
            2 * (
                Fstar(ld0, ld1, ld2, kmstar(rm, bm)) 
                + F(ld0, ld1, ld2, km(rm, bm), rm, bm, True)
            ) * of0
        ), 0.0),
        lambda: 0.0, #no flux
        lambda: 0.0, #no flux
        lambda: 1.0 - (
            jnp.nan_to_num(jnp.where(
                bp < 1.0 - rp, 
                2 * Fcomplete(ld0, ld1, ld2, 0.0, rp, bp, True) * of0,
                2 * (
                    Fstar(ld0, ld1, ld2, kpstar(rp, bp)) 
                    + F(ld0, ld1, ld2, kp(rp, bp), rp, bp, True)
                ) * of0
            ), 0.0)
            + jnp.nan_to_num(jnp.where(
                bm < 1.0 - rm,
                2 * Fcomplete(ld0, ld1, ld2, 0.0, rm, bm, True) * of0,
                2 * (
                    Fstar(ld0, ld1, ld2, kmstar(rm, bm)) 
                    + F(ld0, ld1, ld2, km(rm, bm), rm, bm, True)
                ) * of0
            ), 0.0)
        ),
        lambda: jax.lax.cond(
            bm > 1 + rm, 
            lambda: 1.0, #A 
            lambda: 2 * (
                Fstar(ld0, ld1, ld2, jnp.pi - kmstar(rm, bm))
                - F(ld0, ld1, ld2, km(rm, bm), rm, bm, True)
            ) * of0 #B
        ),
        lambda: 2 * (
            Fstar(ld0, ld1, ld2, jnp.pi - kpstar(rp, bp))
            - F(ld0, ld1, ld2, kp(rp, bp), rp, bp, True)
        ) * of0, #C
        lambda: jax.lax.cond(
            bm + rm <= 1, 
            lambda: jax.lax.cond(
                bpm + rm < rp, 
                lambda: (
                    f0 - 2 * Fcomplete(ld0, ld1, ld2, 0.0, rp, bp, True)
                ) * of0, #D 
                lambda: (
                    f0 
                    - Arc(
                        ld0, ld1, ld2,
                        phipp(theta, rp, rm, bpm), 
                        phipm(theta, rp, rm, bpm), 
                        rp, bp, False, False
                    )
                    - Arc(
                        ld0, ld1, ld2,
                        phimp(theta, rp, rm, bp, bpm),
                        phimm(theta, rp, rm, bp, bpm), 
                        rm, bm, False, False
                    )
                ) * of0 #E
            ), 
            lambda: (
                2 * Fstar(ld0, ld1, ld2, jnp.pi - kmstar(rm, bm))
                - Arc(
                    ld0, ld1, ld2, 
                    -km(rm, bm), 
                    phimm(theta, rp, rm, bp, bpm),
                    rm, bm, True, False
                )
                - Arc(
                    ld0, ld1, ld2, 
                    phimp(theta, rp, rm, bp, bpm),
                    km(rm, bm),
                    rm, bm, False, True
                )
                - Arc(
                    ld0, ld1, ld2,
                    phipp(theta, rp, rm, bpm),
                    phipm(theta, rp, rm, bpm),
                    rp, bp, False, False
                )
            ) * of0 #F
        ),
        lambda: jax.lax.cond(
            bpm + rm < rp, 
            lambda: 2 * (
                Fstar(
                    ld0, ld1, ld2, 
                    jnp.pi - kpstar(rp, bp),
                )
                - F(
                    ld0, ld1, ld2, 
                    kp(rp, bp), 
                    rp, bp, True
                )
            ) * of0, #G 
            lambda: (
                2 * Fstar(
                    ld0, ld1, ld2, jnp.pi - kpstar(rp, bp)
                )
                - Arc(
                    ld0, ld1, ld2, 
                    -kp(rp, bp),
                    phipm(theta, rp, rm, bpm),
                    rp, bp, True, False
                )
                - Arc(
                    ld0, ld1, ld2,
                    phipp(theta, rp, rm, bpm),
                    kp(rp, bp),
                    rp, bp, False, True
                )
                - Arc(
                    ld0, ld1, ld2, 
                    phimp(theta, rp, rm, bp, bpm),
                    phimm(theta, rp, rm, bp, bpm),
                    rm, bm, False, False
                )
            ) * of0 #H
        ),
        lambda: 2 * (
            Fstar(
                ld0, ld1, ld2, jnp.pi - kpstar(rp, bp)
            )
            - F(
                ld0, ld1, ld2, 
                kp(rp, bp),
                rp, bp, True
            )
        ) * of0, #I
        lambda: jax.lax.cond(
            jnp.abs(phipm(theta, rp, rm, bpm)) > kp(rp, bp),
            lambda: 2 * (
                Fstar(
                    ld0, ld1, ld2,
                    jnp.pi - kpstar(rp, bp)
                )
                - F(
                    ld0, ld1, ld2, 
                    kp(rp, bp), 
                    rp, bp, True
                )
            ) * of0, #J
            lambda: (
                2 * Fstar(
                    ld0, ld1, ld2,
                    jnp.pi - kpstar(rp, bp),
                )
                - Arc(
                    ld0, ld1, ld2, 
                    -kp(rp, bp),
                    phipm(theta, rp, rm, bpm),
                    rp, bp, True, False
                )
                - Arc(
                    ld0, ld1, ld2,
                    phipp(theta, rp, rm, bpm),
                    kp(rp, bp),
                    rp, bp, False, True
                )
                - Arc(
                    ld0, ld1, ld2, 
                    phimp(theta, rp, rm, bp, bpm),
                    phimm(theta, rp, rm, bp, bpm),
                    rm, bm, False, False
                )
            ) * of0 #K
        ),
        lambda: jax.lax.cond(
            (bp - rp) <= (bm - rm), 
            lambda: (
                2 * Fstar(
                    ld0, ld1, ld2, jnp.pi - kmstar(rm, bm)
                )
                - Arc(
                    ld0, ld1, ld2, 
                    -km(rm, bm), 
                    phimm(theta, rp, rm, bp, bpm),
                    rm, bm, True, False
                )
                - Arc(
                    ld0, ld1, ld2,
                    phimp(theta, rp, rm, bp, bpm),
                    km(rm, bm),
                    rm, bm, False, True
                )
                - Arc(
                    ld0, ld1, ld2, 
                    phipp(theta, rp, rm, bpm),
                    phipm(theta, rp, rm, bpm),
                    rp, bp, False, False
                )
            ) * of0, #L 
            lambda: 2 * (
                Fstar(
                    ld0, ld1, ld2, jnp.pi - kmstar(rm, bm)
                )
                - F(
                    ld0, ld1, ld2,
                    km(rm, bm),
                    rm, bm, True
                )
            ) * of0 #M
        ),
        lambda: jax.lax.cond(
            phipp(theta, rp, rm, bpm) * phipm(theta, rp, rm, bpm) < 0,
            lambda: 0.0, # no flux
            lambda: 2 * (
                Fstar(
                    ld0, ld1, ld2, 
                    jnp.pi - (kpstar(rp, bp) + kmstar(rm, bm))
                )
                - F(
                    ld0, ld1, ld2, 
                    kp(rp, bp),
                    rp, bp, True
                )
                - F(
                    ld0, ld1, ld2, 
                    km(rm, bm),
                    rm, bm, True
                )
            ) * of0 #N
        ),
        lambda: (
            2 * Fstar(
                ld0, ld1, ld2, 
                jnp.pi - (kpstar(rp, bp) + kmstar(rm, bm))
            )
            - Arc(
                ld0, ld1, ld2, 
                -km(rm, bm),
                -phimp(theta, rp, rm, bp, bpm),
                rm, bm, True, False
            )
            - Arc(
                ld0, ld1, ld2, 
                -phimm(theta, rp, rm, bp, bpm),
                km(rm, bm),
                rm, bm, False, True
            )
            - Arc(
                ld0, ld1, ld2,
                phipp(theta, rp, rm, bpm),
                kp(rp, bp),
                rp, bp, False, True
            )
            - Arc(
                ld0, ld1, ld2,
                -kp(rp, bp),
                phipm(theta, rp, rm, bpm),
                rp, bp, True, False
            )
        ) * of0, #O
        lambda: (
            2 * Fstar(
                ld0, ld1, ld2,
                jnp.pi - 0.5 * (kpstar(rp, bp) + kmstar(rm, bm) + thetapm(bp, bm, bpm))
            )
            - Arc(
                ld0, ld1, ld2,
                -phimm(theta, rp, rm, bp, bpm),
                km(rm, bm),
                rm, bm, False, True
            )
            - Arc(
                ld0, ld1, ld2, 
                -kp(rp, bp),
                phipm(theta, rp, rm, bpm),
                rp, bp, True, False
            )
        ) * of0 #P
    ]
    
    return jax.lax.switch(
        i, outcomes
    )