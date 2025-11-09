import numpy as np
import matplotlib.pyplot as plt

# =========================
# Vehicle and tire parameters
# =========================
params = {
    'm': 1527.0,
    'Iz': 2400.0,
    'Lw': 1.56,
    'Lf': 1.48,
    'Lr': 1.08,
    'Rw': 0.326,
    'Jw': 1.0,
    'mu': 0.6,
    'C_sigma': 120000.0,
    'C_alpha_f': 8000.0,
    'C_alpha_r': 7000.0,
    'Ix': 900.0,
    'Iy': 1200.0,
    'K_phi': 140000.0,
    'C_phi': 22000.0,
    'K_theta': 150000.0,
    'C_theta': 12000.0,
    'h_cg': 0.55,
    'g': 9.81
}
psi_global = 0.0

# =========================
# Blowout event setup 
# =========================
blowout_time = 5.0
blowout_done = False

def apply_blowout(p, t):
    global blowout_done
    if (not blowout_done) and (t >= blowout_time):
        
        p['mu_fr'] = 0.02
        p['C_alpha_f_fr'] = p['C_alpha_f'] * 1e-3
        p['C_sigma_fr'] = p['C_sigma'] * 1e-3
        p['Fz_fr_scale'] = 0.15
        # Add small yaw-rate disturbance impulse (keeps instability)
        p['yaw_disturbance'] = np.deg2rad(2.0)
        blowout_done = True
        print(f" front-right tire blowout at t = {t:.2f}s")

# =========================
# Dugoff tire model 
# =========================
def dugoff_tire_forces(slip_ratio, slip_angle, mu, Fz, C_sigma, C_alpha):
    Fz = max(Fz, 5.0)
    slip_ratio = np.clip(slip_ratio, -0.9, 0.9)
    alpha = np.clip(slip_angle, -np.deg2rad(20), np.deg2rad(20))
    Fx_d = C_sigma * slip_ratio
    Fy_d = C_alpha * np.tan(alpha)
    denom = 2.0 * np.sqrt((C_sigma * slip_ratio)**2 + (C_alpha * np.tan(slip_angle))**2) + 1e-6
    lam = mu * Fz * (1.0 + slip_ratio) / denom
    f_lambda = (2.0 - lam) * lam if lam < 1.0 else 1.0
    Fx = (Fx_d / (1.0 + slip_ratio)) * f_lambda
    Fy = (Fy_d / (1.0 + slip_ratio)) * f_lambda
    return Fx, Fy

# =========================
# Wheel torques 
# =========================
def wheel_torques(t):
    Td = np.zeros(4)
    Tb = np.zeros(4)
    return Td, Tb

# =========================
# Tire forces with steering + load transfer 
# =========================
def tire_forces(state, p, Fz_wheels_guess, delta):
    vx = state[0]; vy = state[1]; psi_dot = state[2]
    w_fl, w_fr, w_rl, w_rr = state[7], state[8], state[9], state[10]
    vx_safe = vx if abs(vx) > 0.5 else 0.5
    sigma_fl = (p['Rw'] * w_fl - vx_safe) / vx_safe
    sigma_fr = (p['Rw'] * w_fr - vx_safe) / vx_safe
    sigma_rl = (p['Rw'] * w_rl - vx_safe) / vx_safe
    sigma_rr = (p['Rw'] * w_rr - vx_safe) / vx_safe
    alpha_f = np.arctan2(vy + p['Lf'] * psi_dot, vx_safe) - delta
    alpha_r = np.arctan2(vy - p['Lr'] * psi_dot, vx_safe)
    max_alpha = np.deg2rad(12.0)
    alpha_f = np.clip(alpha_f, -max_alpha, max_alpha)
    alpha_r = np.clip(alpha_r, -max_alpha, max_alpha)

    l = p['Lf'] + p['Lr']
    Fz_front_static = p['m'] * p['g'] * (p['Lr'] / l)
    Fz_rear_static  = p['m'] * p['g'] * (p['Lf'] / l)

    a_y_est = (-vx * psi_dot)
    lat_transfer = (p['m'] * a_y_est * p['h_cg']) / p['Lw']

    Fz_fl = 0.5 * Fz_front_static - 0.5 * lat_transfer
    Fz_fr = 0.5 * Fz_front_static + 0.5 * lat_transfer
    Fz_rl = 0.5 * Fz_rear_static - 0.5 * lat_transfer
    Fz_rr = 0.5 * Fz_rear_static + 0.5 * lat_transfer

    
    Fz_fr = Fz_fr * p.get('Fz_fr_scale', 1.0)

    
    Fz_fl = max(Fz_fl, 5.0)
    Fz_fr = max(Fz_fr, 5.0)
    Fz_rl = max(Fz_rl, 5.0)
    Fz_rr = max(Fz_rr, 2.0)

    Fxfl, Fyfl = dugoff_tire_forces(sigma_fl, alpha_f, p['mu'], Fz_fl, p['C_sigma'], p['C_alpha_f'])
    Fxfr, Fyfr = dugoff_tire_forces(sigma_fr, alpha_f, p['mu'], Fz_fr, p['C_sigma'], p['C_alpha_f'])
    Fxrl, Fyrl = dugoff_tire_forces(sigma_rl, alpha_r, p['mu'], Fz_rl, p['C_sigma'], p['C_alpha_r'])

    mu_rr = p.get('mu_rr', p['mu'])
    C_sigma_rr = p.get('C_sigma_rr', p['C_sigma'])
    C_alpha_r_rr = p.get('C_alpha_r_rr', p['C_alpha_r'])
    Fxrr, Fyrr = dugoff_tire_forces(sigma_rr, alpha_r, mu_rr, Fz_rr, C_sigma_rr, C_alpha_r_rr)

   
    if blowout_done:
        Fyrr = 0.05 * Fyrr

    return Fxfl, Fxfr, Fxrl, Fxrr, Fyfl, Fyfr, Fyrl, Fyrr

# =========================
# Vehicle dynamics (open loop) 
# =========================
def vehicle_dynamics(state, t, p, delta):
    vx, vy, psi_dot = state[0], state[1], state[2]
    phi, phi_dot = state[3], state[4]
    theta, theta_dot = state[5], state[6]
    w_fl, w_fr, w_rl, w_rr = state[7], state[8], state[9], state[10]
    m, Iz, Lw, Lf, Lr, Rw = p['m'], p['Iz'], p['Lw'], p['Lf'], p['Lr'], p['Rw']
    Ix, Iy, K_phi, C_phi, g = p['Ix'], p['Iy'], p['K_phi'], p['C_phi'], p['g']

    Fxfl, Fxfr, Fxrl, Fxrr, Fyfl, Fyfr, Fyrl, Fyrr = tire_forces(state, p, None, delta)

    Fx_total = Fxfl + Fxfr + Fxrl + Fxrr
    Fy_total = Fyfl + Fyfr + Fyrl + Fyrr

    Mz = p['Lf'] * (Fyfl + Fyfr) - p['Lr'] * (Fyrl + Fyrr)

   
    
    if not blowout_done:
        lateral_v_damping = 2.5   
        yaw_damping = 1.5         
    else:
        lateral_v_damping = 1.2   
        yaw_damping = 0.05       

    dvx = (Fx_total + m * vy * psi_dot) / m - 0.05 * vx
    dvy = (Fy_total - m * vx * psi_dot) / m - lateral_v_damping * vy
    dpsi_dot = Mz / Iz - yaw_damping * psi_dot

   
    if blowout_done and 'yaw_disturbance' in p:
        dpsi_dot += p['yaw_disturbance']
        p.pop('yaw_disturbance', None)

    roll_moment = -m * dvy * p['h_cg'] - C_phi * phi_dot - K_phi * phi
    phi_ddot = roll_moment / Ix
    theta_ddot = (-m * dvx * p['h_cg'] - p['C_theta'] * theta_dot - p['K_theta'] * theta) / Iy

    Td, Tb = wheel_torques(t)
    dw_fl = dw_fr = dw_rl = dw_rr = 0.0

    deriv = np.array([dvx, dvy, dpsi_dot, phi_dot, phi_ddot, theta_dot, theta_ddot, dw_fl, dw_fr, dw_rl, dw_rr])
    return deriv, np.array([dvx, dvy])

# =========================
# SMC Controller 
# =========================
Iz_default = params['Iz']
lam = 2.0
F = 10.0
eta = 1.0
T_limit = 3000.0

def smc_sign(psi, r, psi_ref, r_ref,
             psi_ref_dot=0.0, r_ref_dot=0.0,
             f_hat=0.0, 
             Iz=Iz_default,
             lam_val=lam, F_val=F, eta_val=eta,
             T_max=T_limit):
    e_r = r - r_ref
    e_psi = psi - psi_ref
    s = e_r + lam_val * e_psi
    sgn_s = np.sign(s) if abs(s) > 0.0 else 0.0
    T = -Iz * (f_hat + lam_val * e_r + (F_val + eta_val) * sgn_s
               - r_ref_dot + lam_val * psi_ref_dot)
    T = float(np.clip(T, -T_max, T_max))
    return T

# =========================
# Vehicle dynamics WITH SMC 
# =========================
def vehicle_dynamics_with_smc(state, t, p, delta=0.0):
    vx, vy, psi_dot = state[0], state[1], state[2]
    phi, phi_dot = state[3], state[4]
    theta, theta_dot = state[5], state[6]
    w_fl, w_fr, w_rl, w_rr = state[7], state[8], state[9], state[10]
    m, Iz, Lw, Lf, Lr, Rw = p['m'], p['Iz'], p['Lw'], p['Lf'], p['Lr'], p['Rw']
    Ix, Iy, K_phi, C_phi, g = p['Ix'], p['Iy'], p['K_phi'], p['C_phi'], p['g']

    
    global psi_global
    psi = psi_global

    
    r_ref = np.deg2rad(10.0)        # desired yaw rate (10°/s) 
    psi_ref = r_ref * t                    
    T_smc = smc_sign(psi, psi_dot, psi_ref, r_ref)    

    
    Fxfl, Fxfr, Fxrl, Fxrr, Fyfl, Fyfr, Fyrl, Fyrr = tire_forces(state, p, None, delta)

    Fx_total = Fxfl + Fxfr + Fxrl + Fxrr
    Fy_total = Fyfl + Fyfr + Fyrl + Fyrr

    Mz = p['Lf'] * (Fyfl + Fyfr) - p['Lr'] * (Fyrl + Fyrr)

    
    Mz += T_smc    

   
    if not blowout_done:
        lateral_v_damping = 2.5
        yaw_damping = 1.5
    else:
        lateral_v_damping = 1.2
        yaw_damping = 0.05

    dvx = (Fx_total + m * vy * psi_dot) / m - 0.05 * vx
    dvy = (Fy_total - m * vx * psi_dot) / m - lateral_v_damping * vy
    dpsi_dot = Mz / Iz - yaw_damping * psi_dot

    
    if blowout_done and 'yaw_disturbance' in p:
        dpsi_dot += p['yaw_disturbance']
        p.pop('yaw_disturbance', None)

    roll_moment = -m * dvy * p['h_cg'] - C_phi * phi_dot - K_phi * phi
    phi_ddot = roll_moment / Ix
    theta_ddot = (-m * dvx * p['h_cg'] - p['C_theta'] * theta_dot - p['K_theta'] * theta) / Iy

    Td, Tb = wheel_torques(t)
    dw_fl = dw_fr = dw_rl = dw_rr = 0.0

    deriv = np.array([dvx, dvy, dpsi_dot, phi_dot, phi_ddot, theta_dot, theta_ddot, dw_fl, dw_fr, dw_rl, dw_rr])
    return deriv, np.array([dvx, dvy])

# =========================
# Simulation setup (T_end, dt, t)
# =========================
T_end = 20.0
dt = 0.001
t = np.arange(0, T_end, dt)

# -------------------------
# steering input 
# -------------------------
def delta_input(ti, mode):
    if mode == 'step':
        return np.deg2rad(10.0) if ti > 1.0 else 0.0
    elif mode == 'sine':
        return np.deg2rad(5.0) * np.sin(2*np.pi*0.5*ti)
    else:
        return 0.0

# =========================
# Reset blowout (open loop)
# =========================
blowout_done = False
for k in ['mu_fr','C_alpha_f_fr','C_sigma_fr','Fz_fr_scale','yaw_disturbance']:
    params.pop(k, None)

state_nc = np.zeros(11)
state_nc[0] = 13.89
state_nc[7:11] = state_nc[0] / params['Rw']
states_nc, acc_nc = [], []

for ti in t:
    apply_blowout(params, ti)                  
    deriv, acc = vehicle_dynamics(state_nc, ti, params, 0.0)
    state_nc += deriv * dt
    states_nc.append(state_nc.copy())
    acc_nc.append(acc.copy())
states_nc, acc_nc = np.array(states_nc), np.array(acc_nc)

# =========================
# Reset blowout (SMC)
# =========================
blowout_done = False
for k in ['mu_fr','C_alpha_f_fr','C_sigma_fr','Fz_fr_scale','yaw_disturbance']:
    params.pop(k, None)

state_c = np.zeros(11)
state_c[0] = 13.89
state_c[2] = 0.5  # initial yaw rate error (as in SECOND code)
state_c[7:11] = state_c[0] / params['Rw']
states_c, acc_c = [], []
psi_global = 0.0

for ti in t:
    apply_blowout(params, ti)                  
    deriv, acc = vehicle_dynamics_with_smc(state_c, ti, params, 0.0)  
    state_c += deriv * dt
    psi_global += state_c[2] * dt   
    states_c.append(state_c.copy())
    acc_c.append(acc.copy())
states_c, acc_c = np.array(states_c), np.array(acc_c)

# =========================
# include blowout in those runs as well
# =========================
def simulate_no_control_input(mode):
    global blowout_done
    blowout_done = False
    for k in ['mu_fr','C_alpha_f_fr','C_sigma_fr','Fz_fr_scale','yaw_disturbance']:
        params.pop(k, None)

    state = np.zeros(11)
    state[0] = 13.89
    state[7:11] = state[0] / params['Rw']
    states, accs = [], []
    for ti in t:
        apply_blowout(params, ti)
        delta = delta_input(ti, mode)
        deriv, acc = vehicle_dynamics(state, ti, params, delta)
        state += deriv * dt
        states.append(state.copy())
        accs.append(acc.copy())
    return np.array(states), np.array(accs)

states_nc_step, acc_nc_step = simulate_no_control_input('step')
states_nc_sin, acc_nc_sin = simulate_no_control_input('sine')

# =========================
# Plot results 
# =========================
psi_dot_nc, psi_dot_c = states_nc[:, 2], states_c[:, 2]
phi_nc, phi_c = states_nc[:, 3], states_c[:, 3]
theta_nc, theta_c = states_nc[:, 5], states_c[:, 5]
ay_nc, ay_c = acc_nc[:, 1], acc_c[:, 1]

psi_dot_step, psi_dot_sin =  states_nc_step[:,2], states_nc_sin[:,2]
phi_step, phi_sin = states_nc_step[:,3], states_nc_sin[:,3]
theta_step, theta_sin = states_nc_step[:,5], states_nc_sin[:,5]
ay_step, ay_sin = acc_nc_step[:,1], acc_nc_sin[:,1]

plt.figure(figsize=(12,14))

#Lateral acceleration
plt.subplot(4,1,1)
plt.plot(t, ay_nc, label='open loop (base)')
plt.plot(t, ay_step, label='open loop (step)')
plt.plot(t, ay_sin, label='open loop (sine)')
plt.plot(t, ay_c, label='SMC')
plt.axvline(x=blowout_time, color='r', linestyle='--', label='Blowout')
plt.ylabel('a_y (m/s²)')
plt.legend(); plt.grid(True)

#Roll
plt.subplot(4,1,2)
plt.plot(t, np.rad2deg(phi_nc), label='open loop (base)')
plt.plot(t, np.rad2deg(phi_step), label='open loop (step)')
plt.plot(t, np.rad2deg(phi_sin), label='open loop (sine)')
plt.plot(t, np.rad2deg(phi_c), label='SMC')
plt.axvline(x=blowout_time, color='r', linestyle='--')
plt.ylabel('Roll (deg)')
plt.legend(); plt.grid(True)

#Pitch
plt.subplot(4,1,3)
plt.plot(t, np.rad2deg(theta_nc), label='open loop (base)')
plt.plot(t, np.rad2deg(theta_step), label='open loop (step)')
plt.plot(t, np.rad2deg(theta_sin), label='open loop (sine)')
plt.plot(t, np.rad2deg(theta_c), label='SMC')
plt.axvline(x=blowout_time, color='r', linestyle='--')
plt.ylabel('Pitch (deg)')
plt.legend(); plt.grid(True)

#Yaw rate
plt.subplot(4,1,4)
plt.plot(t, np.rad2deg(psi_dot_nc), label='open loop (base)')
plt.plot(t, np.rad2deg(psi_dot_step), label='open loop (step)')
plt.plot(t, np.rad2deg(psi_dot_sin), label='open loop (sine)')
plt.plot(t, np.rad2deg(psi_dot_c), label='SMC')
plt.axvline(x=blowout_time, color='r', linestyle='--')
plt.ylabel('Yaw rate (deg/s)')
plt.xlabel('Time (s)')
plt.legend(); plt.grid(True)

plt.tight_layout()
plt.show()

# =========================
# Yaw angle (integrated)
# =========================
psi_nc = np.cumsum(psi_dot_nc)*dt
psi_step = np.cumsum(psi_dot_step)*dt
psi_sin = np.cumsum(psi_dot_sin)*dt
psi_c = np.cumsum(psi_dot_c)*dt

plt.figure(figsize=(10,6))
plt.plot(t, np.rad2deg(psi_nc), label='Open loop (base)')
plt.plot(t, np.rad2deg(psi_step), label='open loop (step)')
plt.plot(t, np.rad2deg(psi_sin), label='open loop (sine)')
plt.plot(t, np.rad2deg(psi_c), label='SMC')
plt.axvline(x=blowout_time, color='r', linestyle='--')
plt.ylabel('Yaw angle (deg)')
plt.xlabel('Time (s)')
plt.legend(); plt.grid(True)
plt.show()

# =========================
# Trajectory plots (X–Y)
# =========================
def integrate_traj(vx, vy, psi_dot):
    psi = np.cumsum(psi_dot)*dt
    X, Y = [0],[0]
    for i in range(1, len(t)):
        X.append(X[-1] + (vx[i]*np.cos(psi[i]) - vy[i]*np.sin(psi[i]))*dt)
        Y.append(Y[-1] + (vx[i]*np.sin(psi[i]) + vy[i]*np.cos(psi[i]))*dt)
    return np.array(X), np.array(Y)

x_nc, y_nc = integrate_traj(states_nc[:,0], states_nc[:,1], psi_dot_nc)
x_step, y_step = integrate_traj(states_nc_step[:,0], states_nc_step[:,1], psi_dot_step)
x_sin, y_sin = integrate_traj(states_nc_sin[:,0], states_nc_sin[:,1], psi_dot_sin)
x_c, y_c = integrate_traj(states_c[:,0], states_c[:,1], psi_dot_c)

plt.figure(figsize=(8,6))
plt.plot(x_nc, y_nc, label='open loop (base)')
plt.plot(x_step, y_step, label='open loop (step)')
plt.plot(x_sin, y_sin, label='open loop (sine)')
plt.plot(x_c, y_c, label='SMC')
plt.xlabel('X position (m)')
plt.ylabel('Y position (m)')
plt.title('Vehicle Trajectories')
plt.legend(); plt.grid(True)
plt.axis('equal')
plt.show()
