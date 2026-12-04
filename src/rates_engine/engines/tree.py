
import numpy as np
from scipy.optimize import brentq

from ..models.hull_white import HullWhite

class TrinomialTree:
  def __init__(self, hw: HullWhite, T_max: float, n_steps: int = 12):
    self.hw = hw
    self.a = hw.a
    self.sigma = hw.sigma
    self.T_max = float(T_max)
    self.N = int(round(T_max * n_steps))
    self.dt = self.T_max / self.N
    self.t_grid = np.linspace(0.0, self.T_max, self.N + 1)

    self.P_mkt = np.exp(hw.curve.eval(self.t_grid, hw.curve.hw_tenure, hw.curve.a, hw.curve.b, hw.curve.c, hw.curve.d))
    self.P_mkt[0] = 1.0

    self.dx = self.sigma * np.sqrt(3.0 * self.dt)
    self.j_max = int(np.ceil(0.184 / (self.a * self.dt)))
    self.max_nodes = min(self.N, self.j_max)
    j_vals = np.arange(-self.max_nodes, self.max_nodes + 1)

    self.Q = np.zeros((self.N + 1, 2 * self.max_nodes + 1))
    self.Q[0, self.max_nodes] = 1.0
    self.alpha = np.zeros(self.N)

    for m in range(self.N):
        weighted_sum = np.sum(self.Q[m] * np.exp(-j_vals * self.dx * self.dt))
        self.alpha[m] = np.log(weighted_sum / self.P_mkt[m + 1]) / self.dt

        j_lim = min(m, self.j_max)
        for j in range(-j_lim, j_lim + 1):
            q_here = self.Q[m, j + self.max_nodes]
            if q_here == 0.0:
                continue
            (k_u, k_m, k_d), (p_u, p_m, p_d) = self.trinomial_branching(j)
            r_node = self.alpha[m] + j * self.dx
            disc_1step = np.exp(-r_node * self.dt)

            self.Q[m + 1, k_u + self.max_nodes] += q_here * p_u * disc_1step
            self.Q[m + 1, k_m + self.max_nodes] += q_here * p_m * disc_1step
            self.Q[m + 1, k_d + self.max_nodes] += q_here * p_d * disc_1step

  def trinomial_branching(self, j):
    eta = j * self.a * self.dt
    eta2 = eta**2

    if j == self.j_max:
      k_u,k_m,k_d = j, j-1, j-2
      p_u = 7.0/6.0 + 0.5 * (eta2 - 3.0 * eta)
      p_m = -1.0/3.0 - eta2 + 2.0 * eta
      p_d = 1.0/6.0 + 0.5 * (eta2 - eta)
    elif j == -self.j_max:
      k_u, k_m, k_d = j+2, j+1, j
      p_u = 1.0/6.0 + 0.5 * (eta2 + eta)
      p_m = -1.0/3.0 - eta2 - 2.0 * eta
      p_d = 7.0/6.0 + 0.5 * (eta2 + 3.0 * eta)
    else:
      k_u,k_m,k_d = j+1, j, j-1
      p_u = 1.0/6.0 + 0.5 * (eta2 - eta)
      p_m = 2.0/3.0 - eta2
      p_d = 1.0/6.0 + 0.5 * (eta2 + eta)

    return (k_u, k_m, k_d), (p_u, p_m, p_d)


  def rollback_one_step(self, V_next, m, oas = 0):
    alpha_m = self.alpha[m]
    V_curr = np.zeros_like(V_next)
    j_lim = min(m, self.j_max)

    for j in range(-j_lim, j_lim + 1):
        (k_u, k_m, k_d), (p_u, p_m, p_d) = self.trinomial_branching(j)
        r_node = alpha_m + j * self.dx + oas
        disc_1step = np.exp(-r_node * self.dt)

        expected_val = (
            p_u * V_next[k_u + self.max_nodes]
            + p_m * V_next[k_m + self.max_nodes]
            + p_d * V_next[k_d + self.max_nodes]
        )
        V_curr[j + self.max_nodes] = disc_1step * expected_val

    return V_curr

  def swaption_price_tree(self, S, T, K, freq, is_payer):

    m_exp = int(round(S/self.dt))
    m_end = int(round((S+T)/self.dt))
    dt_pay = 1/freq

    n_pay = int(round(T)*freq)
    pay_dates = S + np.arange(1, n_pay+1)*dt_pay
    coupon_steps = {int(round(t_p / self.dt)) for t_p in pay_dates}
    V_bond = np.zeros(2 * self.max_nodes + 1)
    j_lim_end = min(m_end, self.j_max)
    V_bond[self.max_nodes - j_lim_end : self.max_nodes + j_lim_end + 1] = 1.0 + K * dt_pay

    for m in range(m_end - 1, m_exp - 1, -1):
      V_bond = self.rollback_one_step(V_bond, m)
      if m in coupon_steps:
          j_lim = min(m, self.j_max)
          V_bond[self.max_nodes - j_lim : self.max_nodes + j_lim + 1] += K * dt_pay

    V_opt = np.zeros_like(V_bond)
    j_lim_exp = min(m_exp, self.j_max)
    active = slice(self.max_nodes - j_lim_exp, self.max_nodes + j_lim_exp + 1)
    if is_payer:
        V_opt[active] = np.maximum(1.0 - V_bond[active], 0.0)
    else:
        V_opt[active] = np.maximum(V_bond[active] - 1.0, 0.0)

    for m in range(m_exp - 1, -1, -1):
        V_opt = self.rollback_one_step(V_opt, m)

    return float(V_opt[self.max_nodes])

  # Callable Bond
  def price_callable_bond_tree(self, maturity, coupon, call_dates, call_price, freq=2, oas=0.0):


      m_end = int(round(maturity / self.dt))
      dt_pay = 1.0 / freq
      n_pay = int(round(maturity * freq))

      pay_dates = np.arange(1, n_pay + 1) * dt_pay
      coupon_steps = {int(round(t_p / self.dt)) for t_p in pay_dates}
      call_steps = {int(round(t_c / self.dt)) for t_c in call_dates}

      V = np.zeros(2 * self.max_nodes + 1)
      j_lim_end = min(m_end, self.j_max)
      V[self.max_nodes - j_lim_end : self.max_nodes + j_lim_end + 1] = 1.0 + coupon * dt_pay

      for m in range(m_end - 1, -1, -1):
          V = self.rollback_one_step(V, m, oas=oas)
          j_lim = min(m, self.j_max)
          active = slice(self.max_nodes - j_lim, self.max_nodes + j_lim + 1)

          if m in call_steps:
              V[active] = np.minimum(V[active], call_price)

          if m in coupon_steps:
              V[active] += coupon * dt_pay

      return float(V[self.max_nodes])

  def solve_oas(self, market_price, maturity, coupon, call_dates, call_price, freq=2):
      return brentq(
          lambda s: self.price_callable_bond_tree(maturity, coupon, call_dates, call_price, freq, oas=s) - market_price,
          -0.05, 0.25, xtol=1e-10
      )

  #Bermudan
  def price_bermudan_swaption_tree(self, T_final, exercise_dates, K, freq=2, is_payer=True):

    m_end = int(round(T_final / self.dt))
    dt_pay = 1.0 / freq
    n_pay = int(round(T_final * freq))

    pay_dates = np.arange(1, n_pay + 1) * dt_pay
    coupon_steps = {int(round(t_p / self.dt)) for t_p in pay_dates}
    exercise_steps = {int(round(t_e / self.dt)) for t_e in exercise_dates}


    V_bond = np.zeros(2 * self.max_nodes + 1)
    V_opt = np.zeros(2 * self.max_nodes + 1)

    j_lim_end = min(m_end, self.j_max)
    V_bond[self.max_nodes - j_lim_end : self.max_nodes + j_lim_end + 1] = 1.0 + K * dt_pay

    for m in range(m_end - 1, -1, -1):
        V_bond = self.rollback_one_step(V_bond, m)
        V_opt = self.rollback_one_step(V_opt, m)

        j_lim = min(m, self.j_max)
        active = slice(self.max_nodes - j_lim, self.max_nodes + j_lim + 1)

        if m in exercise_steps:
            if is_payer:
                exercise_val = np.maximum(1.0 - V_bond[active], 0.0)
            else:
                exercise_val = np.maximum(V_bond[active] - 1.0, 0.0)
            V_opt[active] = np.maximum(V_opt[active], exercise_val)

        if m in coupon_steps and m > 0:
            V_bond[active] += K * dt_pay

    return float(V_opt[self.max_nodes])
