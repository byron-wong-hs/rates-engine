import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

from ..curves import YieldCurve

class HullWhite:
  def __init__(self, curve: YieldCurve, a: float, sigma: float):
    self.curve = curve
    self.a = float(a)
    self.sigma = float(sigma)

  def theta(self, t_grid):
    inst_forward_curve = self.curve.inst_forward_rates(t_grid)
    forward_derivative_curve = self.curve.forward_derivative(t_grid)
    theta = forward_derivative_curve + self.a*inst_forward_curve + (self.sigma**2)*(1-np.exp(-2*self.a*t_grid))/(2*self.a)
    return theta

  def simulate_hw(self, tenure_grid, sims = 1000, seed = 42):
    rng = np.random.default_rng(seed)
    hw_curve = np.zeros((sims, len(tenure_grid)))
    theta = self.theta(tenure_grid)
    r0 = float(self.curve.inst_forward_rates(tenure_grid[0])[0])
    hw_curve[:,0] = r0

    for i in range(1, len(tenure_grid)):
      dt = tenure_grid[i] - tenure_grid[i-1]
      z = rng.standard_normal(sims)
      dr = (theta[i-1]-self.a*hw_curve[:,i-1])*dt + self.sigma*z*np.sqrt(dt)
      hw_curve[:,i] = hw_curve[:,i-1] + dr

    return hw_curve

  def price_put_bond_hw(self, S, T, K):
    P_0_S = np.exp(self.curve.eval([0,S], self.curve.hw_tenure, self.curve.a, self.curve.b, self.curve.c, self.curve.d)[1])
    P_0_T = np.exp(self.curve.eval([0,T], self.curve.hw_tenure, self.curve.a, self.curve.b, self.curve.c, self.curve.d)[1])

    B = (1 - np.exp(-self.a*(T-S)))/self.a

    sigma_p = B*self.sigma*np.sqrt((1-np.exp(-2*self.a*S))/(2*self.a))

    h = (1/sigma_p) * np.log(P_0_T/(K*P_0_S)) + sigma_p/2

    price = K*P_0_S*norm.cdf(-h+sigma_p) - P_0_T*norm.cdf(-h)

    return price

  def price_zcb_hw(self, S, pay_dates, r_exp):
    P_0_S = np.exp(self.curve.eval([0,S], self.curve.hw_tenure, self.curve.a, self.curve.b, self.curve.c, self.curve.d)[-1])
    P_0_T = np.exp(self.curve.eval(pay_dates, self.curve.hw_tenure, self.curve.a, self.curve.b, self.curve.c, self.curve.d))

    B = (1-np.exp(-self.a*(pay_dates-S)))/self.a
    A = np.exp(np.log(P_0_T/P_0_S)+B*self.curve.inst_forward_rates([S])-
    ((self.sigma**2)/(4*self.a))*(1-np.exp(-2*self.a*S))*B**2)

    return A*(np.exp(-B*r_exp))

  def jamshidian_decomposition(self, S, T, K, freq, is_payer):
    par_swap_rate, pay_dates, annuity = self.curve.fwd_swap_rate(S, T, freq)
    dt_pay = 1/freq
    cashflows = np.full(len(pay_dates), dt_pay*K)
    cashflows[-1] += 1
    r_star = brentq(
          lambda r: np.sum(cashflows * self.price_zcb_hw(S, pay_dates, r)) - 1.0,
          -0.80, 2.00, xtol=1e-13
      )
    strikes_k = self.price_zcb_hw(S, pay_dates, r_star)

    payer_price = sum(
        cf*self.price_put_bond_hw(S, float(Ti), float(Ki))
    for cf, Ti, Ki in zip(cashflows, pay_dates, strikes_k))

    payer_price = payer_price if is_payer else payer_price - annuity*(par_swap_rate - K)

    return payer_price

  def implied_volatility(self, V, S, T, K, annuity, is_payer):
    par_swap_rate, pay_dates, _ = self.curve.fwd_swap_rate(S, T, 2)
    w = 1 if is_payer else -1

    def obj(vol):
      d = w*(par_swap_rate-K)/(vol*(S**0.5))
      cdf_d = norm.cdf(d)
      pdf_d = norm.pdf(d)
      return V-(annuity*
                    (w*(par_swap_rate-K)*cdf_d+vol*(S**0.5)*pdf_d)
                    )

    implied_vol = brentq(
                obj, 1e-7, 0.5, xtol = 1e-13)

    return implied_vol

  @classmethod
  def calibrate(cls, curve: YieldCurve, market_data, x0=(0.10, 0.01)):
    def residual(params):
      a, sigma = params
      model = cls(curve, a, sigma)
      return [model.price_put_bond_hw(S, T, K) - px for S, T, K, px in market_data]

    result = least_squares(
        residual,
        x0=list(x0),
        bounds=([1e-4, 1e-5], [2.0, 0.50]),
    )
    a, sigma = result.x
    return cls(curve, a, sigma)
