import pandas as pd
import numpy as np

def bootstrap_zero_curve(par_curve, tenure):
  disc = np.zeros(len(tenure))
  zero_curve = np.zeros(len(tenure))
  sum_df = 0
  for i in range(len(tenure)):
    sum_df = sum(disc)
    coupon = par_curve[i]/2
    d_n = (1-coupon*sum_df)/(coupon+1)
    disc[i] = d_n
    zero_curve[i] = (d_n**(-1/(2*tenure[i]))-1)*2
  return disc, zero_curve

def cubic_spline_interpolation(x,y):
  n = len(x) - 1
  h = np.diff(x)
  A = np.zeros((n+1, n+1))
  D = np.zeros(n+1)
  A[0,0] = 1
  A[n,n] = 1

  for i in range(1,n):
    A[i,i-1] = h[i-1]
    A[i,i] = 2*(h[i]+h[i-1])
    A[i,i+1] = h[i]
    D[i] = 3 *((y[i+1]-y[i])/h[i] - (y[i]-y[i-1])/h[i-1])

  c = np.linalg.solve(A,D)
  a = y[:-1]
  b = np.zeros(n)
  d = np.zeros(n)

  for i in range(n):
    d[i] = (c[i+1] - c[i]) / (3 * h[i])
    b[i] = ((y[i+1] - y[i]) / h[i]) - (h[i] / 3) * (2 * c[i] + c[i+1])

  return a, b, c[:-1], d

def eval(x_val, x_data, a, b, c, d):
  y_val = np.zeros(len(x_val))
  for xi in range (len(x_val)):
    if x_val[xi] >= x_data[-1]:
      idx = len(x_data) - 2
    else:
      idx = np.searchsorted(x_data, x_val[xi]) - 1
      idx = max(0, idx)

    dx = x_val[xi] - x_data[idx]
    val = a[idx] + b[idx]*dx + c[idx]*(dx**2) + d[idx]*(dx**3)
    y_val[xi] = val
  return y_val

class YieldCurve:
    eval = staticmethod(eval)

    def __init__(self, tenors, par_yields):
      self.raw_tenors = np.asarray(tenors, dtype=float)
      self.raw_par_yields = np.asarray(par_yields, dtype=float)

      a_p, b_p, c_p, d_p = cubic_spline_interpolation(self.raw_tenors, self.raw_par_yields)
      n_periods = int(round(2 * self.raw_tenors[-1]))
      self.tenure_grid = np.arange(1, n_periods + 1) / 2.0
      self.par_grid = eval(self.tenure_grid, self.raw_tenors, a_p, b_p, c_p, d_p)

      self.disc, self.zero_curve = bootstrap_zero_curve(self.par_grid, self.tenure_grid)

      self.forward_curve = np.zeros(len(self.tenure_grid))
      self.forward_curve[0] = 2.0 * (1.0 / self.disc[0] - 1.0)
      self.forward_curve[1:] = 2.0 * (self.disc[:-1] / self.disc[1:] - 1.0)

      self.hw_tenure = np.insert(self.tenure_grid, 0, 0.0)
      self.hw_disc = np.insert(self.disc, 0, 1.0)
      self.a, self.b, self.c, self.d = cubic_spline_interpolation(
          self.hw_tenure, np.log(self.hw_disc)
      )

    @classmethod
    def from_csv(cls, filepath="data/yield_curve.csv"):
      data = pd.read_csv(filepath)
      return cls(data["Tenure"].values, data["YTM"].values / 100.0)

    def inst_forward_rates(self, T):
      T = np.atleast_1d(T)
      inst_forward = np.zeros(len(T))

      for i in range(len(T)):
        idx = np.clip(np.searchsorted(self.hw_tenure, T[i], side = "right") - 1, 0, len(self.hw_tenure)-2)
        dx = T[i] - self.hw_tenure[idx]
        inst_forward[i] = - (self.b[idx] + 2*self.c[idx]*dx + 3*self.d[idx]*dx**2)

      return inst_forward

    def forward_derivative(self, T):
      T = np.atleast_1d(T)
      derivative = np.zeros(len(T))

      for i in range(len(T)):
        idx = np.clip(np.searchsorted(self.hw_tenure, T[i], side = "right") - 1, 0, len(self.hw_tenure)-2)
        dx = T[i] - self.hw_tenure[idx]
        derivative[i] = - (2*self.c[idx] + 6*self.d[idx]*dx)

      return derivative

    def fwd_swap_rate(self, S, T, freq):
      dt_pay = 1/freq
      n_pay = int(round(T*freq))
      pay_dates = S + np.arange(1, n_pay+1)*dt_pay

      P_0_S = np.exp(eval([0,S], self.hw_tenure, self.a, self.b, self.c, self.d)[-1])
      P_0_T = np.exp(eval(pay_dates, self.hw_tenure, self.a, self.b, self.c, self.d))

      floating_pv = P_0_S-P_0_T[-1]
      annuity = np.sum(dt_pay*P_0_T)
      par_swap_rate = floating_pv/annuity

      return par_swap_rate, pay_dates, annuity

