
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

def bachelier_price(F, K, T, sigma, An, is_payer):
  w = 1 if is_payer else -1
  d = w*(F-K)/(sigma*np.sqrt(T))
  cdf_d = norm.cdf(d)
  pdf_d = norm.pdf(d)
  return An*(w*(F-K)*cdf_d+sigma*np.sqrt(T)*pdf_d)

class NormalSABR:
    """Normal SABR (beta = 0) volatility smile model."""

    def __init__(self, alpha: float, rho: float, nu: float):
      self.alpha = float(alpha)
      self.rho = float(rho)
      self.nu = float(nu)

    def sabr_vol(self, F, K, T):
      vol = np.zeros(len(K))
      for i in range(len(K)):
        if abs(F-K[i]) < 1e-10 or self.nu < 1e-8:
          vol[i] = self.alpha*(1+T*(self.nu**2)*(2-3*self.rho**2)/(24))
        else :
          zeta = (self.nu/self.alpha) * (F-K[i])
          x_zeta = np.log((np.sqrt(1-2*self.rho*zeta+zeta**2)+zeta-self.rho)/(1-self.rho))
          vol[i] = self.alpha*(zeta/x_zeta)*(1+T*(self.nu**2)*(2-3*self.rho**2)/(24))
      return vol

    def implied_density(self, F, T, k_grid):
      """Breeden-Litzenberger risk-neutral density: f(K) = d2C/dK2."""
      dk = float(np.diff(k_grid)[0])
      vol_dense = self.sabr_vol(F, k_grid, T)
      call_prices = bachelier_price(F, k_grid, T, vol_dense, An=1.0, is_payer=True)
      density = (call_prices[2:] - 2.0 * call_prices[1:-1] + call_prices[:-2]) / (dk ** 2)
      return k_grid[1:-1], density

    @classmethod
    def calibrate(cls, F, strikes, T, target_vols, x0=(0.0078, -0.25, 0.40)):

      def residuals(params):
        alpha, rho, nu = params
        model = cls(alpha, rho, nu)
        return (model.sabr_vol(F, strikes, T) - target_vols) * 1e4

      result = least_squares(
          residuals,
          x0=list(x0),
          bounds=([1e-5, -0.999, 1e-5], [0.20, 0.999, 3.0]),
      )
      alpha, rho, nu = result.x
      return cls(alpha, rho, nu)
