import numpy as np

class VortexSheet:
    N: int
    z: list
    dzdt: list
    circulation: float
    sheet_strength: list
    alpha: list
    sheet_str_advect: list
    sheet_str_accel: list
    sheet_str_stretch: list
    def __init__(
        self,
        x_init,
        y_init,
        dxdt_init,
        dydt_init,
        sheet_strength_init
        ):
        if(np.size(x_init) != np.size(y_init)):
            self.N = 0
        else:
            self.N = np.size(x_init)

        self.z = x_init + 1j * y_init
        self.dzdt = dxdt_init + 1j * dydt_init
        self.sheet_strength = sheet_strength_init
        self.alpha = np.zeros(self.N)
        for i in range(self.N):
            self.alpha[i] = i/self.N