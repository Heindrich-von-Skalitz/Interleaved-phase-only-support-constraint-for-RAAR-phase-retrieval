import numpy as np
import matplotlib.pyplot as plt
import math
import json
from log_utils import log_output
import time
import scipy as sp
from scipy.ndimage import gaussian_filter
import torch
from dependency import *
pi = np.pi

def propagation(z):
    phase = KKernel * z
    endAabs = sp.fft.ifft2(AStartFT *np.exp(phase*1j), workers=-1)
    return np.abs(endAabs)


params = load('params.npz')

N = params['N']
z = params['z']
wl = params['wl']
k = params['k']

x0 = params['x0']
y0 = params['y0']
x1 = params['x1']
y1 = params['y1']
x = np.linspace(x0, x1, N)
y = np.linspace(y0, y1, N)
dx = x[1] - x[0]
dy = y[1] - y[0]
Xm, Ym = np.meshgrid(x, y)

startAabs = np.sqrt(params['start'])
endAabs = params['end']
for i in range(len(endAabs)):
    endAabs[i] = np.sqrt(endAabs[i])

KXm, KYm = np.meshgrid(2 * pi * np.fft.fftfreq(Xm.shape[1], dx), 2 * pi * np.fft.fftfreq(Xm.shape[0], dy))

# 传播核
# KKernel = k*np.sqrt(1 - (KXm ** 2 + KYm ** 2)/k**2)
KKernel = k * np.sqrt(np.maximum(0, 1 - (KXm ** 2 + KYm ** 2) / k ** 2))
# 传播核

mode = [[100],[5,100],[5,50],[5,25],[5,15]]
scan = [[0.005,0.87]]
size = 200
mask = size**2 >= Xm**2 + Ym**2
with log_output(prefix='RAAR', log_dir='logs') as log_path:
    print(f'Log File: {log_path}')
    print("Iterations/Error/Time(s)")
    for raarPara in scan:
        for max_it in mode:
            t0 = time.perf_counter()

            if len(max_it) == 1:
                startphi, endphi1, err, A1cal, A2cal, iteration = RAAR_CUDA(startAabs, endAabs[1],
                                                                        {'Xm': Xm, 'Ym': Ym, 'dx': dx, 'dy': dy}, z[1], k,
                                                                        max_iter=max_it[0], constraint=raarPara[0], beta=raarPara[1],
                                                                        maxPatience=None, printBool=True)
            else:
                for i in range(max_it[0]):
                    print(f"Cutting for {i + 1} time")
                    startphi = np.where(mask, startphi, 0)
                    startphi, endphi1, err, A1cal, A2cal, iteration = RAAR_CUDA(startAabs, endAabs[1],
                                                                            {'Xm': Xm, 'Ym': Ym, 'dx': dx, 'dy': dy}, z[1],
                                                                            k,
                                                                            max_iter=max_it[1], constraint=raarPara[0], beta=raarPara[1],
                                                                            printBool=True,
                                                                            startPhase=startphi, maxPatience=None)

        startPhase = startphi
        startPhaseCut = np.where(mask, startphi, 0)
        Astart = startAabs * np.exp(1j * startPhaseCut)
        AStartFT = sp.fft.fft2(Astart, workers=-1)
        ATestcal = [propagation(z[0]),propagation(z[1]),propagation(z[2]),propagation(z[3])]

        t1 = time.perf_counter()

        paint(startphi, savepath='startphiRAAR.png', clabel="Phase", title="Start Phase RAAR",
              x=x * 1E-3, y=y * 1E-3, xlabel="x(mm)", ylabel="y(mm)")
        paint(startPhaseCut, savepath='startphiRAARCUT.png', clabel="Phase",
              title="Start Phase RAAR with Mask",
              x=x * 1E-3, y=y * 1E-3, xlabel="x(mm)", ylabel="y(mm)")
        paint(endphi1, savepath='endphiRAAR.png', clabel="Phase",
              title=f"End Phase RAAR z={z[1] / 1E3:.2f}",
              x=x * 1E-3, y=y * 1E-3, xlabel="x(mm)", ylabel="y(mm)")

        paint(np.abs(ATestcal[1]), savepath='A2RAAR.png',
              title=f"endA RAAR z={z[1] / 1E3:.2f}",
              x=x * 1E-3, y=y * 1E-3, xlabel="x(mm)", ylabel="y(mm)")
        paint(np.abs(ATestcal[1] - endAabs[1]), savepath='A2ErrRAAR.png',
              title=f"Error of endA RAAR z={z[1] / 1E3:.2f}",
              x=x * 1E-3, y=y * 1E-3, xlabel="x(mm)", ylabel="y(mm)")

        paint(np.abs(ATestcal[0]), savepath='A3RAAR.png',
              title=f"endA RAAR z={z[0] / 1E3:.2f}",
              x=x * 1E-3, y=y * 1E-3, xlabel="x(mm)", ylabel="y(mm)")
        paint(np.abs(ATestcal[0] - endAabs[0]), savepath='A3ErrRAAR.png',
              title=f"Error of endA RAAR z={z[0] / 1E3:.2f}",
              x=x * 1E-3, y=y * 1E-3, xlabel="x(mm)", ylabel="y(mm)")

        paint(np.abs(ATestcal[2]), savepath='A4RAAR.png',
              title=f"endA RAAR z={z[2] / 1E3:.2f}",
              x=x * 1E-3, y=y * 1E-3, xlabel="x(mm)", ylabel="y(mm)")
        paint(np.abs(ATestcal[2] - endAabs[2]), savepath='A4ErrRAAR.png',
              title=f"Error of endA RAAR z={z[2] / 1E3:.2f}",
              x=x * 1E-3, y=y * 1E-3, xlabel="x(mm)", ylabel="y(mm)")

        paint(np.abs(ATestcal[3]), savepath='A5RAAR.png',
              title=f"endA RAAR z={z[3] / 1E3:.2f}",
              x=x * 1E-3, y=y * 1E-3, xlabel="x(mm)", ylabel="y(mm)")
        paint(np.abs(ATestcal[3] - endAabs[3]), savepath='A5ErrRAAR.png',
              title=f"Error of endA RAAR z={z[3] / 1E3:.2f}",
              x=x * 1E-3, y=y * 1E-3, xlabel="x(mm)", ylabel="y(mm)")

        print(f"RAAR Constraint: {raarPara[0]} RAAR β: {raarPara[1]}")
        print(f"Error of End Field(Train)(z={z[1]*1E-3:.2f}): {np.sum(np.abs(ATestcal[1] - endAabs[1])) / np.sum(endAabs[1]) * 100:.2f}%")
        print(f"sqrR of End Field(Train)(z={z[1]*1E-3:.2f}): 1-{1 - sqrR(endAabs[1], ATestcal[1]):.2E}")
        print(f"Error of End Field 1(z={z[0]*1E-3:.2f}): {np.sum(np.abs(ATestcal[0] - endAabs[0])) / np.sum(endAabs[0]) * 100:.2f}%")
        print(f"sqrR of End Field 1(z={z[0]*1E-3:.2f}): 1-{1-sqrR(endAabs[0], ATestcal[0]):.2E}")
        print(f"Error of End Field 2(z={z[2]*1E-3:.2f}): {np.sum(np.abs(ATestcal[2] - endAabs[2])) / np.sum(endAabs[2]) * 100:.2f}%")
        print(f"sqrR of End Field 2(z={z[2]*1E-3:.2f}): 1-{1-sqrR(endAabs[2], ATestcal[2]):.2E}")
        print(f"Error of End Field 3(z={z[3]*1E-3:.2f}): {np.sum(np.abs(ATestcal[3] - endAabs[3])) / np.sum(endAabs[3]) * 100:.2f}%")
        print(f"sqrR of End Field 3(z={z[3]*1E-3:.2f}): 1-{1-sqrR(endAabs[3], ATestcal[3]):.2E}")