import numpy as np
import matplotlib.pyplot as plt
import math
import json
from log_utils import log_output
import time
import scipy as sp
from scipy.ndimage import gaussian_filter
import torch
pi=np.pi
def save(fname, obj):
    if isinstance(obj, dict):
        np.savez(fname, **obj)
    else:
        np.savez(fname, data=obj)

def load(fname):
    if fname.endswith('.npz'):
        try:
            loaded = np.load(fname, allow_pickle=True)
            if len(loaded.files) == 1:
                return loaded[loaded.files[0]]
            else:
                return dict(loaded)
        except ValueError:
            return np.loadtxt(fname)
    return np.loadtxt(fname)

def paint(data, x=None, y=None, title='', xlabel='x', ylabel='y', clabel='Intensity', cmap='hot', savepath=None, aspect='equal'):
    # 判断是否传入了物理坐标
    if x is not None and y is not None:
        extent = [x[0], x[-1], y[0], y[-1]]
    else:
        extent = None # 默认使用序号 (0 ~ N-1)

    fig, ax = plt.subplots(figsize=(7, 6))
    # 如果 x, y 为 None，extent 也默认，aspect='auto' 或 'equal' 都可以，这里默认给 'equal' 以保持正方形
    im = ax.imshow(data, cmap=cmap, origin='lower', extent=extent, aspect=aspect)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(clabel)
    plt.tight_layout()
    if savepath:
        while True:
            try:
                fig.savefig(savepath, dpi=150, bbox_inches='tight')
                print(f"Image {savepath} Successfully saved")
                break
            except:
                print(f"Fail to save Image {savepath}, close any process that is using this Image")
                input("Close any process that is using this Image, then press ENTER to continue...\n")
    plt.close(fig)
    return fig, ax

def RAAR(startAabs, endAabs, meshGr, z, k, max_iter=100, tol=1e-5,constraint = 0.1, beta = 0.9, startPhase = None, printBool = False,randomStartphase = False, initialPhase = None, maxPatience = None):
    startT = time.perf_counter()
    A1_abs = startAabs
    A2_abs = endAabs
    max_iter=int(max_iter)
    Xm, Ym = meshGr['Xm'], meshGr['Ym']
    dx, dy = meshGr['dx'], meshGr['dy']

    # 给初始平面赋予随机相位
    if startPhase is None:
        if initialPhase is None:
            phi1 = np.zeros_like(A1_abs)
        else:
            phi1 = initialPhase[0]*np.exp(-(np.sqrt(Xm**2+Ym**2)/initialPhase[1])**initialPhase[2])
    else:
        if randomStartphase:
            phi1 = np.random.rand(*startAabs.shape) * 2 * pi
        else:
            phi1 = startPhase
    E1 = np.exp(1j * phi1)

    # 预计算频域坐标（因为需要提取相位继续迭代，propagation只返回振幅，所以在gs内部使用FFT计算复数场）

    H1 = np.exp(1j * KKernel * z)
    H1_conj = np.conj(H1)

    mask = A1_abs >= constraint * np.max(A1_abs)

    err = []
    maxErr = 1
    initialMaxPatience = maxPatience

    for i in range(max_iter):
        # 1. 计算衍射传播得到 A2tmp
        A1_com = A1_abs* E1
        T = np.where(mask,A1_com,-A1_com)
        A2_com = sp.fft.ifft2(sp.fft.fft2(T, workers=-1) * H1, workers=-1)

        # 误差计算与判断
        err.append(np.sum(np.abs(np.abs(A2_com) - A2_abs)) / np.abs(np.sum(A2_abs)))
        if err[i] < tol:
            break

        if printBool and i % 10 == 0:
            countT = time.perf_counter()
            print(f"{i} {err[i]} {countT - startT:.3f}")

        # 2. 令 A2 = A2abs * exp(1j*arg(A2tmp))，使用距离 -z 计算反传播，得到 A1tmp
        E2 = A2_com / (np.abs(A2_com) + 1e-12)
        A2_com_old = A2_com
        A2_com_new = A2_abs * E2
        A1_com_new = (sp.fft.ifft2(sp.fft.fft2(A2_com_new, workers=-1) * H1_conj, workers=-1)   )

        A1_com_new = 0.5*beta*(2*A1_com_new - T + A1_com) + (1-beta)*A1_com*mask
        # 3. 得到 A1 = A1abs * exp(1j*arg(A1tmp))，更新下一次迭代的相位
        E1 = A1_com_new / (np.abs(A1_com_new) + 1e-12)
        A1_com_new = A1_abs * E1

        if maxPatience is not None:
            if err[i] < maxErr:
                maxErr = err[i]
                bestE1 = E1
                bestE2 = E2
                bestA1 = A1_com_new
                bestA2 = A2_com_new
                besti = i
                bestErr = err[i]
                maxPatience = initialMaxPatience
            else:
                maxPatience -= 1
            if maxPatience <= 0:
                break
        else:
            bestE1 = E1
            bestE2 = E2
            bestA1 = A1_com_new
            bestA2 = A2_com_new
            besti = i
            bestErr = err[i]

    return np.angle(bestE1)*mask, np.angle(bestE2), bestErr, np.abs(bestA1), np.abs(bestA2), besti+1

def RAAR_CUDA(startAabs, endAabs, meshGr, z, k, max_iter=100, tol=1e-5, constraint=0.1, beta=0.9,
              startPhase=None, printBool=False, randomStartphase=False, initialPhase=None,
              maxPatience=None):
    """
    RAAR 的 CUDA 版本，与 numpy 版 RAAR 逐行等价：
      - 形参列表、位置顺序、默认值、返回值完全一致
      - 返回 (startPhi, endPhi, bestErr, A1abs, A2abs, iters)
      - 无可用 CUDA（或未安装 torch）时，原样透传全部参数直接 return RAAR(...)
    依赖模块级全局 KKernel（与 RAAR 相同）。
    """
    # ---------------- 0. 没有 CUDA：直接调用 RAAR ----------------
    _args = (startAabs, endAabs, meshGr, z, k)
    _kw = dict(max_iter=max_iter, tol=tol, constraint=constraint, beta=beta,
               startPhase=startPhase, printBool=printBool, randomStartphase=randomStartphase,
               initialPhase=initialPhase, maxPatience=maxPatience)
    try:
        import torch
        _cuda_ok = torch.cuda.is_available()
    except ImportError:
        return RAAR(*_args, **_kw)
    if not _cuda_ok:
        return RAAR(*_args, **_kw)

    import time
    pi = np.pi
    startT = time.perf_counter()
    dev = torch.device("cuda")

    # 精度跟随输入，接口不变：float32 输入走 complex64，其余走 complex128
    A1_np = np.asarray(startAabs)
    fdt = torch.float32 if A1_np.dtype == np.float32 else torch.float64
    cdt = torch.complex64 if fdt is torch.float32 else torch.complex128

    A1_abs = torch.as_tensor(A1_np, dtype=fdt, device=dev)
    A2_abs = torch.as_tensor(np.asarray(endAabs), dtype=fdt, device=dev)
    max_iter = int(max_iter)

    # 给初始平面赋予随机相位
    if startPhase is None:
        if initialPhase is None:
            phi1 = torch.zeros_like(A1_abs)
        else:
            Xm = torch.as_tensor(np.asarray(meshGr['Xm']), dtype=fdt, device=dev)
            Ym = torch.as_tensor(np.asarray(meshGr['Ym']), dtype=fdt, device=dev)
            phi1 = initialPhase[0] * torch.exp(
                -(torch.sqrt(Xm ** 2 + Ym ** 2) / initialPhase[1]) ** initialPhase[2])
    else:
        if randomStartphase:
            phi1 = torch.rand(A1_abs.shape, dtype=fdt, device=dev) * 2 * pi
        else:
            phi1 = torch.as_tensor(np.asarray(startPhase), dtype=fdt, device=dev)
    E1 = torch.complex(torch.cos(phi1), torch.sin(phi1)).to(cdt)

    # 预计算频域传播核
    KK = torch.as_tensor(np.asarray(KKernel), dtype=fdt, device=dev)
    zt = torch.as_tensor(np.asarray(z), dtype=fdt, device=dev)
    ph = (KK * zt)
    H1 = torch.complex(torch.cos(ph), torch.sin(ph)).to(cdt)
    H1_conj = torch.conj(H1)

    mask = A1_abs >= constraint * torch.max(A1_abs)
    maskf = mask.to(fdt)

    err = []
    maxErr = 1
    patience = initialMaxPatience = maxPatience
    bestE1 = bestE2 = bestA1 = bestA2 = None
    besti, bestErr = -1, float("inf")

    with torch.no_grad():
        for i in range(max_iter):
            # 1. 计算衍射传播得到 A2tmp
            A1_com = A1_abs * E1
            T = torch.where(mask, A1_com, -A1_com)
            A2_com = torch.fft.ifft2(torch.fft.fft2(T) * H1)

            # 误差计算与判断
            e = float((A2_com.abs() - A2_abs).abs().sum() / A2_abs.sum().abs())
            err.append(e)
            if e < tol:
                if besti < 0:                       # 第 0 轮即收敛，补一次 best 以便返回
                    E2 = A2_com * (1.0 / (A2_com.abs() + 1e-12))
                    bestE1, bestE2 = E1, E2
                    bestA1, bestA2 = A1_abs * E1, A2_abs * E2
                    besti, bestErr = i, e
                break

            if printBool and i % 10 == 0:
                torch.cuda.synchronize(dev)
                print(f"{i} {e} {time.perf_counter() - startT:.3f}")

            # 2. 令 A2 = A2abs * exp(1j*arg(A2tmp))，使用距离 -z 计算反传播，得到 A1tmp
            E2 = A2_com * (1.0 / (A2_com.abs() + 1e-12))
            A2_com_new = A2_abs * E2
            A1_com_new = torch.fft.ifft2(torch.fft.fft2(A2_com_new) * H1_conj)

            A1_com_new = 0.5 * beta * (2 * A1_com_new - T + A1_com) + (1 - beta) * A1_com * maskf
            # 3. 得到 A1 = A1abs * exp(1j*arg(A1tmp))，更新下一次迭代的相位
            E1 = A1_com_new * (1.0 / (A1_com_new.abs() + 1e-12))
            A1_com_new = A1_abs * E1

            if maxPatience is not None:
                if e < maxErr:
                    maxErr = e
                    bestE1, bestE2 = E1, E2
                    bestA1, bestA2 = A1_com_new, A2_com_new
                    besti, bestErr = i, e
                    patience = initialMaxPatience
                else:
                    patience -= 1
                if patience <= 0:
                    break
            else:
                bestE1, bestE2 = E1, E2
                bestA1, bestA2 = A1_com_new, A2_com_new
                besti, bestErr = i, e

    if besti < 0:
        raise ValueError("RAAR_CUDA: 一轮有效迭代都没有（检查 max_iter / 误差是否 NaN）")

    torch.cuda.synchronize(dev)

    return (np.angle(bestE1.cpu().numpy()) * mask.cpu().numpy(),
            np.angle(bestE2.cpu().numpy()),
            bestErr,
            bestA1.abs().cpu().numpy(),
            bestA2.abs().cpu().numpy(),
            besti + 1)

def sqrR(yinp,yinptarg):
    ss_res = np.sum((yinp - yinptarg) ** 2)
    ss_tot = np.sum((yinptarg - np.mean(yinptarg)) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return 1-ss_res/ss_tot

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