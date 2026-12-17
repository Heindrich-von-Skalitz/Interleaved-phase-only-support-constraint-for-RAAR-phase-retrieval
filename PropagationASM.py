import numpy as np
import matplotlib.pyplot as plt
import math
import json
import time
import scipy as sp
from numpy import pi
from phaseGenerator import phaseGenerator

def getRad(inp1):
    return (inp1 + np.pi) % (2 * np.pi) - np.pi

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

def propagation(z):
    phase = KKernel * z
    endAabs = sp.fft.ifft2(AStartFT *np.exp(phase*1j), workers=-1)
    return np.abs(endAabs)

def lenPhaseModulation(d, n, R):
    """
    平凸球面(聚焦)透镜的相位调制。

    参数
    ----
    d : float   透镜中心厚度 (与 x、y 同单位)
    n : float   透镜材料折射率
    R : float   球面曲率半径

    返回
    ----
    phase : ndarray (N, N)
        与 Xm/Ym 同形状的相位分布。孔径外相位为 0，
        孔径内 phi(r) = -k (n-1) * sag(r)，sag(r)=R-sqrt(R^2-r^2)。

    说明
    ----
    孔径直径由 d 和 R 的几何关系自动计算: D = 2*sqrt(d*(2R-d))。
    当 d > R 时(超过半球极限)，取有效厚度 d_eff = R，
    孔径直径封顶为 2R，即“塞一个半球”。
    """
    # 半球极限：球冠矢高不能超过 R
    d_eff = min(d, R)

    # 孔径半径：sag(r_max) = d_eff  =>  r_max^2 = d_eff*(2R - d_eff)
    r_ap2 = d_eff * (2.0 * R - d_eff)
    r_ap2 = max(r_ap2, 0.0)                     # 数值保护

    r2 = Xm ** 2 + Ym ** 2
    phase = np.zeros_like(r2)

    # 只在孔径内计算相位；同时保证 sqrt 内部非负
    mask = r2 <= r_ap2
    arg  = np.maximum(R**2 - r2[mask], 0.0)    # 防浮点负值
    sag  = d_eff - R + np.sqrt(arg)
    phase[mask] = k * (n-1) * sag

    # 可选：方便调试
    # print(f"[lens] d={d}, R={R}, d_eff={d_eff}, D={2*np.sqrt(r_ap2):.3f}")
    return phase

def sqrR(yinp,yinptarg):
    ss_res = np.sum((yinp - yinptarg) ** 2)
    ss_tot = np.sum((yinptarg - np.mean(yinptarg)) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return 1-ss_res/ss_tot

def noise(intens, SNR=100.0, seed=None, mode='gaussian',
          peak_photons=None, bg=0.0, read_noise=0.0, clip=False):
    """
    intens       : Intensity
    SNR          : Signal Noise Ratio, sum(I**2)/sum(n**2)
    seed         : Seed of Random Noise
    mode         : 'gaussian', 'poisson', 'both'
    peak_photons : Photons for Poisson, if None then SNR**2
    bg           : Background
    read_noise   : Read Noise RMS(Number of Electrons)
    clip         : Result must >= 0
    """
    I = np.array(intens, dtype=np.float64, copy=True)

    if SNR is None or not np.isfinite(SNR) or SNR <= 0 or I.size == 0:
        return I

    rng = np.random.default_rng(seed)
    P = np.sum(I ** 2)
    if P <= 0:
        return I

    #Gaussian
    if mode == 'gaussian':
        sigma = np.sqrt(P / (float(SNR) * I.size))
        out = I + sigma * rng.standard_normal(I.shape)

    #Poisson or Poison+Gauss(read)
    else:
        peak = float(np.max(I))
        if peak <= 0:
            return I
        nph = float(SNR) ** 2 if peak_photons is None else float(peak_photons)
        scale = nph / peak
        lam = np.maximum(I, 0.0) * scale + max(float(bg), 0.0) * scale
        if lam.max() > 1e6:
            out = (lam + np.sqrt(lam) * rng.standard_normal(lam.shape)) / scale
        else:
            out = rng.poisson(lam).astype(np.float64) / scale
        if mode == 'both' and read_noise:
            out += rng.standard_normal(I.shape) * (float(read_noise) / scale)

    return np.maximum(out, 0.0) if clip else out

def main(randSeed=None, SNR=None, NoiseSeed = None):
    global KKernel, AStartFT, Xm, Ym, k
    N = 1024
    z = [1*1E3,5*1E3,10*1E3,15*1E3]           #mm  [1] for Training, [0][2][3] for Testing
    wl = 0.650          #um
    k = 2*pi/wl         #um-1

    x0 = -2 *1E3     #mm
    y0 = -2 *1E3     #mm
    x1 = 2 *1E3      #mm
    y1 = 2 *1E3      #mm
    x = np.linspace(x0, x1, N)
    y = np.linspace(y0, y1, N)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    Xm, Ym = np.meshgrid(x, y)

    KXm, KYm = np.meshgrid(2 * pi * np.fft.fftfreq(Xm.shape[1], dx), 2 * pi * np.fft.fftfreq(Xm.shape[0], dy))

    #传播核
    #KKernel = k*np.sqrt(1 - (KXm ** 2 + KYm ** 2)/k**2)
    KKernel = k*np.sqrt(np.maximum(0,1 - (KXm ** 2 + KYm ** 2)/k**2))
    #传播核

    rho = 500           #um
    R = 0.001 *1E6        #m
    n = 1.5
    f = R/(n-1)
    if randSeed is None:
        startPhase = lenPhaseModulation(10, n, R)
    else:
        startPhase = phaseGenerator(100,100,10,25,25,0,n,N,k,x=Xm,y=Ym,seed=randSeed)
    Astart = np.exp(-(Xm**2 + Ym**2) / (2 * rho**2))

    if startPhase is not None:
        Astart = Astart * np.exp(1j * startPhase)
    else:
        Astart = Astart
    AStartFT = sp.fft.fft2(Astart , workers=-1)
    Ker = np.empty_like(AStartFT)

    endA = []
    intensEnd = []
    for i in range(len(z)):
        T0 = time.perf_counter()
        t0 = time.perf_counter()
        endA.append(propagation(z[i]))
        maxI = np.abs(np.max(Astart))**2
        energ = np.sum(endA[i]**2) * dx * dy
        t1 = time.perf_counter()
        T1 = time.perf_counter()
        print(f"100% Calculated. Total time used: {T1-T0:.3f}s Speed: {1/(T1-T0):.2f}stp/s ")
        if SNR is not None and NoiseSeed is not None:
            intensEnd.append(noise(np.abs(endA[i]) ** 2,SNR, NoiseSeed+i, mode='both'))
        else:
            intensEnd.append(np.abs(endA[i]) ** 2)

        paint(intensEnd[i],savepath=f'end{z[i]/1E3:.1f}.png',x=x/1e3,y=y/1e3,xlabel='x(mm)',ylabel='y(mm)',title=f"endA z = {z[i]/1E3:.1f}mm", clabel="Intensity (units)")
        print(f"Energy: {(np.sum(np.abs(Astart) ** 2) - np.sum(np.abs(endA[i]) ** 2)) / np.sum(np.abs(Astart) ** 2):.2E}")


    """if SNR is not None and NoiseSeed is not None:
        intensStart = noise(np.abs(Astart) ** 2, SNR, NoiseSeed, mode='both')
    else:
        intensStart = np.abs(Astart) ** 2"""

    intensStart = np.abs(Astart) ** 2

    paint(intensStart,savepath='start.png',x=x/1e3,y=y/1e3,xlabel='x(mm)',ylabel='y(mm)',title=f"start intensity", clabel="Intensity (units)")
    paint(startPhase,savepath='startPhase.png',clabel="Relative Phase (rads)",x=x/1e3,y=y/1e3,xlabel='x(mm)',ylabel='y(mm)',title=f"startPhase")
    paint(getRad(startPhase),savepath='startPhaseRad.png',clabel="Relative Phase (rads)",x=x/1e3,y=y/1e3,xlabel='x(mm)',ylabel='y(mm)',title=f"startPhase in (-π,π]")
    print("Saved!")
    save('params.npz',{'dx':dx, 'dy':dy,'x0':x0,'y0':y0, 'x1':x1, 'y1':y1, 'wl':wl,'z':z,'k':k,'N':N,'start':intensStart,'end':intensEnd})
    save('startPhase.npz',getRad(startPhase))

if __name__ == '__main__':
    main(randSeed=None,SNR=50,NoiseSeed=123456)