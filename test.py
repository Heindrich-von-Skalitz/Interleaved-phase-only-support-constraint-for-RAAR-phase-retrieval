import os
import sys
import random
import subprocess
import argparse
from pathlib import Path
import PropagationASM  # 导入传播脚本


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-n', '--maxTime', type=int, default=100, help='Times to run，Default 100')
    args = ap.parse_args()

    # 获取当前项目的根目录
    PROJ = Path(__file__).resolve().parent
    root = PROJ / 'runs'
    root.mkdir(parents=True, exist_ok=True)

    # 生成不重复的随机种子
    rng = random.SystemRandom()
    used_seeds = set()
    seeds = []
    noiseseeds = []
    while len(seeds) < args.maxTime:
        s = rng.randrange(1, 2 ** 31 - 1)
        sn = rng.randrange(1, 2 ** 31 - 1)
        if s not in used_seeds:
            used_seeds.add(s)
            seeds.append(s)
            noiseseeds.append(sn)

    print(f"========== Starting Processing. Total seed: {args.maxTime} ==========")

    for i, (seed, sn) in enumerate(zip(seeds, noiseseeds), 1):
        seed_dir = root / f"{seed}_{sn}"
        log_dir = seed_dir / 'logs'
        seed_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{i}/{args.maxTime}] Processing Seed: {seed}, noiseSeed: {sn}")

        # ==========================================
        # 1. 跑传播 (切换目录运行，保证 params.npz 存在正确位置)
        # ==========================================
        print("  -> Propagating...")
        prop_log_path = log_dir / 'Propagation.log'

        old_cwd = os.getcwd()  # 记住当前根目录
        os.chdir(seed_dir)  # 切到种子专属文件夹

        try:
            with open(prop_log_path, 'w', encoding='utf-8') as f:
                old_stdout = sys.stdout
                sys.stdout = f
                PropagationASM.main(randSeed=seed,SNR=50, NoiseSeed = sn)
                sys.stdout = old_stdout
        except Exception as e:
            sys.stdout = old_stdout
            print(f"  [Error] Fail to propagate, Skipping this Seed. Error: {e}")
            os.chdir(old_cwd)
            continue
        finally:
            os.chdir(old_cwd)  # 无论成败，跑完立刻切回根目录

        if not (seed_dir / 'params.npz').exists():
            print("  [Skip] Didn't create params.npz")
            continue

        # ==========================================
        # 2. 跑 RAAR (修复 Windows 编码问题)
        # ==========================================
        print("  -> Doing Phase Retrieval...")
        raar_log_path = log_dir / 'RAAR.log'

        # 强制子进程使用 utf-8 输出，防止 Windows 默认 GBK 导致崩溃
        env = os.environ.copy()
        env['PYTHONIOENCODING'] = 'utf-8'

        # 直接捕获输出，不传文件句柄，彻底避开文件锁和编码问题
        result = subprocess.run(
            [sys.executable, str(PROJ / 'RAAR.py')],
            cwd=str(seed_dir),
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='ignore',  # 兜底，哪怕有乱码也不崩溃
            env=env
        )

        # 将捕获到的标准输出和错误输出写入日志文件
        with open(raar_log_path, 'w', encoding='utf-8') as f:
            f.write(result.stdout)
            if result.stderr:
                f.write("\n=== STDERR ===\n" + result.stderr)

        if result.returncode == 0:
            keep = [l.strip() for l in result.stdout.split('\n')
                    if l.strip().startswith(('Error of End Field', 'sqrR of End Field'))]
            print("  [Finished] Result of Retrieval:")
            for line in keep:
                print(f"      {line}")
        else:
            print(f"  [Failure] Error log: {raar_log_path}")

    print("\n========== All Finished. ==========")


if __name__ == '__main__':
    main()