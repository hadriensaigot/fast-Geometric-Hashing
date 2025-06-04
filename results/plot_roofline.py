import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def plot_roofline():
    folder = 'measurments'
    flops_files = sorted([f for f in os.listdir(folder) if f.startswith('flops_mem_') and f.endswith('.csv')])
    bench_files = sorted([f for f in os.listdir(folder) if f.startswith('benchmark-') and f.endswith('.csv')])
    labels = [f.replace('flops_mem_', '').replace('.csv', '') for f in flops_files]
    colors = [
        '#6BAED6',  # light blue – Baseline (old hash map)
        '#FFB380',  # light orange – Baseline (new hash map)
        '#FF7F50',  # coral – Opt1
        '#FF4C4C',  # bright red – Opt2
        '#B22222',  # firebrick – Opt3
        '#3A0F0F'   # maroon – Opt4
    ]

    plt.figure(figsize=(10, 6))
    ax = plt.gca()

    for i, (flops_file, bench_file) in enumerate(zip(flops_files, bench_files)):
        flops_df = pd.read_csv(os.path.join(folder, flops_file))
        bench_df = pd.read_csv(os.path.join(folder, bench_file))

        merged = pd.merge(flops_df, bench_df, on='number-of-points')
        flops = merged['flops']
        memory = merged['memory']
        cycles = merged['cycles']

        flops_per_cycle = flops / cycles
        flops_per_byte = flops / (8 * memory)

        ax.plot(flops_per_byte, flops_per_cycle, 'x-', color=colors[i % len(colors)],
                label=labels[i], linewidth=1, markersize=4)

    # Axes
    ax.set_xscale('log', base=2)
    ax.set_yscale('log', base=2)
    ax.set_xlim(1/16, 4)
    ax.set_ylim(1/256, 32)

    xticks_vals = [1/8, 1/4, 1/2, 1, 2]
    yticks_vals = [1/512,1/256,1/128,1/64,1/32,1/16,1/8,1/4,1/2,1,2,4,8,16,32]
    ax.set_xticks(xticks_vals)
    ax.set_xticklabels(['1/8','1/4','1/2','1','2'])
    ax.set_yticks(yticks_vals)
    ax.set_yticklabels(['1/512','1/256','1/128','1/64','1/32','1/16','1/8','1/4','1/2','1','2','4','8','16','32'])
    ax.tick_params(axis='both', which='minor', bottom=False, top=False, left=False, right=False)

    ax.set_xlabel('Operational Intensity [flops/byte]', fontsize=11)
    ax.set_ylabel('Performance [flops/cycle]', fontsize=11)
    ax.set_title('Roofline Plot', fontsize=11, fontweight='bold')
    ax.grid(True, which='both', axis='both', linestyle='-', linewidth=0.7, color='white')
    ax.set_facecolor('#f0f0f0')

    # Bandwidth lines
    x_vals = np.logspace(np.log2(ax.get_xlim()[0]), np.log2(ax.get_xlim()[1]), 500, base=2)
    bw_lines = [
        (96, 'L1 RW'),
        (64, 'L2 RW'),
        (32, 'L3 RW'),
        (16, 'Memory RW')
    ]

    for bw, label in bw_lines:
        y_vals = bw * x_vals
        ax.plot(x_vals, y_vals, linestyle='--', linewidth=1.0, color='black')
        x_label = x_vals[int(len(x_vals) * 0.05)]  # further left
        y_label = bw * x_label
        ax.text(x_label, y_label, label, fontsize=9, ha='left', va='bottom', rotation=15, color='black')

    # Horizontal performance ceilings
    scalar_perf = 4
    vector_perf = 16
    ax.axhline(scalar_perf, color='black', linestyle='--', linewidth=1)
    ax.axhline(vector_perf, color='black', linestyle='--', linewidth=1)

    ax.text(1.5, scalar_perf * 1.05, '$\pi$ scalar', fontsize=9, ha='left')
    ax.text(1.5, vector_perf * 1.05, '$\pi$ vectorized', fontsize=9, ha='left')

    ax.legend(loc='lower right', fontsize=10, frameon=True)
    plt.tight_layout()
    plt.show()



plot_roofline()