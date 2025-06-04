import matplotlib.pyplot as plt
import pandas as pd
import os
import numpy as np

def plot_cycles_vs_grid_size():
    directory = 'measurments'
    data = []

    # Get all CSV files, start with opt0, then the rest (excluding base)
    all_csvs = sorted([f for f in os.listdir(directory) if f.startswith('benchmark') and f.endswith('.csv')])
    csv_files = ['benchmark-opt0.csv'] + [f for f in all_csvs if f != 'benchmark-opt0.csv' and f != 'benchmark-base.csv']

    # Use your labels for the first few, then fallback to filename
    labels = [
        'unordered flat map',  # opt0
        'Opt1',
        'Opt2',
        'Opt3',
        'Opt4'
    ]

    # Colors (cycle if more lines)
    colors = [
        '#6BAED6',  # light blue – Baseline (old hash map)
        '#FFB380',  # light orange – Baseline (new hash map)
        '#FF7F50',  # coral – Opt1
        '#FF4C4C',  # bright red – Opt2
        '#B22222',  # firebrick – Opt3
        '#3A0F0F'   # maroon – Opt4
    ]

    for i, filename in enumerate(csv_files):
        file_path = os.path.join(directory, filename)
        df = pd.read_csv(file_path)
        points = df['number-of-points']
        cycles = df['cycles']
        label = labels[i] if i < len(labels) else filename.replace('.csv', '')
        data.append((label, points, cycles))

    plt.figure(figsize=(9, 6))

    for i, (label, points, cycles) in enumerate(data):
        plt.plot(points, cycles, 'x--', color=colors[i+1 % len(colors)], label=label, linewidth=1, markersize=4)

    plt.xlim(0, 80)
    plt.yscale('log')
    plt.xlabel('Number of Points', fontsize=11, fontweight='normal')
    plt.ylabel('Total Cycles', fontsize=11, fontweight='normal')
    plt.title('Unordered Flat Map & Optimizations', fontsize=11, fontweight='bold')
    plt.grid(True, which='major', axis='x', linestyle='-', linewidth=0.4, color='white')
    plt.grid(True, which='major', axis='y', linestyle='-', linewidth=0.4, color='white')
    plt.gca().set_facecolor('#f0f0f0')

    plt.legend(loc='lower right', fontsize=10, frameon=True)

    plt.tight_layout()
    plt.show()

plot_cycles_vs_grid_size()
