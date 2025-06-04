import matplotlib.pyplot as plt
import pandas as pd
import os
import numpy as np

def plot_cycles_vs_grid_size():
    directory = 'measurments'
    data = []

    # Only read the first two specific CSV files
    csv_files = ['benchmark-base.csv', 'benchmark-opt0.csv']
    labels = ['unordered map', 'unordered flat map']
    for filename, label in zip(csv_files, labels):
        file_path = os.path.join(directory, filename)
        df = pd.read_csv(file_path)
        points = df['number-of-points']
        cycles = df['cycles']
        data.append((label, points, cycles))

    # Custom colors (extend or cycle as needed)
    # Colors (cycle if more lines)
    colors = [
        '#6BAED6',  # light blue – Baseline (old hash map)
        '#FFB380',  # light orange – Baseline (new hash map)
        '#FF7F50',  # coral – Opt1
        '#FF4C4C',  # bright red – Opt2
        '#B22222',  # firebrick – Opt3
        '#3A0F0F'   # maroon – Opt4
    ]


    plt.figure(figsize=(9, 6))

    for i, (label, points, cycles) in enumerate(data):
        plt.plot(points, cycles, 'o--', color=colors[i % len(colors)], label=label, linewidth=1, markersize=4)
        # Removed in-plot text labels

    plt.xlim(0, 80)  # Set x-axis limits from 0 to 80
    plt.yscale('log')  # Keep y-axis logarithmic
    plt.xlabel('Number of Points', fontsize=11, fontweight='normal')
    plt.ylabel('Total Cycles', fontsize=11, fontweight='normal')
    plt.title('Unordered Map vs Unordered Flat Map', fontsize=11, fontweight='bold')
    plt.grid(True, which='major', axis='x', linestyle='-', linewidth=0.4, color='white')

    plt.grid(True, which='major', axis='y', linestyle='-', linewidth=0.4, color='white')

    plt.gca().set_facecolor('#f0f0f0')        # Lighter plot background

    plt.legend(loc='lower right', fontsize=10, frameon=True)

    plt.tight_layout()
    plt.show()

plot_cycles_vs_grid_size()
