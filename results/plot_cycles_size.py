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
    colors = [
        '#56B4E9',  # light blue (baseline old hash map)
        '#ffb380',  # light orange (baseline new hash map)
        '#ff7f50',  # coral (Opt1)
        '#ff4c4c',  # bright red (Opt2)
        '#8B0000',  # dark red (Opt3, darker than before)
        '#800000'   # maroon (Opt4, already good)
    ]


    plt.figure(figsize=(9, 6))

    for i, (label, points, cycles) in enumerate(data):
        plt.plot(points, cycles, 'o--', color=colors[i % len(colors)], label=label, linewidth=1, markersize=4)
        # Place label in the middle of the line, above or below, and adjust left/right
        mid_idx = len(points) // 2
        x = points.iloc[mid_idx]
        y = cycles.iloc[mid_idx]
        if i == 0:
            x_label = x * 0.65  # Move left
            y_label = y * 1.0   # Above
        else:
            x_label = x * 1.15  # Move right
            y_label = y * 0.4   # Below
        plt.text(x_label, y_label, label, color=colors[i % len(colors)],
                 fontsize=11, fontweight='bold', ha='center', va='center')

    plt.xlim(0, 80)  # Set x-axis limits from 0 to 80
    plt.yscale('log')  # Keep y-axis logarithmic
    plt.xlabel('Number of Points', fontsize=11, fontweight='normal')
    plt.ylabel('Total Cycles', fontsize=11, fontweight='normal')
    plt.title('unordered_map vs unordered_flat_map', fontsize=11, fontweight='bold')
    plt.grid(True, which='major', axis='x', linestyle='-', linewidth=0.4, color='white')

    plt.grid(True, which='major', axis='y', linestyle='-', linewidth=0.4, color='white')

    plt.gca().set_facecolor('#f0f0f0')        # Lighter plot background


    plt.tight_layout()
    plt.show()

plot_cycles_vs_grid_size()
