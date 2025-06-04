import matplotlib.pyplot as plt
import pandas as pd
import os
import numpy as np


def plot_flops_per_cycle_vs_grid_size_linear():
    directory = 'results'
    data = []

    # Read CSV files for optimizations 1-4
    flops_files = ['flops_mem_opt1.csv', 'flops_mem_opt2.csv', 'flops_mem_opt3.csv', 'flops_mem_opt4.csv']
    cycles_files = ['benchmark-opt1.csv', 'benchmark-opt2.csv', 'benchmark-opt3.csv', 'benchmark-opt4.csv']
    labels = ['Optimization 1', 'Optimization 2', 'Optimization 3', 'Optimization 4']
    
    for flops_file, cycles_file, label in zip(flops_files, cycles_files, labels):
        flops_path = os.path.join(directory, flops_file)
        cycles_path = os.path.join(directory, cycles_file)
        
        if os.path.exists(flops_path) and os.path.exists(cycles_path):
            # Read FLOPs data
            flops_df = pd.read_csv(flops_path)
            # Read cycles data
            cycles_df = pd.read_csv(cycles_path)
            
            points = flops_df['number-of-points']
            flops = flops_df['flops']
            cycles = cycles_df['cycles']
            
            # Calculate FLOPs per cycle (no transformation)
            flops_per_cycle = flops / cycles
            
            data.append((label, points, flops_per_cycle))
        else:
            print(f"Warning: {flops_path} or {cycles_path} not found")

    # Better color scheme with more distinct colors
    colors = [
        '#1f77b4',  # blue (Opt1)
        '#ff7f0e',  # orange (Opt2) 
        '#2ca02c',  # green (Opt3)
        '#d62728'   # red (Opt4)
    ]

    plt.figure(figsize=(9, 6))

    for i, (label, points, flops_per_cycle) in enumerate(data):
        plt.plot(points, flops_per_cycle, 'o--', color=colors[i % len(colors)], 
                label=label, linewidth=1, markersize=4)

    plt.xlim(0, 80)  # Set x-axis limits from 0 to 80
    plt.ylim(0, None)  # Let matplotlib choose the upper limit
    
    plt.xlabel('Number of Points', fontsize=11, fontweight='normal')
    plt.ylabel('FLOPs per Cycle', fontsize=11, fontweight='normal')
    plt.title('Performance Comparison: FLOPs per Cycle vs Number of Points', fontsize=11, fontweight='bold')
    
    # Add legend in the top right corner
    plt.legend(loc='upper right', frameon=True, fancybox=True, shadow=True, 
               fontsize=10, framealpha=0.9)
    
    # Grid styling
    plt.grid(True, which='major', axis='x', linestyle='-', linewidth=0.4, color='white')
    plt.grid(True, which='major', axis='y', linestyle='-', linewidth=0.4, color='white')
    plt.gca().set_facecolor('#f0f0f0')  # Lighter plot background

    plt.tight_layout()
    plt.show()


print("Showing linear scale plot...")
plot_flops_per_cycle_vs_grid_size_linear()