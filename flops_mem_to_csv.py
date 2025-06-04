from sympy import symbols, lambdify
import pandas as pd

# Define symbolic variables
K, N = symbols('K N')
num_test_img, num_test_points = symbols('num_test_img num_test_points')

flops_baseline = K * (17 + 3 * N + 41 * N**3)+ (num_test_img * (num_test_points * 29 + 47 + (num_test_points**3/2) * 81))
mem_baseline = K * (814 + 4 * N + N**2 + 5 * N**3) + (num_test_img * ((num_test_points * 22 + 8 + (num_test_points**3/2) * 14) + (num_test_points * 17 + 6 + (num_test_points**3/2) * 1))) 

flops_opt1 = K * (17 + 3 * N + 38 * N**2 + 7 * N**3)+ (num_test_img * (num_test_points * 29 + 43 + (num_test_points**2/2) * 67 + (num_test_points**3/2) * 14))
mem_opt1 = K * (812 + 3 * N + 2.5 * N**2 + 2.5 * N**3) + (num_test_img * ((num_test_points * 23 + 28 + (num_test_points**2/2) * 4 + (num_test_points**3/2) * 6) + (num_test_points * 11 + 15 + (num_test_points**3/2) * 1)))

flops_opt2 = K * (17 + 3 * N + 38 * N**2 + 7 * N**3)+ (num_test_img * (num_test_points * 29 + 43 + (num_test_points**2/2) * 67 + (num_test_points**3/2) * 14))
mem_opt2 = K * (812 + 9 * N + 2 * N**2 + 2 * N**3) + (num_test_img * ((num_test_points * 23 + 28 + (num_test_points**2/2) * 4 + (num_test_points**3/2) * 6) + (num_test_points * 11 + 15 + (num_test_points**3/2) * 1)))

flops_opt3 = K * (17 + 3 * N + 38 * N**2 + 7 * N**3)+(num_test_img * (num_test_points * 29 + 43 + (num_test_points**2/2) * 67 + (num_test_points**3/2) * 18)) 
mem_opt3 = K * (812 + 9 * N + 1.5 * N**2 + 2 * N**3) + (num_test_img * ((num_test_points * 23 + 28 + (num_test_points**2/2) * 4 + (num_test_points**3/2) * 6) + (num_test_points * 11 + 15 + (num_test_points**3/2) * 1)))

flops_opt4 = K * (17 + 9 * N + 38 * N**2 + 7 * N**3)+ (num_test_img * (num_test_points * 29 + 43 + (num_test_points**2/2) * 67 + (num_test_points**3/2) * 14))
mem_opt4 = K * (812 + 9 * N +  N**2 + 3.5 * N**3)  + (num_test_img * ((num_test_points * 23 + 28 + (num_test_points**2/2) * 4 + (num_test_points**3/2) * 8) + (num_test_points * 11 + 15 + (num_test_points**3/2) * 5)))

# Lambdify all expressions for fast evaluation
flops_funcs = [
    lambdify((K, N, num_test_img, num_test_points), flops_baseline),
    lambdify((K, N, num_test_img, num_test_points), flops_opt1),
    lambdify((K, N, num_test_img, num_test_points), flops_opt2),
    lambdify((K, N, num_test_img, num_test_points), flops_opt3),
    lambdify((K, N, num_test_img, num_test_points), flops_opt4)
]

mem_funcs = [
    lambdify((K, N, num_test_img, num_test_points), mem_baseline),
    lambdify((K, N, num_test_img, num_test_points), mem_opt1),
    lambdify((K, N, num_test_img, num_test_points), mem_opt2),
    lambdify((K, N, num_test_img, num_test_points), mem_opt3),
    lambdify((K, N, num_test_img, num_test_points), mem_opt4)
]

labels = ["baseline", "opt1", "opt2", "opt3", "opt4"]

# Set your values here
K_val = 200          # number of train images
num_test_img_val = 30      # number of test images

for i, label in enumerate(labels):
    rows = []
    for points in range(5, 71, 5):  # Every 5th point from 5 to 70 inclusive
        flops = flops_funcs[i](K_val, points, num_test_img_val, points)
        mem = mem_funcs[i](K_val, points, num_test_img_val, points)
        rows.append({'number-of-points': points, 'flops': flops, 'memory': mem})
    df = pd.DataFrame(rows)
    df.to_csv(f'measurments/flops_mem_{label}.csv', index=False)