from sympy import symbols, lambdify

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

# Main function to evaluate and print
def calculate_flops_and_memory(K_val, N_val, num_test_img_val, num_test_points_val):
    labels = ["Baseline", "Optimization 1", "Optimization 2", "Optimization 3", "Optimization 4"]

    print(f"\n=== FLOPs and Memory Analysis ===")
    print(f"Offline: K={K_val} train images, N={N_val} points per model")
    print(f"Online: {num_test_img_val} test images, {num_test_points_val} points per test")
    
    for i in range(5):
        flops = flops_funcs[i](K_val, N_val, num_test_img_val, num_test_points_val)
        mem = mem_funcs[i](K_val, N_val, num_test_img_val, num_test_points_val)
        print(f"\n{labels[i]}:")
        print(f"  FLOPs : {flops:,.0f}")
        print(f"  Memory: {mem:,.0f}")

# --- Entry Point ---
if __name__ == "__main__":
    # Set your values here
    K = 200          # number of train images (from 200_annotations.json)
    N = 70           # number of points to hash per train image
    num_test_img = 30      # number of test images (NUM_TEST_IMAGES)
    num_test_points = 100  # number of points per test image (MAX_POINTS_TEST)

    calculate_flops_and_memory(K, N, num_test_img, num_test_points)