from sympy import symbols, lambdify

# Define symbolic variables
K, N = symbols('K N')

# --- Define your FLOPs and Memory expressions here ---
# You can change these expressions later as needed

flops_baseline = K * (17 + 3 * N + 41 * N**3)
mem_baseline = K * (814 + 4 * N + N**2 + 5 * N**3)  # Na=100 placeholder

flops_opt1 = K * (17 + 3 * N + 38 * N**2 + 7 * N**3)
mem_opt1 = K * (812 + 3 * N + 2.5 * N**2 + 2.5 * N**3)

flops_opt2 = K * (17 + 3 * N + 38 * N**2 + 7 * N**3)
mem_opt2 = K * (812 + 9 * N + 2 * N**2 + 2 * N**3)

flops_opt3 = K * (17 + 3 * N + 38 * N**2 + 7 * N**3)
mem_opt3 = K * (812 + 9 * N + 1.5 * N**2 + 2 * N**3)

flops_opt4 = K * (17 + 9 * N + 38 * N**2 + 7 * N**3)
mem_opt4 = K * (812 + 9 * N +  N**2 + 3.5 * N**3)

# Lambdify all expressions for fast evaluation
flops_funcs = [
    lambdify((K, N), flops_baseline),
    lambdify((K, N), flops_opt1),
    lambdify((K, N), flops_opt2),
    lambdify((K, N), flops_opt3),
    lambdify((K, N), flops_opt4)
]

mem_funcs = [
    lambdify((K, N), mem_baseline),
    lambdify((K, N), mem_opt1),
    lambdify((K, N), mem_opt2),
    lambdify((K, N), mem_opt3),
    lambdify((K, N), mem_opt4)
]

# Main function to evaluate and print
def calculate_flops_and_memory(K_val, N_val):
    labels = ["Baseline", "Optimization 1", "Optimization 2", "Optimization 3", "Optimization 4"]

    print("\n=== FLOPs and Memory ===")
    for i in range(5):
        flops = flops_funcs[i](K_val, N_val)
        mem = mem_funcs[i](K_val, N_val)
        print(f"\n{labels[i]}:")
        print(f"  FLOPs : {flops}")
        print(f"  Memory: {mem}")

# --- Entry Point ---
if __name__ == "__main__":
    # Set your values here
    K = 143 # number of train images
    N = 70 # number of point to hash per train image

    calculate_flops_and_memory(K, N)
