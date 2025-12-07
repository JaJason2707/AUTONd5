import numpy as np
import random
import os

# ==========================
# Hàm ghi log kết quả
# ==========================
def write_result_to_file(results_dir, hex_diff, key_diff_hex, biases_per_round, cumulative_bias, weighted_bias, cipher_name=None, scenario=None, method_name=None):
    """Write search results to a file.
    
    Args:
        results_dir: Directory to save results
        hex_diff: Hex string of the difference
        key_diff_hex: Hex string of the key difference
        biases_per_round: List of bias values for each round
        cumulative_bias: Cumulative bias value
        weighted_bias: Weighted bias value
        cipher_name: Name of the cipher (e.g., 'present80')
        scenario: Type of attack ('related-key' or 'single-key')
        method_name: Name of the search method (optional)
    """
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    # Tạo tên file log
    if cipher_name and scenario:
        log_file = os.path.join(results_dir, f"{cipher_name}_{scenario}_search_results.txt")
    else:
        # Fallback khi không có thông tin cipher và scenario
        log_file = os.path.join(results_dir, "search_results.txt")
    # Format difference strings
    hex_str = f"0x{hex_diff:x}{key_diff_hex:x}00000000000000000000"
    diff_str = f"({hex(hex_diff)}, {hex(key_diff_hex)})"
    
    with open(log_file, 'a') as f:
        f.write("New log start, reached round 3\n")
        for round_num, bias in enumerate(biases_per_round, 1):
            f.write(f"Best at {round_num}:\n")
            f.write(f"[{hex_str} {diff_str}, {bias:.4f}]\n")
        f.write("Best Cumulative:\n")
        f.write(f"[{hex_str} {diff_str}, {cumulative_bias:.4f}]\n")
        f.write("Best Weighted:\n")
        f.write(f"[{hex_str} {diff_str}, {weighted_bias:.4f}]\n")

# ==========================
# Hàm fitness (đã dùng lại)
# ==========================
def compute_bias(delta_p, plain_bits, key_bits, encrypt_func, num_samples=1000, num_rounds=32, 
                results_dir=None, method_name=None, key_difference=None, cipher_name=None, scenario=None):
    """Compute bias score for a given input difference.
    
    Args:
        delta_p: Input difference for plaintext (binary array)
        plain_bits: Number of plaintext bits
        key_bits: Number of key bits
        encrypt_func: Encryption function (p, k, r) -> c
        num_samples: Number of random samples to use
        num_rounds: Number of rounds for encryption
        results_dir: Directory to save results (optional)
        method_name: Name of the search method (optional)
        key_difference: Input difference for key in related-key scenario (optional)
        cipher_name: Name of the cipher (optional)
        scenario: Type of attack (optional)
    
    Returns:
        tuple: (bias_per_round, cumulative_bias, weighted_bias)
    """
    # Tạo và xử lý plaintext pairs
    P0 = np.random.randint(0, 2, (num_samples, plain_bits), dtype=np.uint8)
    P1 = P0.copy()
    for i in range(plain_bits):
        if delta_p[i] == 1:
            P1[:, i] ^= 1
            
    # Tạo và xử lý key pairs
    K0 = np.random.randint(0, 2, (num_samples, key_bits), dtype=np.uint8)
    K1 = K0.copy()
    if key_difference is not None and scenario == "related-key":
        for i in range(key_bits):
            if key_difference[i] == 1:
                K1[:, i] ^= 1
                
    # Vector cho lưu trữ kết quả
    biases_per_round = []
    
    # Tính bias cho mỗi round
    for r in range(1, 4):  # Tính cho 3 rounds
        # Mã hóa với số round hiện tại
        C0_r = encrypt_func(P0, K0, r)
        C1_r = encrypt_func(P1, K1, r)
        
        # Tính XOR difference
        diff = C0_r ^ C1_r
        
        # Tính bias cho từng bit output
        bit_biases = []
        for bit_pos in range(diff.shape[1]):
            # Đếm số lượng 1s cho bit position này
            ones = np.sum(diff[:, bit_pos])
            # Tính probability
            prob = ones / num_samples
            # Chuyển sang bias (-1 đến 1)
            bit_bias = abs(2 * prob - 1)  # Lấy absolute value vì ta chỉ quan tâm độ lớn
            bit_biases.append(bit_bias)
            
        # Chuyển thành numpy array
        bit_biases = np.array(bit_biases)
        
        # Lọc nhiễu: chỉ giữ những bias > 0.1
        significant_biases = bit_biases[bit_biases > 0.1]
        
        if len(significant_biases) > 0:
            # Lấy bias lớn nhất
            best_bias = np.max(significant_biases)
        else:
            # Nếu không có bias đáng kể, lấy bias lớn nhất
            best_bias = np.max(bit_biases)
            
        biases_per_round.append(best_bias)
    
    # Tính weighted bias với trọng số khác nhau cho mỗi round
    weights = np.array([0.5, 0.3, 0.2])  # Round đầu quan trọng hơn
    biases = np.array(biases_per_round)
    
    # Chỉ tính average trên những rounds có bias đáng kể
    significant_rounds = biases > 0.1
    if np.any(significant_rounds):
        # Normalize weights cho những round có ý nghĩa
        norm_weights = weights[significant_rounds] / np.sum(weights[significant_rounds])
        weighted_bias = np.sum(biases[significant_rounds] * norm_weights)
    else:
        weighted_bias = np.max(biases)  # Nếu không có round nào đáng kể, lấy bias tốt nhất
        
    # Tính cumulative bias
    cumulative_bias = np.sum(biases)
    
    # Chuyển delta_p sang hex để hiển thị
    hex_diff = int(''.join(map(str, delta_p)), 2)
    key_diff_hex = 0 if key_difference is None else int(''.join(map(str, key_difference)), 2)
    
    # Ghi kết quả vào file nếu cần và trả về kết quả để so sánh
    if results_dir:
        write_result_to_file(results_dir, hex_diff, key_diff_hex, biases_per_round, cumulative_bias, weighted_bias,
                           cipher_name=cipher_name, scenario=scenario, method_name=method_name)
    
    return biases_per_round, cumulative_bias, weighted_bias, (hex_diff, key_diff_hex)
    
# ==========================
# DE: Differential Evolution
# ==========================
def de_search(plain_bits, key_bits, encrypt_func, population_size=10, generations=5, F=0.5, crossover_rate=0.8, 
             num_rounds=32, num_samples=1000, results_dir='results', cipher_name=None, scenario=None):
    nodes_explored = population_size
    # 1. Khởi tạo quần thể ngẫu nhiên
    population = [np.random.randint(0, 2, plain_bits, dtype=np.uint8) for _ in range(population_size)]
    population_results = []
    
    # Đánh giá quần thể ban đầu
    for ind in population:
        result = compute_bias(ind, plain_bits, key_bits, encrypt_func, num_samples=num_samples, num_rounds=num_rounds, 
                            results_dir=results_dir, method_name='de', cipher_name=cipher_name, scenario=scenario)
        population_results.append((result[2], result))  # (weighted_bias, full_result)
    
    best_result = max(population_results, key=lambda x: x[0])[1]
    
    # Main evolution loop
    for g in range(generations):
        for i in range(population_size):
            # 2. Chọn 3 cá thể khác nhau để tạo mutant vector
            idxs = list(range(population_size))
            idxs.remove(i)
            a, b, c = random.sample(idxs, 3)
            x1, x2, x3 = population[a], population[b], population[c]

            # 3. Tạo mutant vector (trong không gian nhị phân: dùng XOR)
            mutant = x1 ^ (x2 ^ x3)  # DE nhị phân

            # 4. Crossover (lai ghép)
            trial = np.copy(population[i])
            for j in range(plain_bits):
                if random.random() < crossover_rate:
                    trial[j] = mutant[j]

            # 5. Đánh giá fitness của trial vector
            nodes_explored += 1
            trial_result = compute_bias(trial, plain_bits, key_bits, encrypt_func, num_samples=num_samples, 
                                     num_rounds=num_rounds, results_dir=results_dir, method_name='de',
                                     cipher_name=cipher_name, scenario=scenario)
            
            if trial_result[2] > population_results[i][0]:  # Compare weighted bias
                population[i] = trial
                population_results[i] = (trial_result[2], trial_result)
                if trial_result[2] > best_result[2]:
                    best_result = trial_result

        # Print current generation status
        print(f"Generation {g+1}/{generations}, {nodes_explored} nodes explored, {population_size} current, best is [", end='')
        top_4 = sorted(population_results, key=lambda x: x[0], reverse=True)[:4]
        hex_strings = []
        scores = []
        for _, result in top_4:
            _, _, weighted, (hex_diff, key_diff_hex) = result
            hex_str = f"0x{hex_diff:x}{key_diff_hex:x}00000000000000000000"
            hex_strings.append(hex_str)
            scores.append(weighted)
        print(f"{hex_strings}] with {scores}")

    return population[np.argmax([r[0] for r in population_results])]
# ==================== Ant Colony Optimization ====================
def aco_search(plain_bits, key_bits, encryption_function, n_ants=30, n_iterations=50, alpha=1, beta=2, rho=0.5, 
              num_rounds=32, num_samples=1000, results_dir='results', cipher_name=None, scenario=None):
    dim = plain_bits
    pheromone = np.ones((dim, 2))
    nodes_explored = 0
    
    best_result = None
    best_solution = None
    
    for it in range(n_iterations):
        # Create ants
        ants = []
        ant_results = []
        for a in range(n_ants):
            solution = np.zeros(dim, dtype=np.uint8)
            for i in range(dim):
                p = pheromone[i] / np.sum(pheromone[i])
                solution[i] = np.random.choice([0, 1], p=p)
            ants.append(solution)
            
            # Evaluate solution
            nodes_explored += 1
            result = compute_bias(solution, plain_bits, key_bits, encryption_function, num_samples=num_samples, 
                                num_rounds=num_rounds, results_dir=results_dir, method_name='aco',
                                cipher_name=cipher_name, scenario=scenario)
            ant_results.append((result[2], result))
            
            # Update best solution if needed
            if best_result is None or result[2] > best_result[2]:
                best_result = result
                best_solution = solution.copy()
        
        ants = np.array(ants)
        scores = np.array([r[0] for r in ant_results])
        
        # Update pheromone trails
        pheromone *= (1 - rho)
        for ant, score in zip(ants, scores):
            for i in range(dim):
                pheromone[i, ant[i]] += score
        
        # Print progress
        print(f"Iteration {it+1}/{n_iterations}, {nodes_explored} nodes explored, {n_ants} current, best is [", end='')
        top_4 = sorted(ant_results, key=lambda x: x[0], reverse=True)[:4]
        hex_strings = []
        scores = []
        for _, result in top_4:
            _, _, weighted, (hex_diff, key_diff_hex) = result
            hex_str = f"0x{hex_diff:x}{key_diff_hex:x}00000000000000000000"
            hex_strings.append(hex_str)
            scores.append(weighted)
        print(f"{hex_strings}] with {scores}")
    
    return best_solution


# ==================== Simulated Annealing ====================
def sa_search(plain_bits, key_bits, encryption_function, T=1.0, cooling=0.95, iterations=1000, num_rounds=32, 
             num_samples=1000, results_dir='results', cipher_name=None, scenario=None):
    dim = plain_bits
    current = np.random.randint(0, 2, dim, dtype=np.uint8)
    nodes_explored = 1
    
    # Initial evaluation
    current_result = compute_bias(current, plain_bits, key_bits, encryption_function, num_samples=num_samples,
                                num_rounds=num_rounds, results_dir=results_dir, method_name='sa',
                                cipher_name=cipher_name, scenario=scenario)
    best_result = current_result

    for i in range(iterations):
        candidate = current.copy()
        idx = np.random.randint(dim)
        candidate[idx] = 1 - candidate[idx]
        nodes_explored += 1
        
        candidate_result = compute_bias(candidate, plain_bits, key_bits, encryption_function, num_samples=num_samples,
                                      num_rounds=num_rounds, results_dir=results_dir, method_name='sa',
                                      cipher_name=cipher_name, scenario=scenario)
        
        if (candidate_result[2] > current_result[2] or 
            np.exp((candidate_result[2] - current_result[2])/T) > np.random.rand()):
            current = candidate
            current_result = candidate_result
            if current_result[2] > best_result[2]:
                best_result = current_result
        
        T *= cooling
        
        # Print progress every 100 iterations
        if (i + 1) % 100 == 0:
            hex_diff, key_diff_hex = best_result[3]
            hex_str = f"0x{hex_diff:x}{key_diff_hex:x}00000000000000000000"
            print(f"Iteration {i+1}/{iterations}, {nodes_explored} nodes explored, best is [{hex_str}] with {best_result[2]}")
    
    return current


# ==================== Grey Wolf Optimizer ====================
def gwo_search(plain_bits, key_bits, encryption_function, pop_size=30, max_iter=50, num_rounds=32, num_samples=1000, 
               results_dir='results', cipher_name=None, scenario=None):
    # Set dimension based on scenario
    dim = plain_bits + key_bits if scenario == "related-key" else plain_bits
    nodes_explored = pop_size
    
    # Initialize potential input differences
    initial_diffs = []
    
    # Add single-bit differences for plaintext
    for i in range(plain_bits):
        diff = np.zeros(dim, dtype=np.uint8)
        diff[i] = 1
        initial_diffs.append(diff)
        
        # Add some 2-bit combinations
        if i < plain_bits - 1:
            diff = np.zeros(dim, dtype=np.uint8)
            diff[i] = diff[i+1] = 1
            initial_diffs.append(diff)
    
    # For related-key, add key differences
    if scenario == "related-key":
        for i in range(plain_bits, dim):
            # Single key bit differences
            diff = np.zeros(dim, dtype=np.uint8)
            diff[i] = 1
            initial_diffs.append(diff)
            
            # Combined plaintext-key differences
            for j in range(min(8, plain_bits)):  # Limit combinations to avoid explosion
                diff = np.zeros(dim, dtype=np.uint8)
                diff[i] = diff[j] = 1
                initial_diffs.append(diff)
    
    # Convert to numpy array and combine with random differences
    initial_diffs = np.array(initial_diffs)
    num_random = max(pop_size - len(initial_diffs), pop_size // 2)  # Ensure at least 50% random
    random_diffs = np.random.randint(0, 2, (num_random, dim), dtype=np.uint8)
    
    # Combine and ensure population size
    wolves = np.vstack([initial_diffs, random_diffs])
    if len(wolves) > pop_size:
        # Randomly select if we have too many
        indices = np.random.choice(len(wolves), pop_size, replace=False)
        wolves = wolves[indices]
    elif len(wolves) < pop_size:
        # Add more random if we have too few
        extra = np.random.randint(0, 2, (pop_size - len(wolves), dim), dtype=np.uint8)
        wolves = np.vstack([wolves, extra])
    
    population_results = []
    
    # Evaluate initial population
    for wolf in wolves:
        if scenario == "related-key":
            p_diff = wolf[:plain_bits]
            k_diff = wolf[plain_bits:]
            result = compute_bias(p_diff, plain_bits, key_bits, encryption_function, 
                               num_samples=num_samples, num_rounds=num_rounds,
                               key_difference=k_diff, results_dir=results_dir,
                               method_name='gwo', cipher_name=cipher_name,
                               scenario=scenario)
        else:
            result = compute_bias(wolf, plain_bits, key_bits, encryption_function,
                               num_samples=num_samples, num_rounds=num_rounds,
                               results_dir=results_dir, method_name='gwo',
                               cipher_name=cipher_name, scenario=scenario)
        population_results.append((result[2], result))
    
    # Sort by fitness and get alpha, beta, delta wolves
    sorted_wolves = sorted(zip(wolves, population_results), key=lambda x: x[1][0], reverse=True)
    alpha, beta, delta = [w for w, _ in sorted_wolves[:3]]
    best_result = sorted_wolves[0][1][1]

    for t in range(max_iter):
        a = 2 - t*(2/max_iter)
        for i in range(pop_size):
            # Update position calculations
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            A1, C1 = 2*a*r1 - a, 2*r2
            D_alpha = abs(C1*alpha - wolves[i])
            X1 = alpha - A1*D_alpha

            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            A2, C2 = 2*a*r1 - a, 2*r2
            D_beta = abs(C2*beta - wolves[i])
            X2 = beta - A2*D_beta

            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            A3, C3 = 2*a*r1 - a, 2*r2
            D_delta = abs(C3*delta - wolves[i])
            X3 = delta - A3*D_delta

            # Update wolf position (binary)
            new_pos = ((X1 + X2 + X3) / 3 > 0.5).astype(np.uint8)
            wolves[i] = new_pos
            nodes_explored += 1
            
            # Evaluate new position
            result = compute_bias(wolves[i], plain_bits, key_bits, encryption_function, num_samples=num_samples,
                                num_rounds=num_rounds, results_dir=results_dir, method_name='gwo',
                                cipher_name=cipher_name, scenario=scenario)
            population_results[i] = (result[2], result)
            
            if result[2] > best_result[2]:
                best_result = result
        
        # Update alpha, beta, delta wolves and print progress
        sorted_wolves = sorted(zip(wolves, population_results), key=lambda x: x[1][0], reverse=True)
        alpha, beta, delta = [w for w, _ in sorted_wolves[:3]]
        
        print(f"Iteration {t+1}/{max_iter}, {nodes_explored} nodes explored, {pop_size} current, best is [", end='')
        top_4 = sorted_wolves[:4]
        hex_strings = []
        scores = []
        for _, (_, result) in top_4:
            _, _, weighted, (hex_diff, key_diff_hex) = result
            hex_str = f"0x{hex_diff:x}{key_diff_hex:x}00000000000000000000"
            hex_strings.append(hex_str)
            scores.append(weighted)
        print(f"{hex_strings}] with {scores}")
    
    # Return the best solution found as a numpy array
    return np.array([alpha])
# ==================== Genetic Algorithm ====================
def ga_search(plain_bits, key_bits, encryption_function, pop_size=30, generations=50, num_rounds=32, num_samples=1000, 
             results_dir='results', cipher_name=None, scenario=None):
    # Set dimension based on scenario
    dim = plain_bits + key_bits if scenario == "related-key" else plain_bits
    population = np.random.randint(0, 2, (pop_size, dim), dtype=np.uint8)
    nodes_explored = pop_size
    
    # Evaluate initial population
    population_results = []
    for ind in population:
        result = compute_bias(ind, plain_bits, key_bits, encryption_function, num_samples=num_samples, 
                            num_rounds=num_rounds, results_dir=results_dir, method_name='ga',
                            cipher_name=cipher_name, scenario=scenario)
        population_results.append((result[2], result))
    
    best_result = max(population_results, key=lambda x: x[0])[1]

    for g in range(generations):
        # Select parents
        parents_idx = np.argsort([r[0] for r in population_results])[-pop_size//2:]
        parents = population[parents_idx]
        
        # Create children through crossover and mutation
        children = []
        for _ in range(pop_size//2):
            p1, p2 = parents[np.random.randint(len(parents))], parents[np.random.randint(len(parents))]
            cross_point = np.random.randint(1, dim-1)
            child = np.concatenate((p1[:cross_point], p2[cross_point:]))
            if np.random.rand() < 0.1:
                mut_point = np.random.randint(dim)
                child[mut_point] = 1 - child[mut_point]
            children.append(child)
        
        # Update population and evaluate new individuals
        population = np.vstack((parents, np.array(children)))
        nodes_explored += len(children)
        
        new_results = []
        for ind in population:
            result = compute_bias(ind, plain_bits, key_bits, encryption_function, num_samples=num_samples,
                                num_rounds=num_rounds, results_dir=results_dir, method_name='ga',
                                cipher_name=cipher_name, scenario=scenario)
            new_results.append((result[2], result))
            if result[2] > best_result[2]:
                best_result = result
        
        # Update population results and print progress
        population_results = new_results
        print(f"Generation {g+1}/{generations}, {nodes_explored} nodes explored, {len(population)} current, best is [", end='')
        top_4 = sorted(population_results, key=lambda x: x[0], reverse=True)[:4]
        hex_strings = []
        scores = []
        for _, result in top_4:
            _, _, weighted, (hex_diff, key_diff_hex) = result
            hex_str = f"0x{hex_diff:x}{key_diff_hex:x}00000000000000000000"
            hex_strings.append(hex_str)
            scores.append(weighted)
        print(f"{hex_strings}] with {scores}")

    # Return the best individual
    return population[np.argmax([r[0] for r in population_results])]
# ==================== Particle Swarm Optimization ====================
def pso_search(plain_bits, key_bits, encryption_function, num_particles=30, num_iterations=50, num_rounds=32, 
               num_samples=1000, results_dir='results', cipher_name=None, scenario=None):
    dim = plain_bits
    particles = np.random.randint(0, 2, (num_particles, dim), dtype=np.uint8)
    velocities = np.random.randn(num_particles, dim) * 0.1
    nodes_explored = num_particles
    
    # Initialize personal and global best
    particle_results = []
    for particle in particles:
        result = compute_bias(particle, plain_bits, key_bits, encryption_function, num_samples=num_samples,
                            num_rounds=num_rounds, results_dir=results_dir, method_name='pso',
                            cipher_name=cipher_name, scenario=scenario)
        particle_results.append((result[2], result))
    
    pbest = particles.copy()
    pbest_results = particle_results.copy()
    gbest_idx = np.argmax([r[0] for r in particle_results])
    gbest = particles[gbest_idx].copy()
    gbest_result = particle_results[gbest_idx][1]

    for t in range(num_iterations):
        for i in range(num_particles):
            nodes_explored += 1
            result = compute_bias(particles[i], plain_bits, key_bits, encryption_function, num_samples=num_samples,
                                num_rounds=num_rounds, results_dir=results_dir, method_name='pso',
                                cipher_name=cipher_name, scenario=scenario)
            particle_results[i] = (result[2], result)
            
            if result[2] > pbest_results[i][0]:
                pbest_results[i] = (result[2], result)
                pbest[i] = particles[i].copy()
                if result[2] > gbest_result[2]:
                    gbest_result = result
                    gbest = particles[i].copy()

        # Update velocities and positions
        r1, r2 = np.random.rand(), np.random.rand()
        velocities = (0.7*velocities + 
                     1.5*r1*(pbest - particles) + 
                     1.5*r2*(gbest - particles))
        particles = np.clip(particles + velocities, 0, 1)
        
        # Print progress
        print(f"Iteration {t+1}/{num_iterations}, {nodes_explored} nodes explored, {num_particles} current, best is [", end='')
        top_4 = sorted(particle_results, key=lambda x: x[0], reverse=True)[:4]
        hex_strings = []
        scores = []
        for _, result in top_4:
            _, _, weighted, (hex_diff, key_diff_hex) = result
            hex_str = f"0x{hex_diff:x}{key_diff_hex:x}00000000000000000000"
            hex_strings.append(hex_str)
            scores.append(weighted)
        print(f"{hex_strings}] with {scores}")

    return gbest

