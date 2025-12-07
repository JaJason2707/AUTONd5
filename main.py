import os

from os import urandom
from glob import glob
import importlib
import os
# Defer importing heavy modules (numpy, optimizer, train_nets) until they're needed
# to avoid import-time crashes on some systems. They will be imported inside
# the functions that use them.
import argparse
import optimizer
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
from heuristic_algorithms import (
    sa_search,
    ga_search,
    gwo_search,
    pso_search,
    de_search,
)

def make_train_data(encryption_function, plain_bits, key_bits, n, nr, delta_state=0, delta_key=0):
    """TEMPORARY VERSION."""
    import numpy as np
    keys0 = (np.frombuffer(urandom(n*key_bits),dtype=np.uint8)&1)
    keys0 = keys0.reshape(n, key_bits);
    pt0 = (np.frombuffer(urandom(n*plain_bits),dtype=np.uint8)&1).reshape(n, plain_bits);
    keys1 = keys0^delta_key
    pt1 = pt0^delta_state
    C0 = encryption_function(pt0, keys0, nr)
    C1 = encryption_function(pt1, keys1, nr)
    C = np.hstack([C0, C1])
    Y = np.frombuffer(urandom(n), dtype=np.uint8); Y = Y & 1;
    num_rand_samples = np.sum(Y==0);
    C[Y==0] = (np.frombuffer(urandom(num_rand_samples*C0.shape[1]*2),dtype=np.uint8)&1).reshape(num_rand_samples, -1)
    # Sanity check
    return C, Y


# From an integer, returns a 1 X num_bits numpy uint8 array
def integer_to_binary_array(int_val, num_bits):
    import numpy as np
    return np.array([int(i) for i in bin(int_val)[2:].zfill(num_bits)], dtype = np.uint8).reshape(1, num_bits)


def findGoodInputDifferences(cipher_name, scenario, output_dir, epsilon = 0.1, method='de'):
    print(f"Starting search with cipher: {cipher_name}, scenario: {scenario}, method: {method}")
    cipher = importlib.import_module('ciphers.' + cipher_name, package='ciphers')
    s = cipher.__name__[8:] + "_" + scenario
    plain_bits = cipher.plain_bits
    key_bits = cipher.key_bits
    print(f"Using cipher with {plain_bits} plaintext bits and {key_bits} key bits")
    word_size = cipher.word_size
    encryption_function = cipher.encrypt
    best_differences, highest_round = optimizer.optimize(plain_bits, key_bits, encryption_function, 
                                                       scenario=scenario, log_file=f'{output_dir}/{s}', 
                                                       epsilon=epsilon, method=method, cipher_name=cipher_name)
    return best_differences, highest_round


def trainNeuralDistinguishers(cipher_name, scenario, output_dir, input_difference, starting_round, epochs = None, nets =['gohr', 'dbitnet'], num_samples=None):
    cipher = importlib.import_module('ciphers.' + cipher_name, package='ciphers')
    s = cipher.__name__[8:] + "_" + scenario
    plain_bits = cipher.plain_bits
    key_bits = cipher.key_bits
    word_size = cipher.word_size
    encryption_function = cipher.encrypt
    if scenario == "related-key":
        delta = integer_to_binary_array(input_difference, plain_bits+key_bits)
        delta_key = delta[:, plain_bits:]
    else:
        delta = integer_to_binary_array(input_difference, plain_bits)
        delta_key = 0
    delta_plain = delta[:, :plain_bits]
    diff_str = hex(input_difference)
    results = {}

    if cipher_name == 'chacha':
        input_size = 512
    else:
        input_size = plain_bits
    results['Difference'] = diff_str
    import train_nets
    for net in nets:
        print(f'Training {net} for input difference {diff_str}, starting from round {starting_round}...')
        results[net] = {}
        best_round, best_val_acc = train_nets.train_neural_distinguisher(
            starting_round = starting_round,
            data_generator = lambda num_samples, nr : make_train_data(encryption_function, plain_bits, key_bits, num_samples, nr, delta_plain, delta_key),
            model_name = net,
            input_size = input_size,
            word_size = word_size,
            log_prefix = f'{output_dir}/{s}_{hex(input_difference)}',
            _epochs = epochs,
            _num_samples = num_samples)
        results[net]['Best round'] = best_round
        results[net]['Validation accuracy'] = best_val_acc

    with open(f'{output_dir}/{s}_{hex(input_difference)}_final', 'a') as f:
        f.write(diff_str)
        for net in nets:
            f.write(f'{net} : {results[net]["Best round"]}, {results[net]["Validation accuracy"]}\n')
    print(results)
    return results


def parse_and_validate():
    ciphers_list = glob('ciphers/*.py')
    ciphers_list = [cipher[8:-3] for cipher in ciphers_list]
    scenarios_list = ['single-key', 'related-key']
    parser = argparse.ArgumentParser(description='Obtain good input differences for neural cryptanalysis.')
    parser.add_argument('cipher', type=str, nargs='?', default = 'speck3264',
            help=f'the name of the cipher to be analyzed, from the following list: {ciphers_list}')
    parser.add_argument('scenario', type=str, nargs='?',
            help=f'the scenario, either single-key or related-key', default = 'single-key')
    parser.add_argument('-o', '--output', type=str, nargs='?', default ='results',
            help=f'the folder where to store the experiments results')
    parser.add_argument('-m', '--method', type=str, nargs='?', default='de',
        choices=['de', 'ga', 'sa', 'gwo', 'pso', 'aco'], 
        help='the search method to use: de (Differential Evolution), ga (Genetic Algorithm), sa (Simulated Annealing), gwo (Grey Wolf Optimizer), pso (Particle Swarm Optimization), aco (Ant Colony Optimization)')
    arguments = parser.parse_args()
    cipher_name = arguments.cipher
    scenario = arguments.scenario
    output_dir = arguments.output
    method = arguments.method
    if cipher_name not in ciphers_list:
        raise Exception(f'Cipher name error: it has to be one of {ciphers_list}.')
    if scenario not in scenarios_list:
        raise Exception(f'Scenario name error: it has to be one of {scenarios_list}.')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    return cipher_name, scenario, output_dir, method



def main_entry(cipher_name, scenario='single-key', output_dir='results', method='evolutionary', epsilon=0.1):
    """Main entry point for the neural cryptanalysis pipeline.
    
    Args:
        cipher_name (str): Name of the cipher to analyze (e.g., 'speck3264')
        scenario (str): Analysis scenario - 'single-key' or 'related-key'
        output_dir (str): Directory to store results
        method (str): Search method - 'de' or 'evolutionary'
        epsilon (float): Epsilon parameter for finding close input differences
    
    Returns:
        tuple: (best_differences, highest_round, results) - The found differences,
               highest successful round, and neural distinguisher results
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    s = cipher_name + "_" + scenario
    print("\n")
    print("=" * 70)
    print(f"PART 1: Finding the {epsilon}-close input differences and the `highest round` using the evolutionary optimizer for ", s, "...")
    
    best_differences, highest_round = findGoodInputDifferences(cipher_name, scenario, output_dir, epsilon, method)
    print(f'Found {len(best_differences)} {epsilon}-close differences: {[hex(x) for x in best_differences]}. \nThe highest round with a bias score above the threshold was {highest_round}. \nThe best differences and their scores for each round are stored under {output_dir}/{s}, and the full list of differences along with their weighted scores are stored under {output_dir}/{s}_best_weighted_differences.csv.')
    
    print("=" * 70)
    print(f"PART 2: Training DBitNet using the simple training pipeline...")
    
    results = []
    for input_difference in best_differences:
        result = trainNeuralDistinguishers(cipher_name, scenario, output_dir, input_difference, 
                                         max(1, highest_round-1), nets=['dbitnet'])
        results.append(result)
        
    return best_differences, highest_round, results

if __name__ == "__main__":
    cipher_name, scenario, output_dir, method = parse_and_validate()
    main_entry(cipher_name, scenario, output_dir, method)
