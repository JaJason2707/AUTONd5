import numpy as np
import os
from random import randint
import sys
from os import urandom
from copy import deepcopy
from types import FunctionType
from timeit import default_timer as timer
import numpy as np
import pandas as pd
from heuristic_algorithms import (
    de_search,
    ga_search,
    sa_search,
    gwo_search,
    pso_search,
    aco_search
)

NUM_GENERATIONS = 5    # 50 in the paper, set to 5 here for demonstration
NUM_SAMPLES = 10**3      # 10**4 in the paper. The number of samples used to compute the bias score

# Map method names to their corresponding search functions
SEARCH_METHODS = {
    'de': de_search,
    'ga': ga_search,
    'sa': sa_search,
    'gwo': gwo_search,
    'pso': pso_search,
    'aco': aco_search
}

def bitArrayToIntegers(arr):
    packed = np.packbits(arr,  axis = 1)
    return [int.from_bytes(x.tobytes(), 'big') for x in packed]


def empirical_threshold_estimation(n, plain_bits):
    bits = np.random.randint(2, size = (1000,n,plain_bits))
    scores = np.average(np.abs(0.5-np.average(bits, axis = 1)), axis=1)
    return scores

# Computes the bias scores using the improved compute_bias function
def evaluate_multiple_differences(candidate_differences, pt0, keys, C0, nr, plain_bits, key_bits, encrypt, scenario="single-key", cipher_name=None):
    from heuristic_algorithms import compute_bias
    scores = []
    
    for diff in candidate_differences:
        if scenario == "related-key":
            # Chia difference thành phần plaintext và key
            diff_p = diff[:plain_bits]
            diff_k = diff[plain_bits:]
            # Tính bias score với cả plaintext và key difference
            result = compute_bias(diff_p, plain_bits, key_bits, encrypt, num_rounds=nr,
                               key_difference=diff_k, cipher_name=cipher_name, scenario=scenario)
        else:
            # Chỉ sử dụng plaintext difference
            result = compute_bias(diff, plain_bits, key_bits, encrypt, num_rounds=nr,
                               cipher_name=cipher_name, scenario=scenario)
        
        # Extract weighted bias score from result
        if isinstance(result, tuple) and len(result) >= 3:
            weighted_bias = result[2]  # Get weighted_bias from tuple
            scores.append(weighted_bias)
        else:
            scores.append(0.0)  # Fallback nếu không có weighted bias
    
    return np.array(scores)

# Evolutionary algorithm based on the encryption function f, running for n generations, using differences of num_bits bits, a population size of L, an optional initial population gen, and verbosity set to 0 for silent or 1 for verbose.
def evo(f, n=NUM_GENERATIONS, num_bits=32, L = 32, gen=None, verbose = 0):
    mutProb = 100
    if gen is None:
        gen = np.random.randint(2, size = (L**2, num_bits), dtype=np.uint8)
    scores = f(gen)
    idx = np.arange(len(gen))
    explored = np.copy(gen)
    good = idx[np.argsort(scores)][-L:]
    gen = gen[good]
    scores = scores[good]
    cpt = len(gen)
    for generation in range(n):
        # New generation
        kids = np.array([gen[i] ^ gen[j] for i in range(len(gen)) for j in range(i+1, len(gen))], dtype = np.uint8);
        # Mutation: selecting mutating kids
        selected = np.where(np.random.randint(0,100, len(kids))>(100-mutProb))
        numMut = len(selected[0])
        # Selected kids are XORed with 1<<r (r random)
        tmp = kids[selected].copy()
        kids[selected[0].tolist(), np.random.randint(num_bits, size = numMut)] ^=1
        # Removing kids that have been explored before and duplicates
        kids = np.unique(kids[(kids[:, None] != explored).any(-1).all(-1)], axis=0)
        # Appending to explored
        explored = np.vstack([explored, kids])
        cpt+=len(kids)
        # Computing the scores
        if len(kids)>0:
            scores = np.append(scores, f(kids))
            gen = np.vstack([gen, kids])
         # Sorting, keeping only the L best ones
            idx = np.arange(len(gen))
            good = idx[np.argsort(scores)][-L:]
            gen = gen[good]
            scores = scores[good]
        if verbose:
            genInt = np.packbits(gen[-4:, :],  axis = 1)
            hexGen = [hex(int.from_bytes(x.tobytes(), 'big')) for x in genInt]
            print(f'Generation {generation}/{n}, {cpt} nodes explored, {len(gen)} current, best is {[x for x in hexGen]} with {scores[-4:]}', flush=True)
        if np.all(scores == 0.5):
            break
    return gen, scores


def DataframeFromSortedDifferences(differences, scores, scenario, plain_bits, key_bits=0):
    idx = np.arange(len(differences))
    good = idx[np.argsort(scores)]
    sorted_diffs = differences[good]
    sorted_scores = scores[good].round(4)
    diffs_to_print = bitArrayToIntegers(sorted_diffs)
    data = []
    for idx, d in enumerate(diffs_to_print):
        if scenario == "related-key":
            data.append([({hex(d>>key_bits)}, {hex(d&(2**key_bits-1))}), {sorted_scores[idx]}])
        else:
            data.append([{hex(d)}, {sorted_scores[idx]}])
    df = pd.DataFrame(data, columns=['Difference', 'Weighted score'])
    return df

def PrettyPrintBestEpsilonCloseDifferences(differences, scores, epsilon, scenario, plain_bits, key_bits=0):
    idx = np.arange(len(differences))
    order = idx[np.argsort(scores)]
    sorted_diffs = differences[order]
    sorted_scores = scores[order].round(4)
    best_score = sorted_scores[-1]
    threshold = best_score*(1-epsilon)
    keep = np.where(sorted_scores>threshold)
    diffs_to_print = bitArrayToIntegers(sorted_diffs[keep])
    scores_to_print = sorted_scores[keep]
    resStr = ''
    for idx, d in enumerate(diffs_to_print):
        if scenario == "related-key":
            resStr = resStr + f'[{hex(d)} ({hex(d>>key_bits)}, {hex(d&(2**key_bits-1))}), {scores_to_print[idx]}]\n'
        else:
            resStr = resStr + f'[{hex(d)}, {scores_to_print[idx]}]\n'
    return resStr, sorted_diffs[keep], diffs_to_print


def PrettyPrintBestNDifferences(differences, scores, n, scenario, plain_bits, key_bits=0):
    idx = np.arange(len(differences))
    good = idx[np.argsort(scores)]
    sorted_diffs = differences[good]
    sorted_scores = scores[good].round(4)[-n:]
    diffs_to_print = bitArrayToIntegers(sorted_diffs)[-n:]
    resStr = ''
    for idx, d in enumerate(diffs_to_print):
        if scenario == "related-key":
            resStr = resStr + f'[{hex(d)} ({hex(d>>key_bits)}, {hex(d&(2**key_bits-1))}), {sorted_scores[idx]}]\n'
        else:
            resStr = resStr + f'[{hex(d)}, {sorted_scores[idx]}]\n'
    return resStr, sorted_diffs[-n:], diffs_to_print


def optimize(plain_bits, key_bits, encryption_function, nb_samples=NUM_SAMPLES, scenario="single-key", log_file=None, epsilon=0.1, method="de", cipher_name=None):
    # Initialize variables
    T = 0.05  # The bias score threshold
    current_round = 1
    bits_to_search = plain_bits + key_bits if scenario == "related-key" else plain_bits

    # Find the highest round where we can still find significant differences
    while True:
        print(f"Evaluating differences at round {current_round}")
        
        # Select and use the appropriate search method
        if method in SEARCH_METHODS:
            print(f"Using {method} search...")
            search_func = SEARCH_METHODS[method]
            allDiffs = search_func(plain_bits, key_bits, encryption_function, num_rounds=current_round)
            
            # Handle differences based on scenario
            if scenario == "single-key":
                allDiffs = allDiffs.reshape(1, -1)
            else:
                # For related-key, generate both plaintext and key differences
                total_bits = plain_bits + key_bits
                if allDiffs.shape[1] != total_bits:
                    # If the algorithm only returned plaintext differences, expand to include key differences
                    temp_diffs = np.random.randint(0, 2, (allDiffs.shape[0], total_bits), dtype=np.uint8)
                    temp_diffs[:, :plain_bits] = allDiffs
                    allDiffs = temp_diffs
                
            # Test if we should continue to next round
            keys0 = (np.frombuffer(urandom(nb_samples*key_bits),dtype=np.uint8)&1).reshape(nb_samples, key_bits)
            pt0 = (np.frombuffer(urandom(nb_samples*plain_bits),dtype=np.uint8)&1).reshape(nb_samples, plain_bits)
            C0 = encryption_function(pt0, keys0, current_round)
            scores = evaluate_multiple_differences(allDiffs, pt0, keys0, C0, current_round, plain_bits, key_bits, encryption_function, scenario=scenario, cipher_name=cipher_name)
            
            if np.max(scores) < T:
                highest_non_random_round = current_round - 1
                break
                
            current_round += 1
        else:
            raise ValueError(f"Unknown search method: {method}. Must be one of {list(SEARCH_METHODS.keys())}")
    
    # Reevaluate all differences for best round:
    finalScores = {i:None for i in range(1, current_round)}
    allDiffs = np.unique(allDiffs, axis=0)
    cumulativeScores = np.zeros(len(allDiffs))
    weightedScores = np.zeros(len(allDiffs))
    if log_file != None:
        with open(log_file, 'a') as f:
            f.write(f'New log start, reached round {str(highest_non_random_round)} \n')
    for nr in range(1, current_round):
        keys0 = (np.frombuffer(urandom(nb_samples*key_bits),dtype=np.uint8)&1).reshape(nb_samples, key_bits);
        pt0 = (np.frombuffer(urandom(nb_samples*plain_bits),dtype=np.uint8)&1).reshape(nb_samples, plain_bits);
        C0 = encryption_function(pt0, keys0, nr)
        finalScores[nr] = evaluate_multiple_differences(allDiffs, pt0, keys0, C0, nr, plain_bits, key_bits, encryption_function, scenario = scenario)
        cumulativeScores += np.array(finalScores[nr])
        weightedScores += nr*np.array(finalScores[nr])

        result, _, _ = PrettyPrintBestNDifferences(allDiffs, finalScores[nr], 5, scenario, plain_bits, key_bits)
        resStr = f'Best at {nr}: \n{result}'
        if log_file != None:
            with open(log_file, 'a') as f:
                f.write(resStr)

    result, _, _ = PrettyPrintBestNDifferences(allDiffs, cumulativeScores, 5, scenario, plain_bits, key_bits)
    resStr = f'Best Cumulative: \n{result}'
    if log_file != None:
        with open(log_file, 'a') as f:
            f.write(resStr)


    result, _, _ = PrettyPrintBestNDifferences(allDiffs, weightedScores, 5, scenario, plain_bits, key_bits)
    resStr = f'Best Weighted: \n{result}'
    if log_file != None:
        with open(log_file, 'a') as f:
            f.write(resStr)

    result, diffs_as_binary, diffs_as_hex = PrettyPrintBestEpsilonCloseDifferences(allDiffs, weightedScores, epsilon, scenario, plain_bits, key_bits)
    df = DataframeFromSortedDifferences(allDiffs, weightedScores, scenario, plain_bits, key_bits)
    df.to_csv(f'{log_file}_best_weighted_differences.csv')
    return(diffs_as_hex, highest_non_random_round)

