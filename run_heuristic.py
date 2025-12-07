import argparse
from heuristic_algorithms import (
    sa_search,
    ga_search,
    gwo_search,
    pso_search,
    de_search,
    aco_search
)
import importlib

def main():
    parser = argparse.ArgumentParser(description='Run heuristic optimization algorithms')
    parser.add_argument('cipher', type=str, help='Name of the cipher (e.g., present80, speck3264)')
    parser.add_argument('--method', type=str, choices=['sa', 'ga', 'gwo', 'pso', 'de', 'aco'],
                       default='de', help='Optimization method to use')
    parser.add_argument('--rounds', type=int, default=32,
                       help='Number of rounds for encryption')
    parser.add_argument('--samples', type=int, default=1000,
                       help='Number of samples for bias computation')
    args = parser.parse_args()

    # Import cipher module
    try:
        cipher = importlib.import_module('ciphers.' + args.cipher)
    except ImportError:
        print(f"Error: Cipher module '{args.cipher}' not found")
        return

    # Get cipher parameters
    plain_bits = cipher.plain_bits
    key_bits = cipher.key_bits
    encrypt_func = cipher.encrypt

    print(f"Running {args.method.upper()} search for {args.cipher}")
    print(f"Parameters: rounds={args.rounds}, samples={args.samples}")
    print(f"Cipher: plaintext bits={plain_bits}, key bits={key_bits}")

    # Run the selected algorithm
    if args.method == 'sa':
        result = sa_search(plain_bits, key_bits, encrypt_func, num_rounds=args.rounds, num_samples=args.samples)
    elif args.method == 'ga':
        result = ga_search(plain_bits, key_bits, encrypt_func, num_rounds=args.rounds, num_samples=args.samples)
    elif args.method == 'gwo':
        result = gwo_search(plain_bits, key_bits, encrypt_func, num_rounds=args.rounds, num_samples=args.samples)
    elif args.method == 'pso':
        result = pso_search(plain_bits, key_bits, encrypt_func, num_rounds=args.rounds, num_samples=args.samples)
    elif args.method == 'de':
        result = de_search(plain_bits, key_bits, encrypt_func, num_rounds=args.rounds, num_samples=args.samples)
    elif args.method == 'aco':
        result = aco_search(plain_bits, key_bits, encrypt_func, num_rounds=args.rounds, num_samples=args.samples)

    # Convert result to hex string
    result_hex = hex(int(''.join(map(str, result)), 2))
    print(f"\nFinal result: {result_hex}")

if __name__ == '__main__':
    main()