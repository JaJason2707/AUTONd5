# This is a vectorized implementation of the SPECK32 cipher, compatible with our optimizer and neural distinguisher.

#### ADDING A CIPHER
# In order to be compatible with this repo, a cipher implementation must:
# - Provide plain_bits and key_bits variables, giving respectively the number of bits in the plaintext and in the key.
# - Provide a vectorized “encrypt(p, k, r)” function, that takes as input, for n samples:
#       - An n by plain_bits binary matrix p of numpy.uint8 for the plaintexts;
#       - An n by key_bits binary matrix of numpy.uint8 for the keys;
#       - A number of rounds r.
# The encrypt function must return an n by plain_bits matrix of numpy.uint8 containing the ciphertexts. The encrypt function in the provided in this file exemplifies the use of the functions “convert_to_binary” and “convert_from_binary” to translate between binary matrices and the native format of the cipher implementation.

import numpy as np

plain_bits = 64
key_bits = 80
word_size = 4

WORD_SIZE = 64

Sbox = np.array([0xc, 0x5, 0x6, 0xb, 0x9, 0x0, 0xa, 0xd, 0x3, 0xe, 0xf, 0x8, 0x4, 0x7, 0x1, 0x2], dtype=np.uint8)
PBox = np.array([0, 16, 32, 48, 1, 17, 33, 49, 2, 18, 34, 50, 3, 19, 35, 51,
        4, 20, 36, 52, 5, 21, 37, 53, 6, 22, 38, 54, 7, 23, 39, 55,
        8, 24, 40, 56, 9, 25, 41, 57, 10, 26, 42, 58, 11, 27, 43, 59,
        12, 28, 44, 60, 13, 29, 45, 61, 14, 30, 46, 62, 15, 31, 47, 63], dtype=np.uint8)


def SB(arr):
    num_words = arr.shape[1]//4
    S = arr.copy()
    for i in range(num_words):
        to_sub = 0
        for j in range(4):
            pos = 4*i+j
            to_sub += 2**(3-j)*arr[:, pos]
        S[:, 4*i:4*(i+1)] = np.unpackbits(Sbox[to_sub[:, None]], axis = 1)[:, -4:]
    return S

def P(arr):
    arr[:, PBox] = arr[:, np.arange(64)]
    return arr



def expand_key(k, t):
    ks = [0 for i in range(t)];
    key = k.copy()
    for r in range(t):
        ks[r] = key[:, :64]
        key = np.roll(key, 19, axis = 1)
        key[:, :4] = SB(key[:, :4])
        key[:, -23:-15] ^= np.unpackbits(np.uint8(r+1))
    return ks



# The encrypt function must adhere to this format, with p and k being binary matrices representing the plaintexts and the key, and the return value being a binary matrix as well.
def encrypt(p, k, r):
    ks = expand_key(k, r)
    c = p.copy()
    for i in range(r-1):
        c ^= ks[i]
        c = SB(c)
        c = P(c)
    return c^ks[-1]



# Convert array of integers to binary matrix
def convert_to_binary(arr):
    num_samples = len(arr)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    num_words = arr.shape[1]
    X = np.zeros((num_samples, num_words * WORD_SIZE), dtype=np.uint8)
    for i in range(num_words):
        for j in range(WORD_SIZE):
            X[:, i*WORD_SIZE + j] = (arr[:, i] >> (WORD_SIZE - 1 - j)) & 1
    return X

# Convert binary matrix to array of integers with overflow protection
def convert_from_binary(arr, _dtype=np.uint64):
    num_samples = len(arr)
    num_words = arr.shape[1] // WORD_SIZE
    if _dtype in [np.uint32, np.uint64]:
        max_shift = np.iinfo(_dtype).bits - 1
    else:
        max_shift = 63  # Default to 64-bit
        
    X = np.zeros((num_samples, num_words), dtype=_dtype)
    for i in range(num_words):
        result = np.zeros(num_samples, dtype=np.uint64)
        for j in range(WORD_SIZE):
            shift = WORD_SIZE - 1 - j
            if shift > max_shift:
                continue  # Skip shifts that would cause overflow
            result = np.add(result, np.left_shift(arr[:, i*WORD_SIZE + j].astype(np.uint64), shift), casting='unsafe')
        X[:, i] = result.astype(_dtype)
    return X

def check_testvector():
    p = np.zeros((1, 64), dtype = np.uint8)
    k = np.zeros((1, 80), dtype = np.uint8)
    C = convert_from_binary(encrypt(p,k,32))
    Chex = hex(C[0][0])
    assert Chex == "0x5579c1387b228445"

check_testvector()



