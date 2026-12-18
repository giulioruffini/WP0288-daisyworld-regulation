"""Lossless codes for albedo, temperature and irradiance records."""
from itertools import product
from math import comb

import numpy as np


class BitWriter:
    def __init__(self):
        self.bits = []

    def write(self, value, width):
        for i in range(width - 1, -1, -1):
            self.bits.append((value >> i) & 1)

    def gamma(self, value):
        """Elias gamma of value >= 1: (k-1) zeros, then the k bits of value."""
        k = value.bit_length()
        self.bits.extend([0] * (k - 1))
        self.write(value, k)

    def __len__(self):
        return len(self.bits)


class BitReader:
    def __init__(self, bits):
        self.bits, self.i = bits, 0

    def read(self, width):
        v = 0
        for _ in range(width):
            v = (v << 1) | self.bits[self.i]
            self.i += 1
        return v

    def gamma(self):
        k = 1
        while self.bits[self.i] == 0:
            k += 1
            self.i += 1
        self.i += 1
        v = 1
        for _ in range(k - 1):
            v = (v << 1) | self.bits[self.i]
            self.i += 1
        return v


def _ptr_width(j):
    """Bits needed for a pointer into a dictionary that currently holds j phrases."""
    return max(1, (j - 1).bit_length()) if j > 1 else 0


# --------------------------------------------------------------- LZ78 codec
def lz78_encode(sym, A):
    """Emit an exact prefix-free LZ78 bitstream. Returns (bits, n_phrases)."""
    sym = [int(v) for v in sym]
    sw = max(1, (A - 1).bit_length())
    bw = BitWriter()
    bw.gamma(len(sym) + 1)
    bw.gamma(A)

    trie = {}                 # (parent_index, symbol) -> child_index
    n_ph, i = 1, 0            # phrase 0 is the empty root
    while i < len(sym):
        node, j = 0, i
        while j < len(sym) and (node, sym[j]) in trie:
            node = trie[(node, sym[j])]
            j += 1
        bw.write(node, _ptr_width(n_ph))
        if j < len(sym):
            bw.write(sym[j], sw)
            trie[(node, sym[j])] = n_ph
            n_ph += 1
            j += 1
        else:
            bw.write(0, sw)   # terminal partial phrase: symbol field present but unused
        i = j
    return bw.bits, n_ph


def lz78_decode(bits):
    """Reconstruct the symbol list from the bitstream alone."""
    br = BitReader(bits)
    n = br.gamma() - 1
    A = br.gamma()
    sw = max(1, (A - 1).bit_length())

    phrases = {0: []}
    out, n_ph = [], 1
    while len(out) < n:
        node = br.read(_ptr_width(n_ph))
        s = br.read(sw)
        prefix = phrases[node]
        if len(out) + len(prefix) >= n:
            out.extend(prefix[: n - len(out)])
            break
        out.extend(prefix)
        out.append(s)
        phrases[n_ph] = prefix + [s]
        n_ph += 1
    return out


def exact_lz78_bits(sym, A):
    """Exact emitted length in bits, verified by round-trip."""
    bits, n_ph = lz78_encode(sym, A)
    assert lz78_decode(bits) == [int(v) for v in sym], "LZ78 round-trip failed"
    return len(bits), n_ph


def rank_set(locations):
    """Colexicographic rank, positions indexed from 0."""
    return sum(comb(i,r) for r,i in enumerate(locations,1))


def unrank_set(rank,n,k):
    assert 0<=rank<comb(n,k)
    i=n-1
    selected=[]
    for r in range(k,0,-1):
        while comb(i,r)>rank:
            i-=1
        selected.append(i)
        rank-=comb(i,r)
        i-=1
    assert rank==0
    return set(selected)


def uint(number,width):
    assert 0<=number<(1<<width)
    return format(number,f'0{width}b') if width else ''


def grouped_bins(x):
    groups={}
    for i,c in enumerate(x):
        groups.setdefault(int(c),[]).append(i)
    for c in sorted(groups):
        yield groups[c]


def encode_word(b,x):
    """m and x are given to the decoder. Each group has a known size."""
    pieces=['0']
    for group in grouped_bins(x):
        n=len(group)
        locations=[j for j,i in enumerate(group) if b[i]]
        u=len(locations)
        pieces.append(uint(u,n.bit_length()))
        pieces.append(uint(rank_set(locations),(comb(n,u)-1).bit_length()))
    ranked=''.join(pieces)
    return ranked if len(ranked)<=len(b)+1 else '1'+''.join(map(str,b))


def recover_word(stream,x):
    assert set(stream)<={'0','1'}
    if stream[0]=='1':
        assert len(stream)==len(x)+1
        return [int(c) for c in stream[1:]]
    b=[None]*len(x)
    pos=1
    for group in grouped_bins(x):
        n=len(group)
        width=n.bit_length()
        u=int(stream[pos:pos+width],2)
        assert 0<=u<=n
        pos+=width
        width=(comb(n,u)-1).bit_length()
        rank=int(stream[pos:pos+width] or '0',2)
        pos+=width
        bright=unrank_set(rank,n,u)
        for j,i in enumerate(group):
            b[i]=int(j in bright)
    assert pos==len(stream) and None not in b
    return b


def check_code():
    for m in range(1,8):
        for x in product((291,295),repeat=m):
            codes=[]
            for b in product((0,1),repeat=m):
                z=encode_word(b,x)
                assert recover_word(z,x)==list(b)
                codes.append(z)
            codes.sort()
            assert not any(b.startswith(a) for a,b in zip(codes,codes[1:]))
    for x,b in [([297]*256,[0]*256),([293,294]*128,[1,0]*128),
                ([295]*256,[0,1]*128),([295]*256,[1]*256)]:
        assert recover_word(encode_word(b,x),x)==b


def decode_kelvin(first):
    """The first integer bin decides the first bit. No extra light input."""
    reconstructed=[int(first[0]>=296)]
    for k in first[1:]:
        reconstructed.append(0 if k<=286 else 1 if k>=304 else reconstructed[-1])
    return np.array(reconstructed)
