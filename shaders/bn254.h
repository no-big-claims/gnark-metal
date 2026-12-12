// BN254 base field (Fp), scalar field (Fr), and G1 curve operations for Apple Metal.
// Montgomery form: elements stored as a*R mod p where R = 2^256.

#ifndef BN254_H
#define BN254_H

#include <metal_stdlib>
using namespace metal;

// ============================================================
// Types
// ============================================================

struct Fp {
    uint limbs[8]; // 256-bit, little-endian 32-bit limbs
};

struct Fr {
    uint limbs[8];
};

struct G1Affine {
    Fp x;
    Fp y;
};

struct G1Jacobian {
    Fp x;
    Fp y;
    Fp z;
};

// ============================================================
// Constants — BN254 base field Fp
// ============================================================

// p = 21888242871839275222246405745257275088696311157297823662689037894645226208583
constant uint FP_P[8] = {
    0xd87cfd47, 0x3c208c16, 0x6871ca8d, 0x97816a91,
    0x8181585d, 0xb85045b6, 0xe131a029, 0x30644e72
};

// -p^{-1} mod 2^32 (Montgomery parameter)
constant uint FP_INV = 0xe4866389u;

// R mod p (Montgomery one)
constant uint FP_ONE[8] = {
    0xc58f0d9d, 0xd35d438d, 0xf5c70b3d, 0x0a78eb28,
    0x7879462c, 0x666ea36f, 0x9a07df2f, 0x0e0a77c1
};

// ============================================================
// Constants — BN254 scalar field Fr
// ============================================================

// r = 21888242871839275222246405745257275088548364400416034343698204186575808495617
constant uint FR_P[8] = {
    0xf0000001, 0x43e1f593, 0x79b97091, 0x2833e848,
    0x8181585d, 0xb85045b6, 0xe131a029, 0x30644e72
};

constant uint FR_INV = 0xefffffffu;

// ============================================================
// Fp arithmetic
// ============================================================

inline bool fp_is_zero(Fp a) {
    uint acc = 0;
    for (uint i = 0; i < 8; i++) acc |= a.limbs[i];
    return acc == 0;
}

inline bool fp_gte_p(Fp a) {
    for (int i = 7; i >= 0; i--) {
        if (a.limbs[i] > FP_P[i]) return true;
        if (a.limbs[i] < FP_P[i]) return false;
    }
    return true;
}

inline Fp fp_add(Fp a, Fp b) {
    Fp r;
    uint carry = 0;
    for (uint i = 0; i < 8; i++) {
        uint s = a.limbs[i] + carry;
        uint c1 = uint(s < a.limbs[i]);
        uint s2 = s + b.limbs[i];
        uint c2 = uint(s2 < s);
        r.limbs[i] = s2;
        carry = c1 + c2;
    }
    if (carry || fp_gte_p(r)) {
        uint borrow = 0;
        for (uint i = 0; i < 8; i++) {
            uint diff = r.limbs[i] - FP_P[i];
            uint b1 = uint(r.limbs[i] < FP_P[i]);
            uint diff2 = diff - borrow;
            uint b2 = uint(diff < borrow);
            r.limbs[i] = diff2;
            borrow = b1 + b2;
        }
    }
    return r;
}

inline Fp fp_sub(Fp a, Fp b) {
    Fp r;
    uint borrow = 0;
    for (uint i = 0; i < 8; i++) {
        uint diff = a.limbs[i] - b.limbs[i];
        uint b1 = uint(a.limbs[i] < b.limbs[i]);
        uint diff2 = diff - borrow;
        uint b2 = uint(diff < borrow);
        r.limbs[i] = diff2;
        borrow = b1 + b2;
    }
    if (borrow) {
        uint carry = 0;
        for (uint i = 0; i < 8; i++) {
            uint tmp = r.limbs[i] + FP_P[i];
            uint cc1 = uint(tmp < r.limbs[i]);
            uint s2 = tmp + carry;
            uint cc2 = uint(s2 < tmp);
            r.limbs[i] = s2;
            carry = cc1 + cc2;
        }
    }
    return r;
}

inline Fp fp_neg(Fp a) {
    if (fp_is_zero(a)) return a;
    Fp p;
    for (uint i = 0; i < 8; i++) p.limbs[i] = FP_P[i];
    return fp_sub(p, a);
}

// CIOS Montgomery multiplication: a * b * R^{-1} mod p
inline Fp fp_mul(Fp a, Fp b) {
    uint t[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

    for (uint i = 0; i < 8; i++) {
        uint C = 0;
        for (uint j = 0; j < 8; j++) {
            uint lo = a.limbs[j] * b.limbs[i];
            uint hi = metal::mulhi(a.limbs[j], b.limbs[i]);
            uint s1 = lo + C;
            uint c1 = uint(s1 < lo);
            uint s2 = t[j] + s1;
            uint c2 = uint(s2 < t[j]);
            t[j] = s2;
            C = hi + c1 + c2;
        }
        uint s = t[8] + C;
        uint carry_out = uint(s < t[8]);
        t[8] = s;
        t[9] = carry_out;

        uint m = t[0] * FP_INV;
        {
            uint lo = m * FP_P[0];
            uint hi = metal::mulhi(m, FP_P[0]);
            uint ss = t[0] + lo;
            C = hi + uint(ss < t[0]);
        }

        for (uint j = 1; j < 8; j++) {
            uint lo = m * FP_P[j];
            uint hi = metal::mulhi(m, FP_P[j]);
            uint s1 = lo + C;
            uint c1 = uint(s1 < lo);
            uint s2 = t[j] + s1;
            uint c2 = uint(s2 < t[j]);
            t[j - 1] = s2;
            C = hi + c1 + c2;
        }

        {
            uint s2 = t[8] + C;
            uint c2 = uint(s2 < t[8]);
            t[7] = s2;
            t[8] = t[9] + c2;
        }
    }

    Fp result;
    for (uint i = 0; i < 8; i++) result.limbs[i] = t[i];

    if (t[8] != 0 || fp_gte_p(result)) {
        uint borrow = 0;
        for (uint i = 0; i < 8; i++) {
            uint diff = result.limbs[i] - FP_P[i];
            uint b1 = uint(result.limbs[i] < FP_P[i]);
            uint diff2 = diff - borrow;
            uint b2 = uint(diff < borrow);
            result.limbs[i] = diff2;
            borrow = b1 + b2;
        }
    }

    return result;
}

inline Fp fp_square(Fp a) {
    return fp_mul(a, a);
}

inline Fp fp_double(Fp a) {
    return fp_add(a, a);
}

inline Fp fp_mul3(Fp a) {
    return fp_add(fp_double(a), a);
}

inline Fp fp_mul8(Fp a) {
    return fp_double(fp_double(fp_double(a)));
}

inline Fp fp_one() {
    Fp r;
    for (uint i = 0; i < 8; i++) r.limbs[i] = FP_ONE[i];
    return r;
}

inline Fp fp_zero() {
    Fp r;
    for (uint i = 0; i < 8; i++) r.limbs[i] = 0;
    return r;
}

// ============================================================
// Fr Montgomery reduction (for converting input scalars)
// ============================================================

inline bool fr_gte_p(Fr a) {
    for (int i = 7; i >= 0; i--) {
        if (a.limbs[i] > FR_P[i]) return true;
        if (a.limbs[i] < FR_P[i]) return false;
    }
    return true;
}

inline Fr fr_mul(Fr a, Fr b) {
    uint t[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

    for (uint i = 0; i < 8; i++) {
        uint C = 0;
        for (uint j = 0; j < 8; j++) {
            uint lo = a.limbs[j] * b.limbs[i];
            uint hi = metal::mulhi(a.limbs[j], b.limbs[i]);
            uint s1 = lo + C;
            uint c1 = uint(s1 < lo);
            uint s2 = t[j] + s1;
            uint c2 = uint(s2 < t[j]);
            t[j] = s2;
            C = hi + c1 + c2;
        }
        uint s = t[8] + C;
        uint co = uint(s < t[8]);
        t[8] = s;
        t[9] = co;

        uint m = t[0] * FR_INV;
        {
            uint lo = m * FR_P[0];
            uint hi = metal::mulhi(m, FR_P[0]);
            uint ss = t[0] + lo;
            C = hi + uint(ss < t[0]);
        }
        for (uint j = 1; j < 8; j++) {
            uint lo = m * FR_P[j];
            uint hi = metal::mulhi(m, FR_P[j]);
            uint s1 = lo + C;
            uint c1 = uint(s1 < lo);
            uint s2 = t[j] + s1;
            uint c2 = uint(s2 < t[j]);
            t[j - 1] = s2;
            C = hi + c1 + c2;
        }
        {
            uint s2 = t[8] + C;
            uint c2 = uint(s2 < t[8]);
            t[7] = s2;
            t[8] = t[9] + c2;
        }
    }

    Fr result;
    for (uint i = 0; i < 8; i++) result.limbs[i] = t[i];

    if (t[8] != 0 || fr_gte_p(result)) {
        uint borrow = 0;
        for (uint i = 0; i < 8; i++) {
            uint diff = result.limbs[i] - FR_P[i];
            uint b1 = uint(result.limbs[i] < FR_P[i]);
            uint diff2 = diff - borrow;
            uint b2 = uint(diff < borrow);
            result.limbs[i] = diff2;
            borrow = b1 + b2;
        }
    }
    return result;
}

inline Fr fr_from_mont(Fr a) {
    Fr one;
    for (uint i = 0; i < 8; i++) one.limbs[i] = 0;
    one.limbs[0] = 1;
    return fr_mul(a, one);
}

// ============================================================
// G1 curve operations (Jacobian coordinates, a=0)
// ============================================================

inline G1Jacobian g1_identity() {
    G1Jacobian p;
    p.x = fp_one();
    p.y = fp_one();
    p.z = fp_zero();
    return p;
}

inline bool g1_is_identity(G1Jacobian p) {
    return fp_is_zero(p.z);
}

// gnark-crypto encodes affine infinity as (0, 0). This pair is not a curve
// point for BN254, so it must never be promoted to Jacobian coordinates with
// Z=1 or accumulated as an ordinary proving-key point.
inline bool g1_affine_is_identity(G1Affine p) {
    return fp_is_zero(p.x) && fp_is_zero(p.y);
}

// Doubling: 2P in Jacobian (a=0 short Weierstrass, EFD dbl-2009-l)
inline G1Jacobian g1_double(G1Jacobian p) {
    if (g1_is_identity(p)) return p;

    Fp A = fp_square(p.x);
    Fp B = fp_square(p.y);
    Fp C = fp_square(B);
    Fp xpb = fp_add(p.x, B);
    Fp D = fp_double(fp_sub(fp_sub(fp_square(xpb), A), C));
    Fp E = fp_mul3(A);
    Fp F = fp_square(E);

    Fp X3 = fp_sub(F, fp_double(D));
    Fp Y3 = fp_sub(fp_mul(E, fp_sub(D, X3)), fp_mul8(C));
    Fp Z3 = fp_double(fp_mul(p.y, p.z));

    G1Jacobian r;
    r.x = X3;
    r.y = Y3;
    r.z = Z3;
    return r;
}

inline G1Jacobian g1_from_affine(G1Affine a) {
    if (g1_affine_is_identity(a)) return g1_identity();
    G1Jacobian j;
    j.x = a.x;
    j.y = a.y;
    j.z = fp_one();
    return j;
}

// Mixed addition: P (Jacobian) + Q (Affine), EFD madd-2007-bl
inline G1Jacobian g1_add_mixed(G1Jacobian p, G1Affine q) {
    if (g1_affine_is_identity(q)) return p;
    if (g1_is_identity(p)) return g1_from_affine(q);

    Fp Z1Z1 = fp_square(p.z);
    Fp U2 = fp_mul(q.x, Z1Z1);
    Fp S2 = fp_mul(q.y, fp_mul(p.z, Z1Z1));
    Fp H = fp_sub(U2, p.x);
    Fp r = fp_double(fp_sub(S2, p.y));

    if (fp_is_zero(H)) {
        if (fp_is_zero(r)) return g1_double(p);
        return g1_identity();
    }

    Fp HH = fp_square(H);
    Fp I = fp_double(fp_double(HH));
    Fp J = fp_mul(H, I);
    Fp V = fp_mul(p.x, I);

    Fp X3 = fp_sub(fp_sub(fp_square(r), J), fp_double(V));
    Fp Y3 = fp_sub(fp_mul(r, fp_sub(V, X3)), fp_double(fp_mul(p.y, J)));
    Fp Z3 = fp_sub(fp_sub(fp_square(fp_add(p.z, H)), Z1Z1), HH);

    G1Jacobian res;
    res.x = X3;
    res.y = Y3;
    res.z = Z3;
    return res;
}

// Full Jacobian addition: P + Q
inline G1Jacobian g1_add(G1Jacobian p, G1Jacobian q) {
    if (g1_is_identity(p)) return q;
    if (g1_is_identity(q)) return p;

    Fp Z1Z1 = fp_square(p.z);
    Fp Z2Z2 = fp_square(q.z);
    Fp U1 = fp_mul(p.x, Z2Z2);
    Fp U2 = fp_mul(q.x, Z1Z1);
    Fp S1 = fp_mul(fp_mul(p.y, q.z), Z2Z2);
    Fp S2 = fp_mul(fp_mul(q.y, p.z), Z1Z1);

    Fp H = fp_sub(U2, U1);
    Fp r = fp_sub(S2, S1);

    if (fp_is_zero(H)) {
        if (fp_is_zero(r)) return g1_double(p);
        return g1_identity();
    }

    Fp HH = fp_square(H);
    Fp HHH = fp_mul(H, HH);
    Fp V = fp_mul(U1, HH);

    Fp X3 = fp_sub(fp_sub(fp_square(r), HHH), fp_double(V));
    Fp Y3 = fp_sub(fp_mul(r, fp_sub(V, X3)), fp_mul(S1, HHH));
    Fp Z3 = fp_mul(fp_mul(p.z, q.z), H);

    G1Jacobian res;
    res.x = X3;
    res.y = Y3;
    res.z = Z3;
    return res;
}

#endif // BN254_H
