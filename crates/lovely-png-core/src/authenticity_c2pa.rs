//! Pillar 4: Pure-Rust Offline C2PA JUMBF + CBOR Parser & `c2pa.hash.data` Integrity Verifier
//! Pillar 3 Enhancements: DWT-DCT Invisible Watermark Probe & Extended AI Platform Registry
//!
//! Zero external cryptography crates: includes FIPS 180-4 SHA-256 / SHA-384 / SHA-512,
//! RFC 8949 CBOR decoding, ISO/IEC 19566-5 JUMBF box parsing, ASN.1 DER X.509 extraction,
//! PNG/JPEG/WebP container extractors, Haar DWT + 4x4 DCT watermark probing, and Chinese/Global
//! AI platform metadata fingerprint matching.

use crate::types::RgbaImageBuffer;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;
use std::fmt;

// ---------------------------------------------------------------------------
// Constants & Safety Limits
// ---------------------------------------------------------------------------

const MAX_CBOR_DEPTH: usize = 32;
const MAX_CBOR_ITEMS: usize = 100_000;
const MAX_CBOR_BYTES_ALLOC: usize = 16 * 1024 * 1024;
const MAX_JUMBF_DEPTH: usize = 16;
const MAX_JUMBF_BOXES: usize = 4_096;
const MAX_JUMBF_BYTES: usize = 32 * 1024 * 1024;

/// PNG 8-byte file signature.
const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Known C2PA / JUMBF 16-byte Type UUIDs.
const UUID_C2PA_STORE: [u8; 16] = [
    0x63, 0x32, 0x70, 0x61, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const UUID_C2PA_MANIFEST: [u8; 16] = [
    0x63, 0x32, 0x6D, 0x61, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const UUID_C2PA_ASSERTIONS: [u8; 16] = [
    0x63, 0x32, 0x61, 0x73, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const UUID_C2PA_CLAIM: [u8; 16] = [
    0x63, 0x32, 0x63, 0x6C, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const UUID_C2PA_SIGNATURE: [u8; 16] = [
    0x63, 0x32, 0x63, 0x73, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Diffusers `StableDiffusionPipeline` canonical 48-bit invisible watermark payload (`0xB3EC907BB19E`).
const DIFFUSERS_SDV1_48BIT: [u8; 6] = [0xB3, 0xEC, 0x90, 0x7B, 0xB1, 0x9E];
/// Canonical 32-bit `SDV2` ASCII payload (`0x53445632`).
const SDV2_32BIT: [u8; 4] = *b"SDV2";
/// Canonical 32-bit `SDV1` ASCII payload (`0x53445631`).
const SDV1_32BIT: [u8; 4] = *b"SDV1";

// ---------------------------------------------------------------------------
// 1. Pure-Rust FIPS 180-4 SHA-256 / SHA-384 / SHA-512
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

const SHA512_H0: [u64; 8] = [
    0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
    0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
];

const SHA384_H0: [u64; 8] = [
    0xcbbb9d5dc1059ed8, 0x629a292a367cd507, 0x9159015a3070dd17, 0x152fecd8f70e5939,
    0x67332667ffc00b31, 0x8eb44a8768581511, 0xdb0c2e0d64f98fa7, 0x47b5481dbefa4fa4,
];

/// Streaming pure-Rust FIPS 180-4 SHA-256 hasher.
#[derive(Debug, Clone)]
pub struct Sha256Hasher {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_bytes: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    pub fn new() -> Self {
        Self {
            state: SHA256_H0,
            buffer: [0u8; 64],
            buffer_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);

        if self.buffer_len > 0 {
            let need = 64 - self.buffer_len;
            if data.len() < need {
                self.buffer[self.buffer_len..self.buffer_len + data.len()].copy_from_slice(data);
                self.buffer_len += data.len();
                return;
            }
            self.buffer[self.buffer_len..64].copy_from_slice(&data[..need]);
            let block = self.buffer;
            self.compress(&block);
            self.buffer_len = 0;
            data = &data[need..];
        }

        let mut chunks = data.chunks_exact(64);
        for chunk in chunks.by_ref() {
            let mut block = [0u8; 64];
            block.copy_from_slice(chunk);
            self.compress(&block);
        }

        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.buffer[..rem.len()].copy_from_slice(rem);
            self.buffer_len = rem.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bytes.wrapping_mul(8);
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;

        if self.buffer_len > 56 {
            for b in &mut self.buffer[self.buffer_len..64] {
                *b = 0;
            }
            let block = self.buffer;
            self.compress(&block);
            self.buffer_len = 0;
        }

        for b in &mut self.buffer[self.buffer_len..56] {
            *b = 0;
        }
        self.buffer[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

/// Shared streaming engine for FIPS 180-4 SHA-512 and SHA-384.
#[derive(Debug, Clone)]
struct Sha512Core {
    state: [u64; 8],
    buffer: [u8; 128],
    buffer_len: usize,
    total_bytes: u128,
}

impl Sha512Core {
    fn new(iv: [u64; 8]) -> Self {
        Self {
            state: iv,
            buffer: [0u8; 128],
            buffer_len: 0,
            total_bytes: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u128);

        if self.buffer_len > 0 {
            let need = 128 - self.buffer_len;
            if data.len() < need {
                self.buffer[self.buffer_len..self.buffer_len + data.len()].copy_from_slice(data);
                self.buffer_len += data.len();
                return;
            }
            self.buffer[self.buffer_len..128].copy_from_slice(&data[..need]);
            let block = self.buffer;
            self.compress(&block);
            self.buffer_len = 0;
            data = &data[need..];
        }

        let mut chunks = data.chunks_exact(128);
        for chunk in chunks.by_ref() {
            let mut block = [0u8; 128];
            block.copy_from_slice(chunk);
            self.compress(&block);
        }

        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.buffer[..rem.len()].copy_from_slice(rem);
            self.buffer_len = rem.len();
        }
    }

    fn finalize_words(mut self) -> [u64; 8] {
        let total_bits = self.total_bytes.wrapping_mul(8);
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;

        if self.buffer_len > 112 {
            for b in &mut self.buffer[self.buffer_len..128] {
                *b = 0;
            }
            let block = self.buffer;
            self.compress(&block);
            self.buffer_len = 0;
        }

        for b in &mut self.buffer[self.buffer_len..112] {
            *b = 0;
        }
        self.buffer[112..128].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);
        self.state
    }

    fn compress(&mut self, block: &[u8; 128]) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes([
                block[i * 8],
                block[i * 8 + 1],
                block[i * 8 + 2],
                block[i * 8 + 3],
                block[i * 8 + 4],
                block[i * 8 + 5],
                block[i * 8 + 6],
                block[i * 8 + 7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

/// Streaming pure-Rust FIPS 180-4 SHA-384 hasher.
#[derive(Debug, Clone)]
pub struct Sha384Hasher {
    core: Sha512Core,
}

impl Default for Sha384Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha384Hasher {
    pub fn new() -> Self {
        Self {
            core: Sha512Core::new(SHA384_H0),
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.core.update(data);
    }

    pub fn finalize(self) -> [u8; 48] {
        let words = self.core.finalize_words();
        let mut out = [0u8; 48];
        for (i, word) in words.iter().take(6).enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Streaming pure-Rust FIPS 180-4 SHA-512 hasher.
#[derive(Debug, Clone)]
pub struct Sha512Hasher {
    core: Sha512Core,
}

impl Default for Sha512Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512Hasher {
    pub fn new() -> Self {
        Self {
            core: Sha512Core::new(SHA512_H0),
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.core.update(data);
    }

    pub fn finalize(self) -> [u8; 64] {
        let words = self.core.finalize_words();
        let mut out = [0u8; 64];
        for (i, word) in words.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// One-shot pure-Rust SHA-256 digest.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize()
}

/// One-shot pure-Rust SHA-384 digest.
pub fn sha384(data: &[u8]) -> [u8; 48] {
    let mut h = Sha384Hasher::new();
    h.update(data);
    h.finalize()
}

/// One-shot pure-Rust SHA-512 digest.
pub fn sha512(data: &[u8]) -> [u8; 64] {
    let mut h = Sha512Hasher::new();
    h.update(data);
    h.finalize()
}

/// Formats bytes as lowercase hexadecimal.
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

// ---------------------------------------------------------------------------
// 2. Pure-Rust RFC 8949 CBOR Decoder
// ---------------------------------------------------------------------------

/// Decoded RFC 8949 CBOR value tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CborValue {
    Unsigned(u64),
    Negative(i128),
    Bytes(Vec<u8>),
    Text(String),
    Array(Vec<CborValue>),
    Map(Vec<(CborValue, CborValue)>),
    Bool(bool),
    Null,
    Float(f64),
    Tag(u64, Box<CborValue>),
}

impl CborValue {
    pub fn unwrap_tag(&self) -> &CborValue {
        let mut cur = self;
        while let CborValue::Tag(_, inner) = cur {
            cur = inner;
        }
        cur
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self.unwrap_tag() {
            CborValue::Unsigned(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_i128(&self) -> Option<i128> {
        match self.unwrap_tag() {
            CborValue::Unsigned(v) => Some(*v as i128),
            CborValue::Negative(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self.unwrap_tag() {
            CborValue::Bytes(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self.unwrap_tag() {
            CborValue::Text(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[CborValue]> {
        match self.unwrap_tag() {
            CborValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_map(&self) -> Option<&[(CborValue, CborValue)]> {
        match self.unwrap_tag() {
            CborValue::Map(m) => Some(m.as_slice()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self.unwrap_tag() {
            CborValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn map_get_str(&self, key: &str) -> Option<&CborValue> {
        self.as_map()?.iter().find_map(|(k, v)| {
            if k.as_str() == Some(key) {
                Some(v)
            } else {
                None
            }
        })
    }

    pub fn map_get_int(&self, key: i128) -> Option<&CborValue> {
        self.as_map()?.iter().find_map(|(k, v)| {
            if k.as_i128() == Some(key) {
                Some(v)
            } else {
                None
            }
        })
    }
}

/// Errors produced by the RFC 8949 CBOR decoder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CborError {
    UnexpectedEof,
    MaxDepthExceeded,
    MemoryLimitExceeded,
    ItemLimitExceeded,
    InvalidAdditionalInfo(u8),
    UnexpectedBreak,
    InvalidIndefiniteChunk,
    InvalidUtf8,
}

impl fmt::Display for CborError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CborError::UnexpectedEof => write!(f, "unexpected end of CBOR input"),
            CborError::MaxDepthExceeded => write!(f, "CBOR recursion depth limit exceeded"),
            CborError::MemoryLimitExceeded => write!(f, "CBOR memory allocation cap exceeded"),
            CborError::ItemLimitExceeded => write!(f, "CBOR item count cap exceeded"),
            CborError::InvalidAdditionalInfo(ai) => {
                write!(f, "invalid CBOR additional info: {ai}")
            }
            CborError::UnexpectedBreak => write!(f, "unexpected CBOR break code"),
            CborError::InvalidIndefiniteChunk => {
                write!(f, "invalid chunk inside indefinite-length CBOR string")
            }
            CborError::InvalidUtf8 => write!(f, "invalid UTF-8 in CBOR text string"),
        }
    }
}

impl std::error::Error for CborError {}

struct CborDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    items: usize,
    bytes_allocated: usize,
}

impl<'a> CborDecoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            items: 0,
            bytes_allocated: 0,
        }
    }

    fn read_u8(&mut self) -> Result<u8, CborError> {
        if self.pos >= self.data.len() {
            return Err(CborError::UnexpectedEof);
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], CborError> {
        let end = self.pos.checked_add(len).ok_or(CborError::UnexpectedEof)?;
        if end > self.data.len() {
            return Err(CborError::UnexpectedEof);
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn reserve_bytes(&mut self, len: usize) -> Result<(), CborError> {
        let next = self
            .bytes_allocated
            .checked_add(len)
            .ok_or(CborError::MemoryLimitExceeded)?;
        if next > MAX_CBOR_BYTES_ALLOC {
            return Err(CborError::MemoryLimitExceeded);
        }
        self.bytes_allocated = next;
        Ok(())
    }

    fn count_item(&mut self) -> Result<(), CborError> {
        self.items += 1;
        if self.items > MAX_CBOR_ITEMS {
            return Err(CborError::ItemLimitExceeded);
        }
        Ok(())
    }

    fn read_arg(&mut self, ai: u8) -> Result<u64, CborError> {
        match ai {
            0..=23 => Ok(ai as u64),
            24 => Ok(self.read_u8()? as u64),
            25 => {
                let b = self.read_exact(2)?;
                Ok(u16::from_be_bytes([b[0], b[1]]) as u64)
            }
            26 => {
                let b = self.read_exact(4)?;
                Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as u64)
            }
            27 => {
                let b = self.read_exact(8)?;
                Ok(u64::from_be_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ]))
            }
            _ => Err(CborError::InvalidAdditionalInfo(ai)),
        }
    }

    fn decode_value(&mut self, depth: usize) -> Result<CborValue, CborError> {
        if depth > MAX_CBOR_DEPTH {
            return Err(CborError::MaxDepthExceeded);
        }
        self.count_item()?;
        let ib = self.read_u8()?;
        let major = ib >> 5;
        let ai = ib & 0x1F;

        match major {
            0 => {
                let v = self.read_arg(ai)?;
                Ok(CborValue::Unsigned(v))
            }
            1 => {
                let v = self.read_arg(ai)?;
                Ok(CborValue::Negative(-1i128 - (v as i128)))
            }
            2 => {
                if ai == 31 {
                    let mut out = Vec::new();
                    loop {
                        if self.pos >= self.data.len() {
                            return Err(CborError::UnexpectedEof);
                        }
                        if self.data[self.pos] == 0xFF {
                            self.pos += 1;
                            break;
                        }
                        self.count_item()?;
                        let cb = self.read_u8()?;
                        if (cb >> 5) != 2 || (cb & 0x1F) == 31 {
                            return Err(CborError::InvalidIndefiniteChunk);
                        }
                        let chunk_len = usize::try_from(self.read_arg(cb & 0x1F)?)
                            .map_err(|_| CborError::MemoryLimitExceeded)?;
                        self.reserve_bytes(chunk_len)?;
                        let chunk = self.read_exact(chunk_len)?;
                        out.extend_from_slice(chunk);
                    }
                    Ok(CborValue::Bytes(out))
                } else {
                    let len = usize::try_from(self.read_arg(ai)?)
                        .map_err(|_| CborError::MemoryLimitExceeded)?;
                    if len > self.data.len().saturating_sub(self.pos) {
                        return Err(CborError::UnexpectedEof);
                    }
                    self.reserve_bytes(len)?;
                    let slice = self.read_exact(len)?;
                    Ok(CborValue::Bytes(slice.to_vec()))
                }
            }
            3 => {
                if ai == 31 {
                    let mut out = String::new();
                    loop {
                        if self.pos >= self.data.len() {
                            return Err(CborError::UnexpectedEof);
                        }
                        if self.data[self.pos] == 0xFF {
                            self.pos += 1;
                            break;
                        }
                        self.count_item()?;
                        let cb = self.read_u8()?;
                        if (cb >> 5) != 3 || (cb & 0x1F) == 31 {
                            return Err(CborError::InvalidIndefiniteChunk);
                        }
                        let chunk_len = usize::try_from(self.read_arg(cb & 0x1F)?)
                            .map_err(|_| CborError::MemoryLimitExceeded)?;
                        self.reserve_bytes(chunk_len)?;
                        let chunk = self.read_exact(chunk_len)?;
                        let s = std::str::from_utf8(chunk).map_err(|_| CborError::InvalidUtf8)?;
                        out.push_str(s);
                    }
                    Ok(CborValue::Text(out))
                } else {
                    let len = usize::try_from(self.read_arg(ai)?)
                        .map_err(|_| CborError::MemoryLimitExceeded)?;
                    if len > self.data.len().saturating_sub(self.pos) {
                        return Err(CborError::UnexpectedEof);
                    }
                    self.reserve_bytes(len)?;
                    let slice = self.read_exact(len)?;
                    let s = std::str::from_utf8(slice).map_err(|_| CborError::InvalidUtf8)?;
                    Ok(CborValue::Text(s.to_owned()))
                }
            }
            4 => {
                if ai == 31 {
                    let mut arr = Vec::new();
                    loop {
                        if self.pos >= self.data.len() {
                            return Err(CborError::UnexpectedEof);
                        }
                        if self.data[self.pos] == 0xFF {
                            self.pos += 1;
                            break;
                        }
                        arr.push(self.decode_value(depth + 1)?);
                    }
                    Ok(CborValue::Array(arr))
                } else {
                    let len = usize::try_from(self.read_arg(ai)?)
                        .map_err(|_| CborError::ItemLimitExceeded)?;
                    if len > MAX_CBOR_ITEMS || len > self.data.len().saturating_sub(self.pos) {
                        return Err(CborError::UnexpectedEof);
                    }
                    let mut arr = Vec::with_capacity(len.min(1024));
                    for _ in 0..len {
                        arr.push(self.decode_value(depth + 1)?);
                    }
                    Ok(CborValue::Array(arr))
                }
            }
            5 => {
                if ai == 31 {
                    let mut map = Vec::new();
                    loop {
                        if self.pos >= self.data.len() {
                            return Err(CborError::UnexpectedEof);
                        }
                        if self.data[self.pos] == 0xFF {
                            self.pos += 1;
                            break;
                        }
                        let k = self.decode_value(depth + 1)?;
                        let v = self.decode_value(depth + 1)?;
                        map.push((k, v));
                    }
                    Ok(CborValue::Map(map))
                } else {
                    let pairs = usize::try_from(self.read_arg(ai)?)
                        .map_err(|_| CborError::ItemLimitExceeded)?;
                    if pairs > MAX_CBOR_ITEMS
                        || pairs.saturating_mul(2) > self.data.len().saturating_sub(self.pos)
                    {
                        return Err(CborError::UnexpectedEof);
                    }
                    let mut map = Vec::with_capacity(pairs.min(512));
                    for _ in 0..pairs {
                        let k = self.decode_value(depth + 1)?;
                        let v = self.decode_value(depth + 1)?;
                        map.push((k, v));
                    }
                    Ok(CborValue::Map(map))
                }
            }
            6 => {
                let tag = self.read_arg(ai)?;
                let inner = self.decode_value(depth + 1)?;
                Ok(CborValue::Tag(tag, Box::new(inner)))
            }
            7 => match ai {
                20 => Ok(CborValue::Bool(false)),
                21 => Ok(CborValue::Bool(true)),
                22 | 23 => Ok(CborValue::Null),
                0..=19 => Ok(CborValue::Null),
                24 => {
                    let _simple = self.read_u8()?;
                    Ok(CborValue::Null)
                }
                25 => {
                    let b = self.read_exact(2)?;
                    let bits = u16::from_be_bytes([b[0], b[1]]);
                    Ok(CborValue::Float(decode_f16(bits)))
                }
                26 => {
                    let b = self.read_exact(4)?;
                    let v = f32::from_be_bytes([b[0], b[1], b[2], b[3]]);
                    Ok(CborValue::Float(v as f64))
                }
                27 => {
                    let b = self.read_exact(8)?;
                    let v = f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                    Ok(CborValue::Float(v))
                }
                31 => Err(CborError::UnexpectedBreak),
                _ => Err(CborError::InvalidAdditionalInfo(ai)),
            },
            _ => unreachable!(),
        }
    }
}

/// Decodes IEEE 754 binary16 (half-precision float) to `f64`.
fn decode_f16(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as f64;
    if exp == 0 {
        sign * (frac / 1024.0) * 2.0_f64.powi(-14)
    } else if exp == 31 {
        if frac == 0.0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (1.0 + frac / 1024.0) * 2.0_f64.powi(exp - 15)
    }
}

/// Decodes a single CBOR item from the start of `data`, returning `(value, bytes_consumed)`.
pub fn decode_cbor_prefix(data: &[u8]) -> Result<(CborValue, usize), CborError> {
    let mut dec = CborDecoder::new(data);
    let val = dec.decode_value(0)?;
    Ok((val, dec.pos))
}

/// Decodes a CBOR value from `data`.
pub fn decode_cbor(data: &[u8]) -> Result<CborValue, CborError> {
    let (val, _) = decode_cbor_prefix(data)?;
    Ok(val)
}

// ---------------------------------------------------------------------------
// 3. Pure-Rust ISO/IEC 19566-5 JUMBF Box Parser & Container Extractor
// ---------------------------------------------------------------------------

/// Byte range in the source file (`[start, start + length)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ByteRange {
    pub start: u64,
    pub length: u64,
}

/// Extracted JUMBF container payload and its source byte ranges.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedJumbfContainer {
    pub container_format: String,
    pub jumbf_bytes: Vec<u8>,
    pub envelope_ranges: Vec<ByteRange>,
    pub payload_ranges: Vec<ByteRange>,
    pub chunk_or_segment_index: Option<usize>,
    pub segments_reassembled: usize,
}

/// Parsed ISO/IEC 19566-5 `jumd` (JUMBF Description) box.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JumbfDesc {
    pub uuid: [u8; 16],
    pub uuid_hex: String,
    pub toggles: u8,
    pub label: Option<String>,
    pub id: Option<u32>,
    pub has_signature: bool,
}

/// Recursive ISO/IEC 19566-5 JUMBF box tree node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JumbfBox {
    pub box_type: String,
    pub offset: usize,
    pub size: usize,
    pub description: Option<JumbfDesc>,
    pub data: Vec<u8>,
    pub children: Vec<JumbfBox>,
}

/// Extracts JUMBF bytes and exact byte exclusion ranges from PNG (`caBX`), JPEG (`APP11`), or WebP (`C2PA`/`JUMB`/`caBX`).
pub fn extract_jumbf_from_container(raw_bytes: &[u8]) -> Option<ExtractedJumbfContainer> {
    if raw_bytes.len() >= 8 && raw_bytes[0..8] == PNG_SIG {
        return extract_jumbf_from_png(raw_bytes);
    }
    if raw_bytes.len() >= 4 && raw_bytes[0] == 0xFF && raw_bytes[1] == 0xD8 {
        return extract_jumbf_from_jpeg(raw_bytes);
    }
    if raw_bytes.len() >= 12 && &raw_bytes[0..4] == b"RIFF" && &raw_bytes[8..12] == b"WEBP" {
        return extract_jumbf_from_webp(raw_bytes);
    }
    None
}

fn extract_jumbf_from_png(raw: &[u8]) -> Option<ExtractedJumbfContainer> {
    let mut pos = 8usize;
    let mut chunk_idx = 0usize;
    let mut jumbf_bytes = Vec::new();
    let mut envelope_ranges = Vec::new();
    let mut payload_ranges = Vec::new();
    let mut first_idx = None;
    let mut count = 0usize;

    while pos + 12 <= raw.len() {
        let len = u32::from_be_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        let ctype = &raw[pos + 4..pos + 8];
        let total = match 12usize.checked_add(len) {
            Some(v) if pos + v <= raw.len() => v,
            _ => break,
        };
        if ctype == b"caBX" || ctype.eq_ignore_ascii_case(b"caBX") {
            if jumbf_bytes.len().saturating_add(len) <= MAX_JUMBF_BYTES {
                jumbf_bytes.extend_from_slice(&raw[pos + 8..pos + 8 + len]);
            }
            envelope_ranges.push(ByteRange {
                start: pos as u64,
                length: total as u64,
            });
            payload_ranges.push(ByteRange {
                start: (pos + 8) as u64,
                length: len as u64,
            });
            if first_idx.is_none() {
                first_idx = Some(chunk_idx);
            }
            count += 1;
        }
        pos += total;
        chunk_idx += 1;
        if ctype == b"IEND" {
            break;
        }
    }

    if count == 0 || jumbf_bytes.is_empty() {
        return None;
    }
    Some(ExtractedJumbfContainer {
        container_format: "PNG".to_owned(),
        jumbf_bytes,
        envelope_ranges,
        payload_ranges,
        chunk_or_segment_index: first_idx,
        segments_reassembled: count,
    })
}

struct JpegXtSegment<'a> {
    seq_z: u32,
    box_header_and_payload: &'a [u8],
    payload_only: &'a [u8],
    envelope_range: ByteRange,
    payload_range: ByteRange,
    seg_index: usize,
}

fn extract_jumbf_from_jpeg(raw: &[u8]) -> Option<ExtractedJumbfContainer> {
    let mut pos = 2usize; // skip FF D8
    let mut seg_idx = 0usize;
    let mut groups: BTreeMap<u16, Vec<JpegXtSegment<'_>>> = BTreeMap::new();

    while pos + 2 <= raw.len() {
        // Align to 0xFF marker prefix
        if raw[pos] != 0xFF {
            pos += 1;
            continue;
        }
        let marker_start = pos;
        while pos < raw.len() && raw[pos] == 0xFF {
            pos += 1;
        }
        if pos >= raw.len() {
            break;
        }
        let marker = raw[pos];
        pos += 1;

        // Standalone markers with no length field
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        // EOI or SOS ends metadata headers
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if pos + 2 > raw.len() {
            break;
        }
        let lp = u16::from_be_bytes([raw[pos], raw[pos + 1]]) as usize;
        if lp < 2 || pos + lp > raw.len() {
            break;
        }
        let seg_payload = &raw[pos + 2..pos + lp];
        let seg_end = pos + lp;

        // APP11 (0xEB) carrying JPEG XT Box ("JP" + En + Z + LBox + TBox)
        if marker == 0xEB && seg_payload.len() >= 16 && &seg_payload[0..2] == b"JP" {
            let en = u16::from_be_bytes([seg_payload[2], seg_payload[3]]);
            let z = u32::from_be_bytes([
                seg_payload[4],
                seg_payload[5],
                seg_payload[6],
                seg_payload[7],
            ]);
            let lbox = u32::from_be_bytes([
                seg_payload[8],
                seg_payload[9],
                seg_payload[10],
                seg_payload[11],
            ]);
            let tbox = &seg_payload[12..16];

            if tbox == b"jumb" {
                let box_hdr_len = if lbox == 1 && seg_payload.len() >= 24 {
                    16usize // LBox(4) + TBox(4) + XLBox(8)
                } else {
                    8usize // LBox(4) + TBox(4)
                };
                let payload_start_in_seg = 8 + box_hdr_len;
                if payload_start_in_seg <= seg_payload.len() {
                    groups.entry(en).or_default().push(JpegXtSegment {
                        seq_z: z,
                        box_header_and_payload: &seg_payload[8..],
                        payload_only: &seg_payload[payload_start_in_seg..],
                        envelope_range: ByteRange {
                            start: marker_start as u64,
                            length: (seg_end - marker_start) as u64,
                        },
                        payload_range: ByteRange {
                            start: (pos + 2 + 8) as u64,
                            length: (seg_payload.len() - 8) as u64,
                        },
                        seg_index: seg_idx,
                    });
                }
            }
        }

        pos = seg_end;
        seg_idx += 1;
    }

    if groups.is_empty() {
        return None;
    }

    let mut jumbf_bytes = Vec::new();
    let mut envelope_ranges = Vec::new();
    let mut payload_ranges = Vec::new();
    let mut first_idx = None;
    let mut total_segs = 0usize;

    for (_en, mut segs) in groups {
        segs.sort_by_key(|s| s.seq_z);
        for (i, seg) in segs.iter().enumerate() {
            if first_idx.is_none() {
                first_idx = Some(seg.seg_index);
            }
            envelope_ranges.push(seg.envelope_range);
            payload_ranges.push(seg.payload_range);
            total_segs += 1;

            let chunk = if i == 0 {
                seg.box_header_and_payload
            } else {
                seg.payload_only
            };
            if jumbf_bytes.len().saturating_add(chunk.len()) <= MAX_JUMBF_BYTES {
                jumbf_bytes.extend_from_slice(chunk);
            }
        }
    }

    if jumbf_bytes.is_empty() {
        return None;
    }

    Some(ExtractedJumbfContainer {
        container_format: "JPEG".to_owned(),
        jumbf_bytes,
        envelope_ranges,
        payload_ranges,
        chunk_or_segment_index: first_idx,
        segments_reassembled: total_segs,
    })
}

fn extract_jumbf_from_webp(raw: &[u8]) -> Option<ExtractedJumbfContainer> {
    let mut pos = 12usize;
    let mut chunk_idx = 0usize;
    let mut jumbf_bytes = Vec::new();
    let mut envelope_ranges = Vec::new();
    let mut payload_ranges = Vec::new();
    let mut first_idx = None;
    let mut count = 0usize;

    while pos + 8 <= raw.len() {
        let fourcc = &raw[pos..pos + 4];
        let size =
            u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
        let padded = size.saturating_add(size & 1);
        let data_start = pos + 8;
        let data_end = match data_start.checked_add(size) {
            Some(e) if e <= raw.len() => e,
            _ => break,
        };
        let total_chunk = 8usize.saturating_add(padded).min(raw.len() - pos);

        if fourcc == b"C2PA" || fourcc == b"JUMB" || fourcc == b"caBX" {
            if jumbf_bytes.len().saturating_add(size) <= MAX_JUMBF_BYTES {
                jumbf_bytes.extend_from_slice(&raw[data_start..data_end]);
            }
            envelope_ranges.push(ByteRange {
                start: pos as u64,
                length: total_chunk as u64,
            });
            payload_ranges.push(ByteRange {
                start: data_start as u64,
                length: size as u64,
            });
            if first_idx.is_none() {
                first_idx = Some(chunk_idx);
            }
            count += 1;
        }

        pos = pos.saturating_add(8).saturating_add(padded);
        chunk_idx += 1;
    }

    if count == 0 || jumbf_bytes.is_empty() {
        return None;
    }
    Some(ExtractedJumbfContainer {
        container_format: "WebP".to_owned(),
        jumbf_bytes,
        envelope_ranges,
        payload_ranges,
        chunk_or_segment_index: first_idx,
        segments_reassembled: count,
    })
}

/// Parses ISO/IEC 19566-5 JUMBF boxes recursively from raw JUMBF bytes.
pub fn parse_jumbf_boxes(data: &[u8]) -> Vec<JumbfBox> {
    let mut box_count = 0usize;
    parse_jumbf_slice(data, 0, 0, &mut box_count)
}

fn parse_jumbf_slice(
    data: &[u8],
    base_offset: usize,
    depth: usize,
    box_count: &mut usize,
) -> Vec<JumbfBox> {
    if depth > MAX_JUMBF_DEPTH {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut pos = 0usize;

    while pos + 8 <= data.len() && *box_count < MAX_JUMBF_BOXES {
        let lbox = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let tbox = &data[pos + 4..pos + 8];
        let (hdr_len, box_size) = if lbox == 0 {
            (8usize, data.len() - pos)
        } else if lbox == 1 {
            if pos + 16 > data.len() {
                break;
            }
            let xlbox = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            let sz = match usize::try_from(xlbox) {
                Ok(v) if v >= 16 => v,
                _ => break,
            };
            (16usize, sz.min(data.len() - pos))
        } else {
            let sz = lbox as usize;
            if sz < 8 {
                break;
            }
            (8usize, sz.min(data.len() - pos))
        };

        if box_size < hdr_len {
            break;
        }

        *box_count += 1;
        let payload = &data[pos + hdr_len..pos + box_size];
        let box_type = format_fourcc(tbox);

        if tbox == b"jumb" {
            let children =
                parse_jumbf_slice(payload, base_offset + pos + hdr_len, depth + 1, box_count);
            let description = children
                .iter()
                .find(|c| c.box_type == "jumd")
                .and_then(|c| c.description.clone());
            out.push(JumbfBox {
                box_type,
                offset: base_offset + pos,
                size: box_size,
                description,
                data: Vec::new(),
                children,
            });
        } else if tbox == b"jumd" {
            let desc = parse_jumd_payload(payload);
            out.push(JumbfBox {
                box_type,
                offset: base_offset + pos,
                size: box_size,
                description: desc,
                data: payload.to_vec(),
                children: Vec::new(),
            });
        } else {
            out.push(JumbfBox {
                box_type,
                offset: base_offset + pos,
                size: box_size,
                description: None,
                data: payload.to_vec(),
                children: Vec::new(),
            });
        }

        pos += box_size;
    }

    out
}

fn parse_jumd_payload(payload: &[u8]) -> Option<JumbfDesc> {
    if payload.len() < 17 {
        return None;
    }
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&payload[0..16]);
    let uuid_hex = format_uuid(&uuid);
    let toggles = payload[16];
    let mut cursor = 17usize;

    let label = if (toggles & 0x02) != 0 && cursor < payload.len() {
        let nul_pos = payload[cursor..]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(payload.len() - cursor);
        let s = String::from_utf8_lossy(&payload[cursor..cursor + nul_pos]).into_owned();
        cursor = (cursor + nul_pos + 1).min(payload.len());
        Some(s)
    } else {
        None
    };

    let id = if (toggles & 0x04) != 0 && cursor + 4 <= payload.len() {
        let v = u32::from_be_bytes([
            payload[cursor],
            payload[cursor + 1],
            payload[cursor + 2],
            payload[cursor + 3],
        ]);
        cursor += 4;
        Some(v)
    } else {
        None
    };

    let has_signature = (toggles & 0x08) != 0 && cursor + 32 <= payload.len();

    Some(JumbfDesc {
        uuid,
        uuid_hex,
        toggles,
        label,
        id,
        has_signature,
    })
}

fn format_uuid(u: &[u8; 16]) -> String {
    format!(
        "{}-{}-{}-{}-{}",
        hex_encode(&u[0..4]),
        hex_encode(&u[4..6]),
        hex_encode(&u[6..8]),
        hex_encode(&u[8..10]),
        hex_encode(&u[10..16])
    )
}

fn format_fourcc(bytes: &[u8]) -> String {
    if bytes.len() == 4 && bytes.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        String::from_utf8_lossy(bytes).into_owned()
    } else {
        hex_encode(bytes)
    }
}

// ---------------------------------------------------------------------------
// 4. Structured C2PA Manifest, Actions, Ingredients, X.509 & Hash Verifier
// ---------------------------------------------------------------------------

/// Result of offline `c2pa.hash.data` byte-range integrity verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum C2paHashStatus {
    Verified,
    Tampered {
        expected_hex: String,
        actual_hex: String,
    },
    NoDataHashAssertion,
    UnsupportedAlgorithm(String),
    ParseIncomplete,
}

impl C2paHashStatus {
    pub fn label_zh(&self) -> &'static str {
        match self {
            C2paHashStatus::Verified => "字节哈希校验通过",
            C2paHashStatus::Tampered { .. } => "文件内容已被篡改",
            C2paHashStatus::NoDataHashAssertion => "未包含数据哈希声明",
            C2paHashStatus::UnsupportedAlgorithm(_) => "暂不支持该哈希算法",
            C2paHashStatus::ParseIncomplete => "哈希声明解析不完整",
        }
    }

    pub fn label_en(&self) -> &'static str {
        match self {
            C2paHashStatus::Verified => "Data Hash Verified",
            C2paHashStatus::Tampered { .. } => "Data Hash Mismatch (Tampered)",
            C2paHashStatus::NoDataHashAssertion => "No Data Hash Assertion",
            C2paHashStatus::UnsupportedAlgorithm(_) => "Unsupported Hash Algorithm",
            C2paHashStatus::ParseIncomplete => "Incomplete Hash Assertion",
        }
    }
}

/// Claim generator structured entry from C2PA v2 `claim_generator_info`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct C2paGeneratorInfo {
    pub name: String,
    pub version: Option<String>,
}

/// Action record decoded from `c2pa.actions` or `c2pa.actions.v2`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct C2paActionItem {
    pub action: String,
    pub when: Option<String>,
    pub software_agent: Option<String>,
    pub digital_source_type: Option<String>,
    pub description: Option<String>,
    pub is_ai_action: bool,
}

/// Ingredient record decoded from `c2pa.ingredient`, `.v2`, or `.v3`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct C2paIngredientItem {
    pub title: Option<String>,
    pub format: Option<String>,
    pub relationship: Option<String>,
    pub instance_id: Option<String>,
    pub document_id: Option<String>,
    pub claim_generator: Option<String>,
}

/// X.509 signing certificate & COSE_Sign1 metadata extracted from `c2pa.signature`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct C2paCertificateInfo {
    pub subject_cn: Option<String>,
    pub subject_org: Option<String>,
    pub issuer_cn: Option<String>,
    pub issuer_org: Option<String>,
    pub not_before: Option<String>,
    pub not_after: Option<String>,
    pub has_timestamp_token: bool,
    pub certificate_count: usize,
    pub cose_alg: Option<String>,
}

/// Parsed single C2PA manifest inside a manifest store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct C2paManifestDetail {
    pub label: Option<String>,
    pub claim_generator: Option<String>,
    pub claim_generator_info: Vec<C2paGeneratorInfo>,
    pub title: Option<String>,
    pub format: Option<String>,
    pub instance_id: Option<String>,
    pub alg: Option<String>,
    pub actions: Vec<C2paActionItem>,
    pub ingredients: Vec<C2paIngredientItem>,
    pub certificate: Option<C2paCertificateInfo>,
    pub hash_status: C2paHashStatus,
    pub hash_algorithm: Option<String>,
    pub hash_exclusions: Vec<ByteRange>,
    pub assertion_labels: Vec<String>,
    pub is_active: bool,
}

/// Complete offline C2PA inspection report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct C2paFullReport {
    pub has_jumbf: bool,
    pub has_xmp_c2pa: bool,
    pub container_format: Option<String>,
    pub jumbf_size_bytes: usize,
    pub segments_reassembled: usize,
    pub active_manifest: Option<C2paManifestDetail>,
    pub manifests: Vec<C2paManifestDetail>,
    pub hash_status: C2paHashStatus,
    pub has_ai_action: bool,
    pub digital_source_types: Vec<String>,
    pub detected_generators: Vec<String>,
    pub xmp_c2pa_snippet: Option<String>,
    pub summary_zh: String,
    pub summary_en: String,
    pub warnings: Vec<String>,
}

/// Runs full offline C2PA JUMBF + CBOR + X.509 + `c2pa.hash.data` analysis on raw image bytes
/// and optional extracted metadata text blobs `(source_label, text_content)`.
pub fn analyze_c2pa_full(raw_bytes: &[u8], text_blobs: &[(String, String)]) -> C2paFullReport {
    let mut warnings = Vec::new();
    let mut digital_source_types = Vec::new();
    let mut detected_generators = Vec::new();

    // 1. Check XMP fallback in provided text blobs (or scan raw_bytes for XMP packets).
    let (has_xmp_c2pa, xmp_c2pa_snippet, xmp_dsts) = detect_xmp_c2pa_fallback(raw_bytes, text_blobs);
    for dst in xmp_dsts {
        push_unique(&mut digital_source_types, dst);
    }

    // 2. Extract JUMBF container from PNG / JPEG / WebP.
    let extracted = extract_jumbf_from_container(raw_bytes);
    let Some(container) = extracted else {
        let has_ai_xmp = digital_source_types.iter().any(|d| is_ai_digital_source_type(d));
        let (summary_zh, summary_en) = if has_xmp_c2pa {
            (
                "未发现二进制 JUMBF 内容凭证，但在 XMP 元数据中检测到 C2PA 溯源标记。".to_owned(),
                "No binary JUMBF manifest store found, but C2PA provenance markers exist in XMP metadata.".to_owned(),
            )
        } else {
            (
                "未检测到 C2PA 内容凭证或相关溯源声明。".to_owned(),
                "No C2PA Content Credentials or provenance assertions detected.".to_owned(),
            )
        };
        return C2paFullReport {
            has_jumbf: false,
            has_xmp_c2pa,
            container_format: None,
            jumbf_size_bytes: 0,
            segments_reassembled: 0,
            active_manifest: None,
            manifests: Vec::new(),
            hash_status: C2paHashStatus::NoDataHashAssertion,
            has_ai_action: has_ai_xmp,
            digital_source_types,
            detected_generators,
            xmp_c2pa_snippet,
            summary_zh,
            summary_en,
            warnings,
        };
    };

    let boxes = parse_jumbf_boxes(&container.jumbf_bytes);
    if boxes.is_empty() {
        warnings.push("容器内存在 JUMBF 数据区，但未能解析出有效的 JUMBF 盒结构。".to_owned());
    }

    // Collect all manifest superboxes (`c2ma` UUID or children inside `c2pa` store).
    let mut manifest_boxes: Vec<&JumbfBox> = Vec::new();
    collect_manifest_boxes(&boxes, &mut manifest_boxes);

    let mut manifests = Vec::new();
    let total_manifests = manifest_boxes.len();

    for (idx, mbox) in manifest_boxes.iter().enumerate() {
        let is_active = idx + 1 == total_manifests;
        let detail = parse_single_manifest(mbox, raw_bytes, is_active, &mut warnings);
        if let Some(cg) = &detail.claim_generator {
            push_unique(&mut detected_generators, cg.clone());
        }
        for info in &detail.claim_generator_info {
            let label = match &info.version {
                Some(v) if !v.is_empty() => format!("{} {}", info.name, v),
                _ => info.name.clone(),
            };
            push_unique(&mut detected_generators, label);
        }
        for act in &detail.actions {
            if let Some(dst) = &act.digital_source_type {
                push_unique(&mut digital_source_types, dst.clone());
            }
        }
        manifests.push(detail);
    }

    let active_manifest = manifests.last().cloned();
    let hash_status = active_manifest
        .as_ref()
        .map(|m| m.hash_status.clone())
        .unwrap_or(C2paHashStatus::ParseIncomplete);

    let has_ai_action = manifests
        .iter()
        .any(|m| m.actions.iter().any(|a| a.is_ai_action))
        || digital_source_types
            .iter()
            .any(|d| is_ai_digital_source_type(d));

    let (summary_zh, summary_en) = build_c2pa_summary(
        &container.container_format,
        &active_manifest,
        &hash_status,
        has_ai_action,
        manifests.len(),
    );

    C2paFullReport {
        has_jumbf: true,
        has_xmp_c2pa,
        container_format: Some(container.container_format),
        jumbf_size_bytes: container.jumbf_bytes.len(),
        segments_reassembled: container.segments_reassembled,
        active_manifest,
        manifests,
        hash_status,
        has_ai_action,
        digital_source_types,
        detected_generators,
        xmp_c2pa_snippet,
        summary_zh,
        summary_en,
        warnings,
    }
}

/// Convenience wrapper for `analyze_c2pa_full` when no pre-extracted text blobs are available.
pub fn analyze_c2pa_bytes(raw_bytes: &[u8]) -> C2paFullReport {
    analyze_c2pa_full(raw_bytes, &[])
}

fn collect_manifest_boxes<'a>(boxes: &'a [JumbfBox], out: &mut Vec<&'a JumbfBox>) {
    for b in boxes {
        if b.box_type != "jumb" {
            continue;
        }
        let is_store = b.description.as_ref().is_some_and(|d| {
            d.uuid == UUID_C2PA_STORE || d.label.as_deref() == Some("c2pa")
        });
        let is_manifest = b.description.as_ref().is_some_and(|d| {
            d.uuid == UUID_C2PA_MANIFEST
                || d.label
                    .as_deref()
                    .is_some_and(|l| l.starts_with("urn:uuid:") || l.starts_with("c2pa:urn:"))
        });

        if is_store {
            // Inside a C2PA store, direct `jumb` children are manifests.
            for child in &b.children {
                if child.box_type == "jumb" {
                    let child_is_manifest = child.description.as_ref().is_some_and(|d| {
                        d.uuid == UUID_C2PA_MANIFEST || has_c2pa_manifest_children(child)
                    });
                    if child_is_manifest {
                        out.push(child);
                    } else {
                        collect_manifest_boxes(std::slice::from_ref(child), out);
                    }
                }
            }
        } else if is_manifest || has_c2pa_manifest_children(b) {
            out.push(b);
        } else {
            collect_manifest_boxes(&b.children, out);
        }
    }
}

fn has_c2pa_manifest_children(b: &JumbfBox) -> bool {
    b.children.iter().any(|c| {
        c.box_type == "jumb"
            && c.description.as_ref().is_some_and(|d| {
                d.uuid == UUID_C2PA_CLAIM
                    || d.uuid == UUID_C2PA_ASSERTIONS
                    || d.uuid == UUID_C2PA_SIGNATURE
                    || d.label.as_deref().is_some_and(|l| {
                        l == "c2pa.claim"
                            || l == "c2pa.claim.v2"
                            || l == "c2pa.assertions"
                            || l == "c2pa.signature"
                    })
            })
    })
}

fn parse_single_manifest(
    mbox: &JumbfBox,
    raw_bytes: &[u8],
    is_active: bool,
    warnings: &mut Vec<String>,
) -> C2paManifestDetail {
    let manifest_label = mbox.description.as_ref().and_then(|d| d.label.clone());
    let mut claim_generator = None;
    let mut claim_generator_info = Vec::new();
    let mut title = None;
    let mut format = None;
    let mut instance_id = None;
    let mut alg = None;
    let mut actions = Vec::new();
    let mut ingredients = Vec::new();
    let mut certificate = None;
    let mut assertion_labels = Vec::new();

    let mut data_hash_cbor: Option<CborValue> = None;

    for child in &mbox.children {
        if child.box_type != "jumb" {
            continue;
        }
        let desc = child.description.as_ref();
        let label = desc.and_then(|d| d.label.as_deref()).unwrap_or("");
        let uuid = desc.map(|d| d.uuid);

        if uuid == Some(UUID_C2PA_CLAIM) || label == "c2pa.claim" || label == "c2pa.claim.v2" {
            if let Some(cbor_val) = decode_box_cbor_or_json(child) {
                parse_claim_fields(
                    &cbor_val,
                    &mut claim_generator,
                    &mut claim_generator_info,
                    &mut title,
                    &mut format,
                    &mut instance_id,
                    &mut alg,
                );
            } else {
                warnings.push("检测到 C2PA Claim 盒，但未能成功解码其 CBOR 载荷。".to_owned());
            }
        } else if uuid == Some(UUID_C2PA_ASSERTIONS) || label == "c2pa.assertions" {
            for abox in &child.children {
                if abox.box_type != "jumb" {
                    continue;
                }
                let alabel = abox
                    .description
                    .as_ref()
                    .and_then(|d| d.label.as_deref())
                    .unwrap_or("")
                    .to_owned();
                if !alabel.is_empty() {
                    assertion_labels.push(alabel.clone());
                }

                if alabel == "c2pa.actions"
                    || alabel == "c2pa.actions.v2"
                    || alabel.starts_with("c2pa.actions__")
                    || alabel.starts_with("c2pa.actions.v2__")
                {
                    if let Some(val) = decode_box_cbor_or_json(abox) {
                        parse_actions_assertion(&val, &mut actions);
                    }
                } else if alabel == "c2pa.ingredient"
                    || alabel.starts_with("c2pa.ingredient.")
                    || alabel.starts_with("c2pa.ingredient__")
                {
                    if let Some(val) = decode_box_cbor_or_json(abox) {
                        if let Some(ing) = parse_ingredient_assertion(&val) {
                            ingredients.push(ing);
                        }
                    }
                } else if alabel == "c2pa.hash.data" || alabel.starts_with("c2pa.hash.data__") {
                    if let Some(val) = decode_box_cbor_or_json(abox) {
                        data_hash_cbor = Some(val);
                    }
                }
            }
        } else if uuid == Some(UUID_C2PA_SIGNATURE) || label == "c2pa.signature" {
            if let Some(sig_bytes) = find_first_leaf_bytes(child, &["cbor", "bfdb"]) {
                certificate = parse_cose_sign1_certificate(sig_bytes);
            }
        }
    }

    let (hash_status, hash_algorithm, hash_exclusions) = if is_active {
        match data_hash_cbor {
            Some(val) => verify_c2pa_data_hash(&val, alg.as_deref(), raw_bytes),
            None => (C2paHashStatus::NoDataHashAssertion, None, Vec::new()),
        }
    } else {
        // Non-active ingredient manifests carry hashes for their original input files, not this container.
        let (h_alg, excl) = match data_hash_cbor {
            Some(val) => extract_data_hash_meta(&val, alg.as_deref()),
            None => (None, Vec::new()),
        };
        (C2paHashStatus::NoDataHashAssertion, h_alg, excl)
    };

    C2paManifestDetail {
        label: manifest_label,
        claim_generator,
        claim_generator_info,
        title,
        format,
        instance_id,
        alg,
        actions,
        ingredients,
        certificate,
        hash_status,
        hash_algorithm,
        hash_exclusions,
        assertion_labels,
        is_active,
    }
}

fn find_first_leaf_bytes<'a>(superbox: &'a JumbfBox, preferred_types: &[&str]) -> Option<&'a [u8]> {
    for &t in preferred_types {
        if let Some(c) = superbox.children.iter().find(|c| c.box_type == t) {
            return Some(&c.data);
        }
    }
    superbox
        .children
        .iter()
        .find(|c| c.box_type != "jumd" && !c.data.is_empty())
        .map(|c| c.data.as_slice())
}

fn decode_box_cbor_or_json(superbox: &JumbfBox) -> Option<CborValue> {
    if let Some(cbor_box) = superbox.children.iter().find(|c| c.box_type == "cbor") {
        if let Ok(val) = decode_cbor(&cbor_box.data) {
            return Some(val);
        }
    }
    if let Some(json_box) = superbox.children.iter().find(|c| c.box_type == "json") {
        if let Ok(jval) = serde_json::from_slice::<serde_json::Value>(&json_box.data) {
            return Some(json_to_cbor(&jval));
        }
    }
    // Fallback: try decoding first non-jumd leaf as CBOR then JSON
    for c in &superbox.children {
        if c.box_type == "jumd" || c.data.is_empty() {
            continue;
        }
        if let Ok(val) = decode_cbor(&c.data) {
            return Some(val);
        }
        if let Ok(jval) = serde_json::from_slice::<serde_json::Value>(&c.data) {
            return Some(json_to_cbor(&jval));
        }
    }
    None
}

fn json_to_cbor(v: &serde_json::Value) -> CborValue {
    match v {
        serde_json::Value::Null => CborValue::Null,
        serde_json::Value::Bool(b) => CborValue::Bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                CborValue::Unsigned(u)
            } else if let Some(i) = n.as_i64() {
                if i < 0 {
                    CborValue::Negative(i as i128)
                } else {
                    CborValue::Unsigned(i as u64)
                }
            } else {
                CborValue::Float(n.as_f64().unwrap_or(0.0))
            }
        }
        serde_json::Value::String(s) => CborValue::Text(s.clone()),
        serde_json::Value::Array(arr) => CborValue::Array(arr.iter().map(json_to_cbor).collect()),
        serde_json::Value::Object(map) => CborValue::Map(
            map.iter()
                .map(|(k, v)| (CborValue::Text(k.clone()), json_to_cbor(v)))
                .collect(),
        ),
    }
}

fn parse_claim_fields(
    val: &CborValue,
    claim_generator: &mut Option<String>,
    claim_generator_info: &mut Vec<C2paGeneratorInfo>,
    title: &mut Option<String>,
    format: &mut Option<String>,
    instance_id: &mut Option<String>,
    alg: &mut Option<String>,
) {
    if let Some(s) = val.map_get_str("claim_generator").and_then(CborValue::as_str) {
        *claim_generator = Some(sanitize_display_text(s, 200));
    }
    if let Some(cgi) = val.map_get_str("claim_generator_info") {
        // Can be an array of generator maps (C2PA v2) or a single map
        if let Some(arr) = cgi.as_array() {
            for entry in arr {
                if let Some(info) = parse_generator_info_map(entry) {
                    claim_generator_info.push(info);
                }
            }
        } else if let Some(info) = parse_generator_info_map(cgi) {
            claim_generator_info.push(info);
        }
    }
    if let Some(s) = val
        .map_get_str("dc:title")
        .or_else(|| val.map_get_str("title"))
        .and_then(CborValue::as_str)
    {
        *title = Some(sanitize_display_text(s, 200));
    }
    if let Some(s) = val
        .map_get_str("dc:format")
        .or_else(|| val.map_get_str("format"))
        .and_then(CborValue::as_str)
    {
        *format = Some(sanitize_display_text(s, 80));
    }
    if let Some(s) = val
        .map_get_str("instanceID")
        .or_else(|| val.map_get_str("instance_id"))
        .and_then(CborValue::as_str)
    {
        *instance_id = Some(sanitize_display_text(s, 160));
    }
    if let Some(s) = val.map_get_str("alg").and_then(CborValue::as_str) {
        *alg = Some(s.trim().to_ascii_lowercase());
    }
}

fn parse_generator_info_map(val: &CborValue) -> Option<C2paGeneratorInfo> {
    let name = val.map_get_str("name").and_then(CborValue::as_str)?;
    let version = val
        .map_get_str("version")
        .and_then(CborValue::as_str)
        .map(|s| sanitize_display_text(s, 64));
    Some(C2paGeneratorInfo {
        name: sanitize_display_text(name, 128),
        version,
    })
}

struct ActionTemplateDefaults {
    software_agent: Option<String>,
    digital_source_type: Option<String>,
    description: Option<String>,
}

fn parse_actions_assertion(val: &CborValue, out: &mut Vec<C2paActionItem>) {
    // Parse optional `templates` map in `c2pa.actions.v2` for default fields per action name.
    let mut template_map: HashMap<String, ActionTemplateDefaults> = HashMap::new();
    if let Some(templates) = val.map_get_str("templates").and_then(CborValue::as_array) {
        for tmpl in templates {
            if let Some(act_name) = tmpl.map_get_str("action").and_then(CborValue::as_str) {
                let sw = extract_software_agent(tmpl.map_get_str("softwareAgent"));
                let dst = tmpl
                    .map_get_str("digitalSourceType")
                    .and_then(CborValue::as_str)
                    .map(|s| sanitize_display_text(s, 200));
                let desc = tmpl
                    .map_get_str("description")
                    .and_then(CborValue::as_str)
                    .map(|s| sanitize_display_text(s, 240));
                template_map.insert(
                    act_name.to_owned(),
                    ActionTemplateDefaults {
                        software_agent: sw,
                        digital_source_type: dst,
                        description: desc,
                    },
                );
            }
        }
    }

    let Some(actions) = val.map_get_str("actions").and_then(CborValue::as_array) else {
        return;
    };

    for item in actions {
        let Some(action) = item.map_get_str("action").and_then(CborValue::as_str) else {
            continue;
        };
        let tmpl = template_map.get(action);
        let when = item
            .map_get_str("when")
            .and_then(CborValue::as_str)
            .map(|s| sanitize_display_text(s, 64));
        let software_agent = extract_software_agent(item.map_get_str("softwareAgent"))
            .or_else(|| tmpl.and_then(|t| t.software_agent.clone()));
        let digital_source_type = item
            .map_get_str("digitalSourceType")
            .and_then(CborValue::as_str)
            .map(|s| sanitize_display_text(s, 200))
            .or_else(|| tmpl.and_then(|t| t.digital_source_type.clone()));
        let description = item
            .map_get_str("description")
            .and_then(CborValue::as_str)
            .map(|s| sanitize_display_text(s, 240))
            .or_else(|| tmpl.and_then(|t| t.description.clone()));

        let is_ai_action = digital_source_type
            .as_deref()
            .is_some_and(is_ai_digital_source_type)
            || action.eq_ignore_ascii_case("c2pa.inpainted")
            || description
                .as_deref()
                .is_some_and(|d| d.to_ascii_lowercase().contains("generative"));

        out.push(C2paActionItem {
            action: sanitize_display_text(action, 100),
            when,
            software_agent,
            digital_source_type,
            description,
            is_ai_action,
        });
    }
}

fn extract_software_agent(val: Option<&CborValue>) -> Option<String> {
    let v = val?;
    if let Some(s) = v.as_str() {
        return Some(sanitize_display_text(s, 160));
    }
    if let Some(info) = parse_generator_info_map(v) {
        return Some(match info.version {
            Some(ver) if !ver.is_empty() => format!("{} {}", info.name, ver),
            _ => info.name,
        });
    }
    None
}

fn parse_ingredient_assertion(val: &CborValue) -> Option<C2paIngredientItem> {
    let title = val
        .map_get_str("dc:title")
        .or_else(|| val.map_get_str("title"))
        .and_then(CborValue::as_str)
        .map(|s| sanitize_display_text(s, 200));
    let format = val
        .map_get_str("dc:format")
        .or_else(|| val.map_get_str("format"))
        .and_then(CborValue::as_str)
        .map(|s| sanitize_display_text(s, 80));
    let relationship = val
        .map_get_str("relationship")
        .and_then(CborValue::as_str)
        .map(|s| sanitize_display_text(s, 64));
    let instance_id = val
        .map_get_str("instanceID")
        .or_else(|| val.map_get_str("instance_id"))
        .and_then(CborValue::as_str)
        .map(|s| sanitize_display_text(s, 160));
    let document_id = val
        .map_get_str("documentID")
        .or_else(|| val.map_get_str("document_id"))
        .and_then(CborValue::as_str)
        .map(|s| sanitize_display_text(s, 160));
    let claim_generator = val
        .map_get_str("claim_generator")
        .and_then(CborValue::as_str)
        .map(|s| sanitize_display_text(s, 160))
        .or_else(|| extract_software_agent(val.map_get_str("claim_generator_info")));

    if title.is_none()
        && format.is_none()
        && relationship.is_none()
        && instance_id.is_none()
        && document_id.is_none()
    {
        return None;
    }

    Some(C2paIngredientItem {
        title,
        format,
        relationship,
        instance_id,
        document_id,
        claim_generator,
    })
}

fn is_ai_digital_source_type(dst: &str) -> bool {
    let low = dst.to_ascii_lowercase();
    low.contains("trainedalgorithmicmedia")
        || low.contains("compositewithtrainedalgorithmicmedia")
        || low.contains("trainedalgorithmicdata")
        || low.contains("algorithmicmedia")
        || low.contains("generativeai")
}

// ---------------------------------------------------------------------------
// 4B. `c2pa.hash.data` Verification
// ---------------------------------------------------------------------------

fn extract_data_hash_meta(
    val: &CborValue,
    claim_alg: Option<&str>,
) -> (Option<String>, Vec<ByteRange>) {
    let alg = val
        .map_get_str("alg")
        .and_then(CborValue::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .or_else(|| claim_alg.map(|s| s.trim().to_ascii_lowercase()))
        .or_else(|| Some("sha256".to_owned()));

    let mut exclusions = Vec::new();
    if let Some(arr) = val.map_get_str("exclusions").and_then(CborValue::as_array) {
        for ex in arr {
            let start = ex.map_get_str("start").and_then(CborValue::as_u64);
            let length = ex.map_get_str("length").and_then(CborValue::as_u64);
            if let (Some(s), Some(l)) = (start, length) {
                exclusions.push(ByteRange {
                    start: s,
                    length: l,
                });
            }
        }
    }
    (alg, exclusions)
}

fn verify_c2pa_data_hash(
    val: &CborValue,
    claim_alg: Option<&str>,
    raw_bytes: &[u8],
) -> (C2paHashStatus, Option<String>, Vec<ByteRange>) {
    let (alg_opt, exclusions) = extract_data_hash_meta(val, claim_alg);
    let Some(expected_hash) = val.map_get_str("hash").and_then(CborValue::as_bytes) else {
        return (C2paHashStatus::ParseIncomplete, alg_opt, exclusions);
    };
    let alg = alg_opt.clone().unwrap_or_else(|| "sha256".to_owned());

    // Normalize, sort, clamp, and merge exclusion ranges.
    let merged = merge_exclusion_ranges(&exclusions, raw_bytes.len());

    let actual_hash: Vec<u8> = match alg.as_str() {
        "sha256" | "sha-256" => {
            let mut h = Sha256Hasher::new();
            feed_non_excluded_slices(raw_bytes, &merged, |slice| h.update(slice));
            h.finalize().to_vec()
        }
        "sha384" | "sha-384" => {
            let mut h = Sha384Hasher::new();
            feed_non_excluded_slices(raw_bytes, &merged, |slice| h.update(slice));
            h.finalize().to_vec()
        }
        "sha512" | "sha-512" => {
            let mut h = Sha512Hasher::new();
            feed_non_excluded_slices(raw_bytes, &merged, |slice| h.update(slice));
            h.finalize().to_vec()
        }
        other => {
            return (
                C2paHashStatus::UnsupportedAlgorithm(other.to_owned()),
                Some(alg),
                exclusions,
            );
        }
    };

    if actual_hash == expected_hash {
        (C2paHashStatus::Verified, Some(alg), exclusions)
    } else {
        (
            C2paHashStatus::Tampered {
                expected_hex: hex_encode(expected_hash),
                actual_hex: hex_encode(&actual_hash),
            },
            Some(alg),
            exclusions,
        )
    }
}

fn merge_exclusion_ranges(ranges: &[ByteRange], file_len: usize) -> Vec<(usize, usize)> {
    let mut intervals: Vec<(usize, usize)> = ranges
        .iter()
        .filter_map(|r| {
            let start = usize::try_from(r.start).ok()?.min(file_len);
            let end = usize::try_from(r.start.saturating_add(r.length))
                .unwrap_or(file_len)
                .min(file_len);
            if start < end {
                Some((start, end))
            } else {
                None
            }
        })
        .collect();
    intervals.sort_unstable();

    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

fn feed_non_excluded_slices<F: FnMut(&[u8])>(
    raw: &[u8],
    merged_exclusions: &[(usize, usize)],
    mut feed: F,
) {
    let mut cursor = 0usize;
    for &(ex_start, ex_end) in merged_exclusions {
        if ex_start > cursor {
            feed(&raw[cursor..ex_start]);
        }
        cursor = cursor.max(ex_end);
    }
    if cursor < raw.len() {
        feed(&raw[cursor..]);
    }
}

// ---------------------------------------------------------------------------
// 4C. COSE_Sign1 & Pure-Rust ASN.1 DER X.509 Certificate Reader
// ---------------------------------------------------------------------------

/// Parses a COSE_Sign1 (`c2pa.signature`) CBOR structure and decodes leaf X.509 certificate metadata.
pub fn parse_cose_sign1_certificate(cose_bytes: &[u8]) -> Option<C2paCertificateInfo> {
    let val = decode_cbor(cose_bytes).ok()?;
    let arr = val.as_array()?;
    if arr.len() != 4 {
        return None;
    }

    let protected_map = arr[0]
        .as_bytes()
        .filter(|b| !b.is_empty())
        .and_then(|b| decode_cbor(b).ok());
    let unprotected_map = &arr[1];

    // Algorithm header (label 1)
    let cose_alg_id = protected_map
        .as_ref()
        .and_then(|m| m.map_get_int(1))
        .or_else(|| unprotected_map.map_get_int(1))
        .and_then(CborValue::as_i128);
    let cose_alg = cose_alg_id.map(cose_alg_name);

    // Timestamp token: unprotected header label 260 (`sigTst` in C2PA COSE) or string "sigTst" / "sigTst2"
    let has_timestamp_token = unprotected_map.map_get_int(260).is_some()
        || unprotected_map.map_get_str("sigTst").is_some()
        || unprotected_map.map_get_str("sigTst2").is_some()
        || protected_map
            .as_ref()
            .is_some_and(|m| m.map_get_int(260).is_some());

    // Extract x5chain (key 33) or x5bag (key 32) from protected or unprotected headers
    let cert_val = protected_map
        .as_ref()
        .and_then(|m| m.map_get_int(33).or_else(|| m.map_get_int(32)))
        .or_else(|| {
            unprotected_map
                .map_get_int(33)
                .or_else(|| unprotected_map.map_get_int(32))
        });

    let mut certs: Vec<&[u8]> = Vec::new();
    if let Some(cv) = cert_val {
        if let Some(single) = cv.as_bytes() {
            certs.push(single);
        } else if let Some(chain) = cv.as_array() {
            for item in chain {
                if let Some(b) = item.as_bytes() {
                    certs.push(b);
                }
            }
        }
    }

    if certs.is_empty() && cose_alg.is_none() && !has_timestamp_token {
        return None;
    }

    let parsed = certs
        .first()
        .and_then(|der| parse_x509_der_basic(der))
        .unwrap_or_default();

    Some(C2paCertificateInfo {
        subject_cn: parsed.subject_cn,
        subject_org: parsed.subject_org,
        issuer_cn: parsed.issuer_cn,
        issuer_org: parsed.issuer_org,
        not_before: parsed.not_before,
        not_after: parsed.not_after,
        has_timestamp_token,
        certificate_count: certs.len(),
        cose_alg,
    })
}

fn cose_alg_name(alg: i128) -> String {
    match alg {
        -7 => "ES256".to_owned(),
        -35 => "ES384".to_owned(),
        -36 => "ES512".to_owned(),
        -37 => "PS256".to_owned(),
        -38 => "PS384".to_owned(),
        -39 => "PS512".to_owned(),
        -8 => "EdDSA".to_owned(),
        -257 => "RS256".to_owned(),
        other => format!("COSE({other})"),
    }
}

#[derive(Default)]
struct X509BasicFields {
    subject_cn: Option<String>,
    subject_org: Option<String>,
    issuer_cn: Option<String>,
    issuer_org: Option<String>,
    not_before: Option<String>,
    not_after: Option<String>,
}

/// Pure-Rust ASN.1 DER parser for X.509 v1/v3 certificates (extracts Issuer, Validity, Subject).
fn parse_x509_der_basic(der: &[u8]) -> Option<X509BasicFields> {
    let (cert_tag, cert_body, _) = read_der_tlv(der)?;
    if cert_tag != 0x30 {
        return None;
    }
    // TBSCertificate SEQUENCE is first child
    let (tbs_tag, tbs_body, _) = read_der_tlv(cert_body)?;
    if tbs_tag != 0x30 {
        return None;
    }

    let mut cur = tbs_body;
    // Optional [0] EXPLICIT version (0xA0)
    let (first_tag, _, rest) = read_der_tlv(cur)?;
    if first_tag == 0xA0 {
        cur = rest;
    }
    // serialNumber (INTEGER)
    let (_serial_tag, _, rest) = read_der_tlv(cur)?;
    cur = rest;
    // signature (AlgorithmIdentifier SEQUENCE)
    let (_sig_tag, _, rest) = read_der_tlv(cur)?;
    cur = rest;
    // issuer (Name SEQUENCE)
    let (issuer_tag, issuer_body, rest) = read_der_tlv(cur)?;
    cur = rest;
    // validity (Validity SEQUENCE)
    let (validity_tag, validity_body, rest) = read_der_tlv(cur)?;
    cur = rest;
    // subject (Name SEQUENCE)
    let (subject_tag, subject_body, _) = read_der_tlv(cur)?;

    let (issuer_cn, issuer_org) = if issuer_tag == 0x30 {
        parse_x509_name(issuer_body)
    } else {
        (None, None)
    };

    let (not_before, not_after) = if validity_tag == 0x30 {
        parse_x509_validity(validity_body)
    } else {
        (None, None)
    };

    let (subject_cn, subject_org) = if subject_tag == 0x30 {
        parse_x509_name(subject_body)
    } else {
        (None, None)
    };

    Some(X509BasicFields {
        subject_cn,
        subject_org,
        issuer_cn,
        issuer_org,
        not_before,
        not_after,
    })
}

fn read_der_tlv(input: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    if input.len() < 2 {
        return None;
    }
    let tag = input[0];
    let len_byte = input[1];
    let (len, hdr_len) = if (len_byte & 0x80) == 0 {
        (len_byte as usize, 2usize)
    } else {
        let num_octets = (len_byte & 0x7F) as usize;
        if num_octets == 0 || num_octets > 4 || input.len() < 2 + num_octets {
            return None;
        }
        let mut l = 0usize;
        for &b in &input[2..2 + num_octets] {
            l = (l << 8) | (b as usize);
        }
        (l, 2 + num_octets)
    };
    let end = hdr_len.checked_add(len)?;
    if end > input.len() {
        return None;
    }
    Some((tag, &input[hdr_len..end], &input[end..]))
}

fn parse_x509_name(mut body: &[u8]) -> (Option<String>, Option<String>) {
    const OID_CN: [u8; 3] = [0x55, 0x04, 0x03];
    const OID_O: [u8; 3] = [0x55, 0x04, 0x0A];

    let mut cn = None;
    let mut org = None;

    while let Some((set_tag, mut set_body, rest)) = read_der_tlv(body) {
        body = rest;
        if set_tag != 0x31 {
            continue;
        }
        while let Some((seq_tag, seq_body, set_rest)) = read_der_tlv(set_body) {
            set_body = set_rest;
            if seq_tag != 0x30 {
                continue;
            }
            let Some((oid_tag, oid_bytes, val_slice)) = read_der_tlv(seq_body) else {
                continue;
            };
            if oid_tag != 0x06 {
                continue;
            }
            let Some((val_tag, val_bytes, _)) = read_der_tlv(val_slice) else {
                continue;
            };
            let decoded = decode_asn1_string(val_tag, val_bytes);
            if oid_bytes == OID_CN && cn.is_none() {
                cn = decoded;
            } else if oid_bytes == OID_O && org.is_none() {
                org = decoded;
            }
        }
    }

    (cn, org)
}

fn decode_asn1_string(tag: u8, bytes: &[u8]) -> Option<String> {
    let raw = match tag {
        // UTF8String, PrintableString, TeletexString, IA5String, VisibleString
        0x0C | 0x13 | 0x14 | 0x16 | 0x1A => String::from_utf8_lossy(bytes).into_owned(),
        // BMPString (UTF-16BE)
        0x1E if bytes.len().is_multiple_of(2) => {
            let units: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16_lossy(&units)
        }
        _ => return None,
    };
    let clean = sanitize_display_text(&raw, 160);
    if clean.is_empty() {
        None
    } else {
        Some(clean)
    }
}

fn parse_x509_validity(body: &[u8]) -> (Option<String>, Option<String>) {
    let Some((t1, b1, rest)) = read_der_tlv(body) else {
        return (None, None);
    };
    let not_before = format_asn1_time(t1, b1);
    let not_after = read_der_tlv(rest).and_then(|(t2, b2, _)| format_asn1_time(t2, b2));
    (not_before, not_after)
}

fn format_asn1_time(tag: u8, bytes: &[u8]) -> Option<String> {
    let s = std::str::from_utf8(bytes).ok()?;
    match tag {
        // UTCTime: YYMMDDHHMMSSZ
        0x17 if s.len() >= 12 && s.is_ascii() => {
            let yy: u32 = s[0..2].parse().ok()?;
            let year = if yy >= 50 { 1900 + yy } else { 2000 + yy };
            Some(format!(
                "{:04}-{}-{} {}:{}:{} UTC",
                year,
                &s[2..4],
                &s[4..6],
                &s[6..8],
                &s[8..10],
                &s[10..12]
            ))
        }
        // GeneralizedTime: YYYYMMDDHHMMSSZ
        0x18 if s.len() >= 14 && s.is_ascii() => Some(format!(
            "{}-{}-{} {}:{}:{} UTC",
            &s[0..4],
            &s[4..6],
            &s[6..8],
            &s[8..10],
            &s[10..12],
            &s[12..14]
        )),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// 4D. XMP Fallback & Summary Formatting
// ---------------------------------------------------------------------------

fn detect_xmp_c2pa_fallback(
    raw_bytes: &[u8],
    text_blobs: &[(String, String)],
) -> (bool, Option<String>, Vec<String>) {
    let mut found = false;
    let mut snippet = None;
    let mut dsts = Vec::new();

    for (_src, text) in text_blobs {
        inspect_xmp_text(text, &mut found, &mut snippet, &mut dsts);
    }

    // If no text blobs were provided (or nothing matched yet), scan raw_bytes for an embedded XMP packet.
    if !found && raw_bytes.len() <= 64 * 1024 * 1024 {
        if let Some(xmp_str) = extract_raw_xmp_packet(raw_bytes) {
            inspect_xmp_text(&xmp_str, &mut found, &mut snippet, &mut dsts);
        }
    }

    (found, snippet, dsts)
}

fn inspect_xmp_text(
    text: &str,
    found: &mut bool,
    snippet: &mut Option<String>,
    dsts: &mut Vec<String>,
) {
    let low = text.to_ascii_lowercase();
    let has_marker = low.contains("c2pa")
        || low.contains("dcterms:provenance")
        || low.contains("trainedalgorithmicmedia")
        || low.contains("compositewithtrainedalgorithmicmedia")
        || low.contains("iptcext:digitalsourcetype");
    if !has_marker {
        return;
    }
    *found = true;
    if snippet.is_none() {
        *snippet = Some(extract_xmp_snippet(text));
    }
    for needle in [
        "trainedAlgorithmicMedia",
        "compositeWithTrainedAlgorithmicMedia",
        "algorithmicMedia",
        "digitalCapture",
        "trainedAlgorithmicData",
    ] {
        if low.contains(&needle.to_ascii_lowercase()) {
            push_unique(dsts, needle.to_owned());
        }
    }
}

fn extract_raw_xmp_packet(raw: &[u8]) -> Option<String> {
    let open = b"<x:xmpmeta";
    let close = b"</x:xmpmeta>";
    let start = raw.windows(open.len()).position(|w| w == open)?;
    let search_end = (start + 512 * 1024).min(raw.len());
    let tail = &raw[start..search_end];
    let end_rel = tail
        .windows(close.len())
        .position(|w| w == close)
        .map(|p| p + close.len())
        .unwrap_or_else(|| tail.len().min(64 * 1024));
    Some(String::from_utf8_lossy(&tail[..end_rel]).into_owned())
}

fn extract_xmp_snippet(text: &str) -> String {
    let low = text.to_ascii_lowercase();
    let anchor = low
        .find("trainedalgorithmicmedia")
        .or_else(|| low.find("digitalsourcetype"))
        .or_else(|| low.find("c2pa"))
        .unwrap_or(0);
    // Align safely to char boundaries
    let mut start = anchor.saturating_sub(40);
    while start > 0 && !text.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = (anchor + 160).min(text.len());
    while end < text.len() && !text.is_char_boundary(end) {
        end += 1;
    }
    sanitize_display_text(&text[start..end], 180)
}

fn build_c2pa_summary(
    format: &str,
    active: &Option<C2paManifestDetail>,
    hash_status: &C2paHashStatus,
    has_ai_action: bool,
    manifest_count: usize,
) -> (String, String) {
    let gen_label = active
        .as_ref()
        .and_then(|m| {
            m.claim_generator.clone().or_else(|| {
                m.claim_generator_info
                    .first()
                    .map(|g| g.name.clone())
            })
        })
        .unwrap_or_else(|| "未知签发工具".to_owned());
    let gen_label_en = active
        .as_ref()
        .and_then(|m| {
            m.claim_generator.clone().or_else(|| {
                m.claim_generator_info
                    .first()
                    .map(|g| g.name.clone())
            })
        })
        .unwrap_or_else(|| "Unknown Generator".to_owned());

    let ai_zh = if has_ai_action {
        "，且动作链包含 AI 生成声明"
    } else {
        ""
    };
    let ai_en = if has_ai_action {
        ", with AI generation action declared"
    } else {
        ""
    };

    let zh = format!(
        "在 {format} 容器中解析到 {manifest_count} 份 C2PA 清单（签发工具：{gen_label}），数据完整性状态：{}{ai_zh}。",
        hash_status.label_zh()
    );
    let en = format!(
        "Parsed {manifest_count} C2PA manifest(s) from {format} container (generator: {gen_label_en}), integrity: {}{ai_en}.",
        hash_status.label_en()
    );
    (zh, en)
}

// ---------------------------------------------------------------------------
// 5A. Pillar 3 Enhancement: DWT-DCT Invisible Watermark Probe
// ---------------------------------------------------------------------------

/// Evidentiary confidence tier for invisible watermark probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WatermarkConfidenceTier {
    StrongFingerprint,
    ProbabilityInference,
}

impl WatermarkConfidenceTier {
    pub fn label_zh(self) -> &'static str {
        match self {
            WatermarkConfidenceTier::StrongFingerprint => "强指纹命中",
            WatermarkConfidenceTier::ProbabilityInference => "概率统计推断",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            WatermarkConfidenceTier::StrongFingerprint => "Strong Fingerprint",
            WatermarkConfidenceTier::ProbabilityInference => "Probability Inference",
        }
    }
}

/// Detected DWT-DCT frequency-domain invisible watermark finding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InvisibleWatermarkFinding {
    pub algorithm: String,
    pub channel: String,
    pub bit_length: usize,
    pub matched_signature: Option<String>,
    pub extracted_hex: String,
    pub bit_consensus: f32,
    pub blocks_analyzed: usize,
    pub tiles_voted: usize,
    pub bit_match_ratio: f32,
    pub tier: WatermarkConfidenceTier,
    pub summary_zh: String,
    pub summary_en: String,
}

#[derive(Clone, Copy)]
enum DwtDctChannel {
    U,
    V,
    B,
}

impl DwtDctChannel {
    fn label(self) -> &'static str {
        match self {
            DwtDctChannel::U => "U",
            DwtDctChannel::V => "V",
            DwtDctChannel::B => "B",
        }
    }
}

#[derive(Clone, Copy)]
enum DwtDctExtractMode {
    /// Mid-frequency DCT coefficient parity (`dct[1][2]`, QIM step = 16.0).
    MidFreqParity,
    /// Mid-frequency DCT pair sign correlation (`dct[1][2] - dct[2][1]`).
    MidFreqDiffSign,
    /// Diffusers `invisible-watermark` (`dwtDct`) quantized DCT DC coefficient (`dct[0][0]`, scale = 36.0).
    DiffusersDcParity,
}

impl DwtDctExtractMode {
    fn label(self) -> &'static str {
        match self {
            DwtDctExtractMode::MidFreqParity => "DWT-DCT MidFreq-QIM",
            DwtDctExtractMode::MidFreqDiffSign => "DWT-DCT MidFreq-Diff",
            DwtDctExtractMode::DiffusersDcParity => "DWT-DCT Diffusers-QIM",
        }
    }
}

/// Probes an RGBA image buffer for Stable Diffusion / Diffusers-style Haar 1-level DWT + 4x4 DCT
/// invisible watermarks across U, V, and B channels with strict false-positive guards.
pub fn probe_invisible_watermark_dwtdct(
    rgba: &RgbaImageBuffer,
) -> Option<InvisibleWatermarkFinding> {
    let w = rgba.width as usize;
    let h = rgba.height as usize;
    if w < 64 || h < 64 || rgba.pixels.len() < w.saturating_mul(h).saturating_mul(4) {
        return None;
    }

    // Cap analysis region to at most 1024x1024 top-left aligned to 8-pixel multiples for speed.
    let aw = (w.min(1024) / 8) * 8;
    let ah = (h.min(1024) / 8) * 8;
    let ll_w = aw / 2;
    let ll_h = ah / 2;
    let bx_count = ll_w / 4;
    let by_count = ll_h / 4;
    let total_blocks = bx_count * by_count;
    if total_blocks < 64 {
        return None;
    }

    let dct_basis = build_dct4_basis();
    let mut best_finding: Option<(f32, InvisibleWatermarkFinding)> = None;

    for channel in [DwtDctChannel::U, DwtDctChannel::V, DwtDctChannel::B] {
        let ll = compute_haar_ll(rgba, aw, ah, channel);
        if channel_variance(&ll) < 4.0 {
            // Reject near-flat or monochromatic channels to prevent trivial quantization consensus.
            continue;
        }

        // Precompute 4x4 DCT blocks for this channel once.
        let mut mid_parity_bits = Vec::with_capacity(total_blocks);
        let mut mid_diff_bits = Vec::with_capacity(total_blocks);
        let mut dc_parity_bits = Vec::with_capacity(total_blocks);
        let mut mid_energy_sum = 0.0f64;

        for by in 0..by_count {
            for bx in 0..bx_count {
                let mut block = [[0.0f64; 4]; 4];
                for (r, row) in block.iter_mut().enumerate() {
                    let row_off = (by * 4 + r) * ll_w + (bx * 4);
                    row.copy_from_slice(&ll[row_off..row_off + 4]);
                }
                let dct = dct4_2d(&block, &dct_basis);
                let c12 = dct[1][2];
                let c21 = dct[2][1];
                mid_energy_sum += c12.abs() + c21.abs();

                let b_mid_qim = qim_parity_bit(c12, 16.0);
                let b_mid_diff = if c12 >= c21 { 1u8 } else { 0u8 };
                let b_dc_qim = qim_parity_bit(dct[0][0], 36.0);

                mid_parity_bits.push(b_mid_qim);
                mid_diff_bits.push(b_mid_diff);
                dc_parity_bits.push(b_dc_qim);
            }
        }

        let mean_mid_energy = mid_energy_sum / (total_blocks as f64);

        let mode_streams: &[(DwtDctExtractMode, &[u8], bool)] = &[
            (
                DwtDctExtractMode::MidFreqParity,
                &mid_parity_bits,
                mean_mid_energy >= 1.5,
            ),
            (
                DwtDctExtractMode::MidFreqDiffSign,
                &mid_diff_bits,
                mean_mid_energy >= 1.5,
            ),
            (DwtDctExtractMode::DiffusersDcParity, &dc_parity_bits, true),
        ];

        for &(mode, bits, energy_ok) in mode_streams {
            if !energy_ok {
                continue;
            }
            for &bit_len in &[48usize, 32usize] {
                if let Some((rank, finding)) =
                    evaluate_dwtdct_bitstream(bits, bit_len, channel, mode)
                {
                    let replace = best_finding
                        .as_ref()
                        .is_none_or(|(best_rank, _)| rank > *best_rank);
                    if replace {
                        best_finding = Some((rank, finding));
                    }
                }
            }
        }
    }

    best_finding.map(|(_, f)| f)
}

fn evaluate_dwtdct_bitstream(
    block_bits: &[u8],
    bit_len: usize,
    channel: DwtDctChannel,
    mode: DwtDctExtractMode,
) -> Option<(f32, InvisibleWatermarkFinding)> {
    let blocks_analyzed = block_bits.len();
    let tiles_voted = blocks_analyzed / bit_len;
    if blocks_analyzed < 16 || tiles_voted < 2 {
        return None;
    }

    let (voted_bits, consensus) = majority_vote_bits(block_bits, bit_len);
    if consensus < 0.78 {
        return None;
    }

    // Non-trivial payload entropy guard: reject all-0, all-1, or degenerate repeating 2-bit runs.
    let ones = voted_bits.iter().filter(|&&b| b == 1).count();
    let ones_ratio = (ones as f32) / (bit_len as f32);
    if !(0.20..=0.80).contains(&ones_ratio) {
        return None;
    }
    let transitions = voted_bits.windows(2).filter(|w| w[0] != w[1]).count();
    if transitions < 6 {
        return None;
    }

    // Anti-periodicity guard: real tiled watermarks peak sharply at exact period `bit_len`
    // compared against shifted control periods (both even and odd) and do not collapse to
    // short repeating sub-periods (such as alternating stripes or checkerboards).
    if has_short_subperiod(&voted_bits) {
        return None;
    }
    let control_consensus = [bit_len + 4, bit_len + 6, bit_len + 7, bit_len + 8]
        .into_iter()
        .map(|p| majority_vote_bits(block_bits, p).1)
        .fold(0.0f32, f32::max);
    let consensus_margin = consensus - control_consensus;

    // Check against canonical Stable Diffusion / Diffusers signatures.
    let mut best_sig: Option<(&'static str, f32)> = None;
    if bit_len == 48 {
        let ratio = signature_match_ratio(&voted_bits, &DIFFUSERS_SDV1_48BIT);
        if ratio >= 0.875 {
            best_sig = Some(("Diffusers StableDiffusionV1 (48-bit)", ratio));
        }
    } else if bit_len == 32 {
        let r2 = signature_match_ratio(&voted_bits, &SDV2_32BIT);
        let r1 = signature_match_ratio(&voted_bits, &SDV1_32BIT);
        if r2 >= 0.875 && r2 >= r1 {
            best_sig = Some(("Stable Diffusion SDV2 (32-bit)", r2));
        } else if r1 >= 0.875 {
            best_sig = Some(("Stable Diffusion SDV1 (32-bit)", r1));
        }
    }

    let extracted_bytes = bits_to_bytes(&voted_bits);
    let extracted_hex = hex_encode(&extracted_bytes);

    if let Some((sig_name, match_ratio)) = best_sig {
        if consensus_margin < 0.08 && consensus < 0.92 {
            return None;
        }
        let rank = 2.0 + match_ratio + consensus;
        let finding = InvisibleWatermarkFinding {
            algorithm: format!("{} ({}-bit)", mode.label(), bit_len),
            channel: channel.label().to_owned(),
            bit_length: bit_len,
            matched_signature: Some(sig_name.to_owned()),
            extracted_hex: extracted_hex.clone(),
            bit_consensus: consensus,
            blocks_analyzed,
            tiles_voted,
            bit_match_ratio: match_ratio,
            tier: WatermarkConfidenceTier::StrongFingerprint,
            summary_zh: format!(
                "在 {} 通道检测到 {} 频域隐形水印特征，匹配已知签名 {}（位一致率 {:.1}%，签名吻合度 {:.1}%，统计块数 {}）。",
                channel.label(),
                mode.label(),
                sig_name,
                consensus * 100.0,
                match_ratio * 100.0,
                blocks_analyzed
            ),
            summary_en: format!(
                "Detected {} frequency-domain watermark on {} channel matching {} (tile consensus {:.1}%, signature match {:.1}%, {} blocks).",
                mode.label(),
                channel.label(),
                sig_name,
                consensus * 100.0,
                match_ratio * 100.0,
                blocks_analyzed
            ),
        };
        return Some((rank, finding));
    }

    // No known signature matched: apply stricter statistical lock threshold for ProbabilityInference.
    if tiles_voted >= 4
        && blocks_analyzed >= 192
        && consensus >= 0.88
        && consensus_margin >= 0.14
        && (0.30..=0.70).contains(&ones_ratio)
        && transitions >= bit_len / 4
    {
        let rank = consensus;
        let finding = InvisibleWatermarkFinding {
            algorithm: format!("{} ({}-bit)", mode.label(), bit_len),
            channel: channel.label().to_owned(),
            bit_length: bit_len,
            matched_signature: None,
            extracted_hex: extracted_hex.clone(),
            bit_consensus: consensus,
            blocks_analyzed,
            tiles_voted,
            bit_match_ratio: 0.0,
            tier: WatermarkConfidenceTier::ProbabilityInference,
            summary_zh: format!(
                "在 {} 通道观察到高度一致的 {} 周期性位锁定（位一致率 {:.1}%，重复块组 {}，提取载荷 0x{}），但未命中公开标准签名，仅作概率统计参考，不能单独作为定性结论。",
                channel.label(),
                mode.label(),
                consensus * 100.0,
                tiles_voted,
                extracted_hex
            ),
            summary_en: format!(
                "Observed periodic bit lock in {} {} channel ({:.1}% consensus across {} tiles, payload 0x{}), without matching a known public signature; treat as statistical inference only.",
                mode.label(),
                channel.label(),
                consensus * 100.0,
                tiles_voted,
                extracted_hex
            ),
        };
        return Some((rank, finding));
    }

    None
}

fn has_short_subperiod(bits: &[u8]) -> bool {
    let n = bits.len();
    for period in [1usize, 2, 3, 4, 6, 8] {
        if period >= n {
            continue;
        }
        let mut matches = 0usize;
        for i in period..n {
            if bits[i] == bits[i - period] {
                matches += 1;
            }
        }
        let ratio = (matches as f32) / ((n - period) as f32);
        if ratio >= 0.85 {
            return true;
        }
    }
    false
}

fn majority_vote_bits(block_bits: &[u8], bit_len: usize) -> (Vec<u8>, f32) {
    let mut ones = vec![0usize; bit_len];
    let mut counts = vec![0usize; bit_len];
    for (idx, &b) in block_bits.iter().enumerate() {
        let slot = idx % bit_len;
        counts[slot] += 1;
        if b != 0 {
            ones[slot] += 1;
        }
    }
    let mut voted = Vec::with_capacity(bit_len);
    let mut consensus_sum = 0.0f64;
    for slot in 0..bit_len {
        let total = counts[slot].max(1);
        let o = ones[slot];
        let z = total - o;
        if o >= z {
            voted.push(1);
            consensus_sum += (o as f64) / (total as f64);
        } else {
            voted.push(0);
            consensus_sum += (z as f64) / (total as f64);
        }
    }
    (voted, (consensus_sum / (bit_len as f64)) as f32)
}

fn signature_match_ratio(voted_bits: &[u8], sig_bytes: &[u8]) -> f32 {
    let total_bits = sig_bytes.len() * 8;
    if voted_bits.len() != total_bits || total_bits == 0 {
        return 0.0;
    }
    let mut matched = 0usize;
    for (byte_idx, &sb) in sig_bytes.iter().enumerate() {
        for bit_in_byte in 0..8 {
            let expected = (sb >> (7 - bit_in_byte)) & 1;
            if voted_bits[byte_idx * 8 + bit_in_byte] == expected {
                matched += 1;
            }
        }
    }
    (matched as f32) / (total_bits as f32)
}

fn bits_to_bytes(bits: &[u8]) -> Vec<u8> {
    bits.chunks(8)
        .map(|chunk| {
            let mut b = 0u8;
            for &bit in chunk {
                b = (b << 1) | (bit & 1);
            }
            if chunk.len() < 8 {
                b <<= 8 - chunk.len();
            }
            b
        })
        .collect()
}

fn qim_parity_bit(coeff: f64, step: f64) -> u8 {
    let q = (coeff / step).floor() as i64;
    q.rem_euclid(2) as u8
}

fn compute_haar_ll(
    rgba: &RgbaImageBuffer,
    aw: usize,
    ah: usize,
    channel: DwtDctChannel,
) -> Vec<f64> {
    let stride = rgba.width as usize;
    let ll_w = aw / 2;
    let ll_h = ah / 2;
    let mut ll = vec![0.0f64; ll_w * ll_h];

    let sample_at = |x: usize, y: usize| -> f64 {
        let idx = (y * stride + x) * 4;
        let r = rgba.pixels[idx] as f64;
        let g = rgba.pixels[idx + 1] as f64;
        let b = rgba.pixels[idx + 2] as f64;
        match channel {
            DwtDctChannel::B => b,
            DwtDctChannel::U => {
                let yv = 0.299 * r + 0.587 * g + 0.114 * b;
                0.492 * (b - yv) + 128.0
            }
            DwtDctChannel::V => {
                let yv = 0.299 * r + 0.587 * g + 0.114 * b;
                0.877 * (r - yv) + 128.0
            }
        }
    };

    for r in 0..ll_h {
        let y0 = r * 2;
        for c in 0..ll_w {
            let x0 = c * 2;
            let a = sample_at(x0, y0);
            let b = sample_at(x0 + 1, y0);
            let d = sample_at(x0, y0 + 1);
            let e = sample_at(x0 + 1, y0 + 1);
            ll[r * ll_w + c] = 0.5 * (a + b + d + e);
        }
    }
    ll
}

fn channel_variance(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    values.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n
}

fn build_dct4_basis() -> [[f64; 4]; 4] {
    let mut basis = [[0.0f64; 4]; 4];
    for (u, row) in basis.iter_mut().enumerate() {
        let alpha = if u == 0 { 0.5 } else { (0.5f64).sqrt() };
        for (x, cell) in row.iter_mut().enumerate() {
            *cell = alpha * (((2 * x + 1) as f64) * (u as f64) * PI / 8.0).cos();
        }
    }
    basis
}

fn dct4_2d(block: &[[f64; 4]; 4], basis: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    // tmp = basis * block
    let mut tmp = [[0.0f64; 4]; 4];
    for u in 0..4 {
        for c in 0..4 {
            let mut sum = 0.0;
            for r in 0..4 {
                sum += basis[u][r] * block[r][c];
            }
            tmp[u][c] = sum;
        }
    }
    // out = tmp * basis^T
    let mut out = [[0.0f64; 4]; 4];
    for u in 0..4 {
        for v in 0..4 {
            let mut sum = 0.0;
            for c in 0..4 {
                sum += tmp[u][c] * basis[v][c];
            }
            out[u][v] = sum;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 5B. Pillar 3 Enhancement: Extended Chinese & Global AI Platform Registry
// ---------------------------------------------------------------------------

/// Geographic ecosystem category of an AI generation platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlatformRegion {
    China,
    Global,
}

/// Strength of a platform metadata signature match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SignatureStrength {
    Moderate,
    Strong,
}

/// Matched AI generation platform fingerprint from EXIF/XMP/IPTC/PNG text/comments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformSignatureHit {
    pub platform_id: String,
    pub platform_name_zh: String,
    pub platform_name_en: String,
    pub vendor: String,
    pub region: PlatformRegion,
    pub strength: SignatureStrength,
    pub matched_keyword: String,
    pub source_field: String,
    pub evidence_snippet: String,
    pub explanation_zh: String,
    pub explanation_en: String,
}

struct PlatformPattern {
    keyword: &'static str,
    strength: SignatureStrength,
    require_word_boundary: bool,
    require_ai_context: bool,
}

struct PlatformRule {
    id: &'static str,
    name_zh: &'static str,
    name_en: &'static str,
    vendor: &'static str,
    region: PlatformRegion,
    patterns: &'static [PlatformPattern],
}

const PLATFORM_RULES: &[PlatformRule] = &[
    // --- Chinese AI Platforms ---
    PlatformRule {
        id: "jimeng",
        name_zh: "即梦 (Dreamina)",
        name_en: "Jimeng / Dreamina",
        vendor: "ByteDance",
        region: PlatformRegion::China,
        patterns: &[
            PlatformPattern {
                keyword: "dreamina",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "jimeng",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "即梦",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "bytedance_aigc",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "jianying_aigc",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
        ],
    },
    PlatformRule {
        id: "doubao",
        name_zh: "豆包 (Doubao)",
        name_en: "Doubao",
        vendor: "ByteDance",
        region: PlatformRegion::China,
        patterns: &[
            PlatformPattern {
                keyword: "doubao",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "豆包",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "seedream",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "ciciai",
                strength: SignatureStrength::Moderate,
                require_word_boundary: true,
                require_ai_context: false,
            },
        ],
    },
    PlatformRule {
        id: "kling",
        name_zh: "可灵 (Kling)",
        name_en: "Kling AI",
        vendor: "Kuaishou / Kwai",
        region: PlatformRegion::China,
        patterns: &[
            PlatformPattern {
                keyword: "klingai",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "可灵",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "kuaishou_aigc",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "kwai_aigc",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "kolors",
                strength: SignatureStrength::Moderate,
                require_word_boundary: true,
                require_ai_context: true,
            },
            PlatformPattern {
                keyword: "kling",
                strength: SignatureStrength::Moderate,
                require_word_boundary: true,
                require_ai_context: true,
            },
        ],
    },
    PlatformRule {
        id: "wenxin_yige",
        name_zh: "文心一格 (ERNIE)",
        name_en: "Baidu Wenxin Yige / ERNIE",
        vendor: "Baidu",
        region: PlatformRegion::China,
        patterns: &[
            PlatformPattern {
                keyword: "文心一格",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "yige.baidu",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "wenxinyige",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "ernie-vilg",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "baidu_aigc",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
        ],
    },
    PlatformRule {
        id: "tongyi_wanxiang",
        name_zh: "通义万相 (Wanxiang)",
        name_en: "Tongyi Wanxiang",
        vendor: "Alibaba",
        region: PlatformRegion::China,
        patterns: &[
            PlatformPattern {
                keyword: "通义万相",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "wanxiang",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "wanx",
                strength: SignatureStrength::Moderate,
                require_word_boundary: true,
                require_ai_context: true,
            },
            PlatformPattern {
                keyword: "aliyun_aigc",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "tongyi",
                strength: SignatureStrength::Moderate,
                require_word_boundary: true,
                require_ai_context: true,
            },
        ],
    },
    PlatformRule {
        id: "zhipu_cogview",
        name_zh: "智谱清言 (CogView)",
        name_en: "Zhipu Qingyan / CogView",
        vendor: "Zhipu AI",
        region: PlatformRegion::China,
        patterns: &[
            PlatformPattern {
                keyword: "智谱清言",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "cogview",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "chatglm",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "zhipuai",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "智谱",
                strength: SignatureStrength::Moderate,
                require_word_boundary: false,
                require_ai_context: true,
            },
        ],
    },
    PlatformRule {
        id: "hailuo_minimax",
        name_zh: "海螺 AI (MiniMax)",
        name_en: "Hailuo AI / MiniMax",
        vendor: "MiniMax",
        region: PlatformRegion::China,
        patterns: &[
            PlatformPattern {
                keyword: "hailuoai",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "海螺ai",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "minimax_aigc",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "hailuo",
                strength: SignatureStrength::Moderate,
                require_word_boundary: true,
                require_ai_context: true,
            },
            PlatformPattern {
                keyword: "minimax",
                strength: SignatureStrength::Moderate,
                require_word_boundary: true,
                require_ai_context: true,
            },
            PlatformPattern {
                keyword: "海螺",
                strength: SignatureStrength::Moderate,
                require_word_boundary: false,
                require_ai_context: true,
            },
        ],
    },
    PlatformRule {
        id: "liblibai",
        name_zh: "LiblibAI (哩布哩布)",
        name_en: "LiblibAI",
        vendor: "LiblibAI",
        region: PlatformRegion::China,
        patterns: &[
            PlatformPattern {
                keyword: "liblibai",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "liblib.art",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "哩布哩布",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "liblib",
                strength: SignatureStrength::Moderate,
                require_word_boundary: true,
                require_ai_context: false,
            },
        ],
    },
    PlatformRule {
        id: "runninghub",
        name_zh: "RunningHub",
        name_en: "RunningHub",
        vendor: "RunningHub",
        region: PlatformRegion::China,
        patterns: &[
            PlatformPattern {
                keyword: "runninghub",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "runninghub.cn",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "runninghub.ai",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
        ],
    },
    PlatformRule {
        id: "hunyuan",
        name_zh: "腾讯混元 (Hunyuan)",
        name_en: "Tencent Hunyuan",
        vendor: "Tencent",
        region: PlatformRegion::China,
        patterns: &[
            PlatformPattern {
                keyword: "腾讯混元",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "hunyuan",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "tencent_aigc",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
        ],
    },
    // --- Global AI Platforms ---
    PlatformRule {
        id: "flux_bfl",
        name_zh: "FLUX (Black Forest Labs)",
        name_en: "FLUX / Black Forest Labs",
        vendor: "Black Forest Labs",
        region: PlatformRegion::Global,
        patterns: &[
            PlatformPattern {
                keyword: "black forest labs",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "blackforestlabs",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "flux.1",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "flux1-dev",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "flux1-schnell",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "flux-pro",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "bfl.ml",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
        ],
    },
    PlatformRule {
        id: "ideogram",
        name_zh: "Ideogram",
        name_en: "Ideogram",
        vendor: "Ideogram",
        region: PlatformRegion::Global,
        patterns: &[
            PlatformPattern {
                keyword: "ideogram.ai",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "ideogram",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
        ],
    },
    PlatformRule {
        id: "recraft",
        name_zh: "Recraft",
        name_en: "Recraft",
        vendor: "Recraft",
        region: PlatformRegion::Global,
        patterns: &[
            PlatformPattern {
                keyword: "recraft.ai",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "recraft-v3",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "recraft",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
        ],
    },
    PlatformRule {
        id: "leonardo",
        name_zh: "Leonardo.ai",
        name_en: "Leonardo.ai",
        vendor: "Leonardo.ai",
        region: PlatformRegion::Global,
        patterns: &[
            PlatformPattern {
                keyword: "leonardo.ai",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "leonardoai",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "leonardo ai",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "leonardo_phoenix",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
        ],
    },
    PlatformRule {
        id: "adobe_firefly",
        name_zh: "Adobe Firefly",
        name_en: "Adobe Firefly",
        vendor: "Adobe",
        region: PlatformRegion::Global,
        patterns: &[
            PlatformPattern {
                keyword: "adobe firefly",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "firefly.adobe",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "firefly image",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "firefly",
                strength: SignatureStrength::Moderate,
                require_word_boundary: true,
                require_ai_context: true,
            },
        ],
    },
    PlatformRule {
        id: "openai_dalle_gpt",
        name_zh: "OpenAI (DALL-E / ChatGPT / GPT-Image)",
        name_en: "OpenAI DALL-E / ChatGPT / GPT-Image",
        vendor: "OpenAI",
        region: PlatformRegion::Global,
        patterns: &[
            PlatformPattern {
                keyword: "dall-e",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "dall·e",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "dalle3",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "gpt-image-1",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "gpt-4o",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "chatgpt",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "openai",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
        ],
    },
    PlatformRule {
        id: "google_imagen_synthid",
        name_zh: "Google (Imagen / Gemini / SynthID)",
        name_en: "Google Imagen / Gemini / SynthID",
        vendor: "Google",
        region: PlatformRegion::Global,
        patterns: &[
            PlatformPattern {
                keyword: "synthid",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "google imagen",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "imagen-3",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "imagen 3",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "made with google ai",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "google deepmind",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "imagen",
                strength: SignatureStrength::Moderate,
                require_word_boundary: true,
                require_ai_context: true,
            },
            PlatformPattern {
                keyword: "gemini",
                strength: SignatureStrength::Moderate,
                require_word_boundary: true,
                require_ai_context: true,
            },
        ],
    },
    PlatformRule {
        id: "midjourney",
        name_zh: "Midjourney",
        name_en: "Midjourney",
        vendor: "Midjourney",
        region: PlatformRegion::Global,
        patterns: &[
            PlatformPattern {
                keyword: "midjourney",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "--niji",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "--ar ",
                strength: SignatureStrength::Moderate,
                require_word_boundary: false,
                require_ai_context: true,
            },
        ],
    },
    PlatformRule {
        id: "stability_sd",
        name_zh: "Stability AI (SDXL / SD3)",
        name_en: "Stability AI / SDXL / SD3",
        vendor: "Stability AI",
        region: PlatformRegion::Global,
        patterns: &[
            PlatformPattern {
                keyword: "stability ai",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "stability.ai",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "stable diffusion",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "dreamstudio",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "sdxl",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "sd3.5",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "sd3_medium",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
        ],
    },
    PlatformRule {
        id: "runway",
        name_zh: "Runway",
        name_en: "Runway",
        vendor: "Runway",
        region: PlatformRegion::Global,
        patterns: &[
            PlatformPattern {
                keyword: "runwayml",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "runway gen-3",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "runway gen-2",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "runway",
                strength: SignatureStrength::Moderate,
                require_word_boundary: true,
                require_ai_context: true,
            },
        ],
    },
    PlatformRule {
        id: "luma",
        name_zh: "Luma AI",
        name_en: "Luma AI",
        vendor: "Luma Labs",
        region: PlatformRegion::Global,
        patterns: &[
            PlatformPattern {
                keyword: "lumalabs",
                strength: SignatureStrength::Strong,
                require_word_boundary: true,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "luma dream machine",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "luma.ai",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
            PlatformPattern {
                keyword: "luma ai",
                strength: SignatureStrength::Strong,
                require_word_boundary: false,
                require_ai_context: false,
            },
        ],
    },
];

/// Scans EXIF/XMP/IPTC/PNG text/comment blobs for Chinese and Global AI platform signatures.
pub fn detect_extended_platform_signatures(
    text_blobs: &[(String, String)],
) -> Vec<PlatformSignatureHit> {
    let mut best_by_platform: HashMap<&'static str, PlatformSignatureHit> = HashMap::new();

    for (source_field, raw_text) in text_blobs {
        if raw_text.trim().is_empty() {
            continue;
        }
        let lower_text = raw_text.to_lowercase();
        let lower_source = source_field.to_lowercase();
        let has_ai_ctx = has_ai_context(&lower_source, &lower_text);

        for rule in PLATFORM_RULES {
            for pat in rule.patterns {
                if pat.require_ai_context && !has_ai_ctx {
                    continue;
                }
                let matched_pos = if pat.require_word_boundary {
                    find_word_boundary(&lower_text, pat.keyword)
                } else {
                    lower_text.find(pat.keyword)
                };

                let Some(pos) = matched_pos else {
                    continue;
                };

                let should_insert = best_by_platform
                    .get(rule.id)
                    .is_none_or(|prev| pat.strength > prev.strength);

                if should_insert {
                    let snippet = extract_context_snippet(raw_text, &lower_text, pos, pat.keyword.len());
                    let hit = PlatformSignatureHit {
                        platform_id: rule.id.to_owned(),
                        platform_name_zh: rule.name_zh.to_owned(),
                        platform_name_en: rule.name_en.to_owned(),
                        vendor: rule.vendor.to_owned(),
                        region: rule.region,
                        strength: pat.strength,
                        matched_keyword: pat.keyword.to_owned(),
                        source_field: sanitize_display_text(source_field, 80),
                        evidence_snippet: snippet,
                        explanation_zh: format!(
                            "在元数据字段 {} 中匹配到 {} 平台标识特征（关键词：{}）。",
                            sanitize_display_text(source_field, 64),
                            rule.name_zh,
                            pat.keyword
                        ),
                        explanation_en: format!(
                            "Matched {} platform signature in metadata field {} (keyword: {}).",
                            rule.name_en,
                            sanitize_display_text(source_field, 64),
                            pat.keyword
                        ),
                    };
                    best_by_platform.insert(rule.id, hit);
                }
                break; // Highest priority matching pattern for this rule in this blob
            }
        }
    }

    // Return deterministic order: Strong first, then rule definition order.
    let mut results = Vec::with_capacity(best_by_platform.len());
    for rule in PLATFORM_RULES {
        if let Some(hit) = best_by_platform.remove(rule.id) {
            results.push(hit);
        }
    }
    results.sort_by(|a, b| b.strength.cmp(&a.strength));
    results
}

fn has_ai_context(lower_source: &str, lower_text: &str) -> bool {
    const CTX_TOKENS: &[&str] = &[
        "aigc",
        "c2pa",
        "trainedalgorithmic",
        "digitalsourcetype",
        "prompt",
        "negative prompt",
        "cfg scale",
        "sampler",
        "workflow",
        "comfyui",
        "generative",
        "ai generated",
        "ai_generated",
        "contentproducer",
        "produceid",
        "claim_generator",
        "生成式",
        "人工智能",
        "智能生成",
        "模型",
    ];
    CTX_TOKENS
        .iter()
        .any(|tok| lower_source.contains(tok) || lower_text.contains(tok))
}

fn find_word_boundary(haystack: &str, needle: &str) -> Option<usize> {
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    let mut offset = 0usize;
    while let Some(rel) = haystack[offset..].find(needle) {
        let start = offset + rel;
        let end = start + nlen;
        let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return Some(start);
        }
        offset = start + 1;
        while offset < haystack.len() && !haystack.is_char_boundary(offset) {
            offset += 1;
        }
    }
    None
}

fn extract_context_snippet(
    original: &str,
    lower: &str,
    match_pos: usize,
    match_len: usize,
) -> String {
    // Only index into `original` directly if lengths match; otherwise slice `lower` safely.
    let target = if original.len() == lower.len() {
        original
    } else {
        lower
    };
    let mut start = match_pos.saturating_sub(32);
    while start > 0 && !target.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = (match_pos + match_len + 64).min(target.len());
    while end < target.len() && !target.is_char_boundary(end) {
        end += 1;
    }
    sanitize_display_text(&target[start..end], 140)
}

// ---------------------------------------------------------------------------
// Shared Utility Helpers
// ---------------------------------------------------------------------------

fn push_unique(list: &mut Vec<String>, item: String) {
    if !item.is_empty() && !list.iter().any(|existing| existing == &item) {
        list.push(item);
    }
}

fn sanitize_display_text(raw: &str, max_chars: usize) -> String {
    let cleaned: String = raw
        .chars()
        .map(|ch| match ch {
            '!' | '！' => '.',
            c if c.is_control() => ' ',
            c => c,
        })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for (i, ch) in collapsed.chars().enumerate() {
        if i >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // --- Minimal CBOR, JUMBF, DER & Container Builders for Tests ---

    fn cbor_enc_head(out: &mut Vec<u8>, major: u8, val: u64) {
        let m = major << 5;
        if val < 24 {
            out.push(m | (val as u8));
        } else if val <= 0xFF {
            out.push(m | 24);
            out.push(val as u8);
        } else if val <= 0xFFFF {
            out.push(m | 25);
            out.extend_from_slice(&(val as u16).to_be_bytes());
        } else if val <= 0xFFFF_FFFF {
            out.push(m | 26);
            out.extend_from_slice(&(val as u32).to_be_bytes());
        } else {
            out.push(m | 27);
            out.extend_from_slice(&val.to_be_bytes());
        }
    }

    fn cbor_encode(v: &CborValue) -> Vec<u8> {
        let mut out = Vec::new();
        cbor_encode_into(v, &mut out);
        out
    }

    fn cbor_encode_into(v: &CborValue, out: &mut Vec<u8>) {
        match v {
            CborValue::Unsigned(u) => cbor_enc_head(out, 0, *u),
            CborValue::Negative(n) => {
                let mag = (-1i128 - *n) as u64;
                cbor_enc_head(out, 1, mag);
            }
            CborValue::Bytes(b) => {
                cbor_enc_head(out, 2, b.len() as u64);
                out.extend_from_slice(b);
            }
            CborValue::Text(s) => {
                cbor_enc_head(out, 3, s.len() as u64);
                out.extend_from_slice(s.as_bytes());
            }
            CborValue::Array(arr) => {
                cbor_enc_head(out, 4, arr.len() as u64);
                for item in arr {
                    cbor_encode_into(item, out);
                }
            }
            CborValue::Map(map) => {
                cbor_enc_head(out, 5, map.len() as u64);
                for (k, val) in map {
                    cbor_encode_into(k, out);
                    cbor_encode_into(val, out);
                }
            }
            CborValue::Bool(false) => out.push(0xF4),
            CborValue::Bool(true) => out.push(0xF5),
            CborValue::Null => out.push(0xF6),
            CborValue::Float(f) => {
                out.push(0xFB);
                out.extend_from_slice(&f.to_be_bytes());
            }
            CborValue::Tag(t, inner) => {
                cbor_enc_head(out, 6, *t);
                cbor_encode_into(inner, out);
            }
        }
    }

    fn make_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
        out.extend_from_slice(fourcc);
        out.extend_from_slice(payload);
        out
    }

    fn make_jumd(uuid: [u8; 16], label: Option<&str>, id: Option<u32>) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&uuid);
        let mut toggles = 0x01u8;
        if label.is_some() {
            toggles |= 0x02;
        }
        if id.is_some() {
            toggles |= 0x04;
        }
        payload.push(toggles);
        if let Some(l) = label {
            payload.extend_from_slice(l.as_bytes());
            payload.push(0);
        }
        if let Some(v) = id {
            payload.extend_from_slice(&v.to_be_bytes());
        }
        make_box(b"jumd", &payload)
    }

    fn make_jumb(uuid: [u8; 16], label: Option<&str>, children: &[Vec<u8>]) -> Vec<u8> {
        let mut inner = make_jumd(uuid, label, None);
        for c in children {
            inner.extend_from_slice(c);
        }
        make_box(b"jumb", &inner)
    }

    fn make_der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
        let mut out = vec![tag];
        if content.len() < 128 {
            out.push(content.len() as u8);
        } else if content.len() <= 0xFF {
            out.push(0x81);
            out.push(content.len() as u8);
        } else {
            out.push(0x82);
            out.extend_from_slice(&(content.len() as u16).to_be_bytes());
        }
        out.extend_from_slice(content);
        out
    }

    fn make_synthetic_x509_der(
        issuer_cn: &str,
        issuer_org: &str,
        subject_cn: &str,
        subject_org: &str,
        not_before_utc: &str,
        not_after_gen: &str,
    ) -> Vec<u8> {
        let rdn = |oid: &[u8], val: &str| -> Vec<u8> {
            let mut seq_body = make_der_tlv(0x06, oid);
            seq_body.extend_from_slice(&make_der_tlv(0x0C, val.as_bytes()));
            let seq = make_der_tlv(0x30, &seq_body);
            make_der_tlv(0x31, &seq)
        };
        let mut issuer_body = rdn(&[0x55, 0x04, 0x0A], issuer_org);
        issuer_body.extend_from_slice(&rdn(&[0x55, 0x04, 0x03], issuer_cn));
        let issuer = make_der_tlv(0x30, &issuer_body);

        let mut subject_body = rdn(&[0x55, 0x04, 0x0A], subject_org);
        subject_body.extend_from_slice(&rdn(&[0x55, 0x04, 0x03], subject_cn));
        let subject = make_der_tlv(0x30, &subject_body);

        let mut val_body = make_der_tlv(0x17, not_before_utc.as_bytes());
        val_body.extend_from_slice(&make_der_tlv(0x18, not_after_gen.as_bytes()));
        let validity = make_der_tlv(0x30, &val_body);

        let version = make_der_tlv(0xA0, &make_der_tlv(0x02, &[2]));
        let serial = make_der_tlv(0x02, &[0x01, 0x02, 0x03]);
        let sig_alg = make_der_tlv(0x30, &make_der_tlv(0x06, &[0x2A, 0x86, 0x48]));

        let mut tbs_body = Vec::new();
        tbs_body.extend_from_slice(&version);
        tbs_body.extend_from_slice(&serial);
        tbs_body.extend_from_slice(&sig_alg);
        tbs_body.extend_from_slice(&issuer);
        tbs_body.extend_from_slice(&validity);
        tbs_body.extend_from_slice(&subject);
        let tbs = make_der_tlv(0x30, &tbs_body);

        let mut cert_body = tbs;
        cert_body.extend_from_slice(&sig_alg);
        cert_body.extend_from_slice(&make_der_tlv(0x03, &[0x00, 0xDE, 0xAD]));
        make_der_tlv(0x30, &cert_body)
    }

    fn make_png_chunk(ctype: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(ctype);
        out.extend_from_slice(data);
        out.extend_from_slice(&[0u8; 4]); // CRC not checked by C2PA container scanner
        out
    }

    fn build_full_c2pa_manifest_store(
        hash_alg: &str,
        expected_hash: &[u8],
        exclusions: &[(u64, u64)],
    ) -> Vec<u8> {
        let cbor_uuid = [
            0x63, 0x62, 0x6F, 0x72, 0x00, 0x11, 0x00, 0x10, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ];

        // 1. c2pa.actions.v2
        let actions_val = CborValue::Map(vec![(
            CborValue::Text("actions".to_owned()),
            CborValue::Array(vec![
                CborValue::Map(vec![
                    (
                        CborValue::Text("action".to_owned()),
                        CborValue::Text("c2pa.created".to_owned()),
                    ),
                    (
                        CborValue::Text("when".to_owned()),
                        CborValue::Text("2026-06-15T08:30:00Z".to_owned()),
                    ),
                    (
                        CborValue::Text("softwareAgent".to_owned()),
                        CborValue::Map(vec![
                            (
                                CborValue::Text("name".to_owned()),
                                CborValue::Text("Adobe Firefly".to_owned()),
                            ),
                            (
                                CborValue::Text("version".to_owned()),
                                CborValue::Text("3.0".to_owned()),
                            ),
                        ]),
                    ),
                    (
                        CborValue::Text("digitalSourceType".to_owned()),
                        CborValue::Text(
                            "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
                                .to_owned(),
                        ),
                    ),
                ]),
                CborValue::Map(vec![
                    (
                        CborValue::Text("action".to_owned()),
                        CborValue::Text("c2pa.resized".to_owned()),
                    ),
                    (
                        CborValue::Text("softwareAgent".to_owned()),
                        CborValue::Text("Photoshop 25.9".to_owned()),
                    ),
                ]),
            ]),
        )]);
        let actions_box = make_jumb(
            cbor_uuid,
            Some("c2pa.actions.v2"),
            &[make_box(b"cbor", &cbor_encode(&actions_val))],
        );

        // 2. c2pa.ingredient.v2
        let ing_val = CborValue::Map(vec![
            (
                CborValue::Text("dc:title".to_owned()),
                CborValue::Text("base_sketch.png".to_owned()),
            ),
            (
                CborValue::Text("dc:format".to_owned()),
                CborValue::Text("image/png".to_owned()),
            ),
            (
                CborValue::Text("relationship".to_owned()),
                CborValue::Text("parentOf".to_owned()),
            ),
            (
                CborValue::Text("instanceID".to_owned()),
                CborValue::Text("xmp:iid:1111-2222".to_owned()),
            ),
            (
                CborValue::Text("documentID".to_owned()),
                CborValue::Text("xmp:did:aaaa-bbbb".to_owned()),
            ),
        ]);
        let ing_box = make_jumb(
            cbor_uuid,
            Some("c2pa.ingredient.v2"),
            &[make_box(b"cbor", &cbor_encode(&ing_val))],
        );

        // 3. c2pa.hash.data
        let excl_cbor = exclusions
            .iter()
            .map(|&(start, length)| {
                CborValue::Map(vec![
                    (
                        CborValue::Text("start".to_owned()),
                        CborValue::Unsigned(start),
                    ),
                    (
                        CborValue::Text("length".to_owned()),
                        CborValue::Unsigned(length),
                    ),
                ])
            })
            .collect();
        let hash_val = CborValue::Map(vec![
            (
                CborValue::Text("alg".to_owned()),
                CborValue::Text(hash_alg.to_owned()),
            ),
            (
                CborValue::Text("hash".to_owned()),
                CborValue::Bytes(expected_hash.to_vec()),
            ),
            (
                CborValue::Text("exclusions".to_owned()),
                CborValue::Array(excl_cbor),
            ),
        ]);
        let hash_box = make_jumb(
            cbor_uuid,
            Some("c2pa.hash.data"),
            &[make_box(b"cbor", &cbor_encode(&hash_val))],
        );

        let assertions_box = make_jumb(
            UUID_C2PA_ASSERTIONS,
            Some("c2pa.assertions"),
            &[actions_box, ing_box, hash_box],
        );

        // 4. c2pa.claim.v2
        let claim_val = CborValue::Map(vec![
            (
                CborValue::Text("claim_generator".to_owned()),
                CborValue::Text("Adobe_Firefly/3.0 c2pa-rs/0.36".to_owned()),
            ),
            (
                CborValue::Text("claim_generator_info".to_owned()),
                CborValue::Array(vec![CborValue::Map(vec![
                    (
                        CborValue::Text("name".to_owned()),
                        CborValue::Text("Adobe Firefly".to_owned()),
                    ),
                    (
                        CborValue::Text("version".to_owned()),
                        CborValue::Text("3.0.1".to_owned()),
                    ),
                ])]),
            ),
            (
                CborValue::Text("dc:title".to_owned()),
                CborValue::Text("demo_artwork.png".to_owned()),
            ),
            (
                CborValue::Text("dc:format".to_owned()),
                CborValue::Text("image/png".to_owned()),
            ),
            (
                CborValue::Text("instanceID".to_owned()),
                CborValue::Text("xmp:iid:9999-8888".to_owned()),
            ),
            (
                CborValue::Text("alg".to_owned()),
                CborValue::Text(hash_alg.to_owned()),
            ),
        ]);
        let claim_box = make_jumb(
            UUID_C2PA_CLAIM,
            Some("c2pa.claim.v2"),
            &[make_box(b"cbor", &cbor_encode(&claim_val))],
        );

        // 5. c2pa.signature (COSE_Sign1 with X.509 cert + sigTst)
        let cert_der = make_synthetic_x509_der(
            "DigiCert Content Credentials CA",
            "DigiCert Inc",
            "Adobe Content Authenticity Signer",
            "Adobe Inc.",
            "250101000000Z",
            "20280101235959Z",
        );
        let protected = cbor_encode(&CborValue::Map(vec![(
            CborValue::Unsigned(1),
            CborValue::Negative(-7), // ES256
        )]));
        let unprotected = CborValue::Map(vec![
            (
                CborValue::Unsigned(33), // x5chain
                CborValue::Array(vec![CborValue::Bytes(cert_der)]),
            ),
            (
                CborValue::Unsigned(260), // sigTst
                CborValue::Bytes(vec![0x30, 0x00]),
            ),
        ]);
        let cose = CborValue::Tag(
            18,
            Box::new(CborValue::Array(vec![
                CborValue::Bytes(protected),
                unprotected,
                CborValue::Null,
                CborValue::Bytes(vec![0xAA; 64]),
            ])),
        );
        let sig_box = make_jumb(
            UUID_C2PA_SIGNATURE,
            Some("c2pa.signature"),
            &[make_box(b"cbor", &cbor_encode(&cose))],
        );

        let manifest_box = make_jumb(
            UUID_C2PA_MANIFEST,
            Some("urn:uuid:12345678-1234-5678-1234-567812345678"),
            &[assertions_box, claim_box, sig_box],
        );

        make_jumb(UUID_C2PA_STORE, Some("c2pa"), &[manifest_box])
    }

    // --- Test 1: NIST FIPS 180-4 SHA-256 / SHA-384 / SHA-512 ---

    #[test]
    fn sha256_nist_test_vectors_and_streaming() {
        assert_eq!(
            hex_encode(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let multi = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(
            hex_encode(&sha256(multi)),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        // Verify byte-by-byte streaming matches one-shot
        let mut h = Sha256Hasher::new();
        for b in multi {
            h.update(std::slice::from_ref(b));
        }
        assert_eq!(h.finalize(), sha256(multi));
    }

    #[test]
    fn sha384_and_sha512_nist_test_vectors() {
        assert_eq!(
            hex_encode(&sha384(b"")),
            "38b060a751ac96384cd9327eb1b1e36a21fdb71114be07434c0cc7bf63f6e1da274edebfe76f65fbd51ad2f14898b95b"
        );
        assert_eq!(
            hex_encode(&sha384(b"abc")),
            "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"
        );
        let long_msg = b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
        assert_eq!(
            hex_encode(&sha384(long_msg)),
            "09330c33f71147e83d192fc782cd1b4753111b173b3b05d22fa08086e3b0f712fcc7c71a557e2db966c3e9fa91746039"
        );

        assert_eq!(
            hex_encode(&sha512(b"")),
            "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
        );
        assert_eq!(
            hex_encode(&sha512(b"abc")),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
        assert_eq!(
            hex_encode(&sha512(long_msg)),
            "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909"
        );

        let mut h512 = Sha512Hasher::new();
        for chunk in long_msg.chunks(13) {
            h512.update(chunk);
        }
        assert_eq!(h512.finalize(), sha512(long_msg));
    }

    // --- Test 2: RFC 8949 CBOR Decoder ---

    #[test]
    fn cbor_decoder_handles_types_indefinite_and_safety_guards() {
        let sample = CborValue::Map(vec![
            (CborValue::Text("u".to_owned()), CborValue::Unsigned(1_000_000)),
            (CborValue::Text("n".to_owned()), CborValue::Negative(-42)),
            (
                CborValue::Text("b".to_owned()),
                CborValue::Bytes(vec![1, 2, 3]),
            ),
            (CborValue::Text("flag".to_owned()), CborValue::Bool(true)),
            (CborValue::Text("nil".to_owned()), CborValue::Null),
            (CborValue::Text("f".to_owned()), CborValue::Float(3.25)),
            (
                CborValue::Text("tag".to_owned()),
                CborValue::Tag(18, Box::new(CborValue::Unsigned(7))),
            ),
        ]);
        let enc = cbor_encode(&sample);
        let dec = decode_cbor(&enc).unwrap();
        assert_eq!(dec, sample);

        // Indefinite-length array, map, text string, byte string, and half-precision float (0x3C00 = 1.0)
        let indef_bytes = vec![
            0x9F, // indefinite array
            0x7F, 0x62, b'h', b'i', 0x61, b'!', 0xFF, // indefinite text "hi!"
            0x5F, 0x41, 0xAA, 0x41, 0xBB, 0xFF, // indefinite bytes [0xAA, 0xBB]
            0xBF, 0x61, b'k', 0xF9, 0x3C, 0x00, 0xFF, // indefinite map {"k": 1.0_f16}
            0xFF, // end array
        ];
        let parsed = decode_cbor(&indef_bytes).unwrap();
        let arr = parsed.as_array().unwrap();
        assert_eq!(arr[0].as_str(), Some("hi!"));
        assert_eq!(arr[1].as_bytes(), Some(&[0xAA, 0xBB][..]));
        assert_eq!(arr[2].map_get_str("k"), Some(&CborValue::Float(1.0)));

        // Recursion depth guard (> 32 nested arrays must fail cleanly)
        let deep = vec![0x81u8; 40];
        assert_eq!(decode_cbor(&deep), Err(CborError::MaxDepthExceeded));

        // Crafted giant byte-string length must fail without OOM
        let bomb = vec![0x5B, 0x7F, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
        assert!(decode_cbor(&bomb).is_err());
    }

    // --- Test 3 & 4: Full PNG / JPEG APP11 / WebP C2PA + Tamper Verification ---

    #[test]
    fn c2pa_png_full_verification_and_tamper_detection() {
        // Build PNG prefix (sig + IHDR) and suffix (IDAT + IEND), with caBX in the middle.
        let mut prefix = PNG_SIG.to_vec();
        prefix.extend_from_slice(&make_png_chunk(b"IHDR", &[0; 13]));
        let mut suffix = make_png_chunk(b"IDAT", b"PIXEL_STREAM_BYTES_1234567890");
        suffix.extend_from_slice(&make_png_chunk(b"IEND", &[]));

        // Compute SHA-256 of prefix + suffix (everything outside caBX chunk).
        let mut hasher = Sha256Hasher::new();
        hasher.update(&prefix);
        hasher.update(&suffix);
        let digest = hasher.finalize();

        // Build caBX iteratively so exclusion length matches exact encoded JUMBF length.
        let cabx_start = prefix.len() as u64;
        let mut excl_len = 0u64;
        for _ in 0..3 {
            let store = build_full_c2pa_manifest_store("sha256", &digest, &[(cabx_start, excl_len)]);
            excl_len = make_png_chunk(b"caBX", &store).len() as u64;
        }
        let store = build_full_c2pa_manifest_store("sha256", &digest, &[(cabx_start, excl_len)]);
        let cabx_chunk = make_png_chunk(b"caBX", &store);
        assert_eq!(cabx_chunk.len() as u64, excl_len);

        let mut png_bytes = Vec::new();
        png_bytes.extend_from_slice(&prefix);
        png_bytes.extend_from_slice(&cabx_chunk);
        png_bytes.extend_from_slice(&suffix);

        let report = analyze_c2pa_full(&png_bytes, &[]);
        assert!(report.has_jumbf);
        assert_eq!(report.container_format.as_deref(), Some("PNG"));
        assert_eq!(report.hash_status, C2paHashStatus::Verified);
        assert!(report.has_ai_action);
        assert_eq!(report.manifests.len(), 1);

        let active = report.active_manifest.as_ref().unwrap();
        assert_eq!(active.title.as_deref(), Some("demo_artwork.png"));
        assert_eq!(active.actions.len(), 2);
        assert!(active.actions[0].is_ai_action);
        assert_eq!(active.actions[0].software_agent.as_deref(), Some("Adobe Firefly 3.0"));
        assert_eq!(active.ingredients.len(), 1);
        assert_eq!(active.ingredients[0].relationship.as_deref(), Some("parentOf"));

        let cert = active.certificate.as_ref().unwrap();
        assert_eq!(cert.subject_cn.as_deref(), Some("Adobe Content Authenticity Signer"));
        assert_eq!(cert.subject_org.as_deref(), Some("Adobe Inc."));
        assert_eq!(cert.issuer_cn.as_deref(), Some("DigiCert Content Credentials CA"));
        assert_eq!(cert.issuer_org.as_deref(), Some("DigiCert Inc"));
        assert_eq!(cert.not_before.as_deref(), Some("2025-01-01 00:00:00 UTC"));
        assert_eq!(cert.not_after.as_deref(), Some("2028-01-01 23:59:59 UTC"));
        assert!(cert.has_timestamp_token);
        assert_eq!(cert.cose_alg.as_deref(), Some("ES256"));

        // Tamper 1 byte in IDAT -> must detect Tampered!
        let mut tampered = png_bytes.clone();
        let idat_byte_idx = prefix.len() + cabx_chunk.len() + 10;
        tampered[idat_byte_idx] ^= 0x01;
        let bad_report = analyze_c2pa_full(&tampered, &[]);
        assert!(matches!(bad_report.hash_status, C2paHashStatus::Tampered { .. }));
    }

    #[test]
    fn c2pa_jpeg_multi_segment_app11_reassembly_and_sha384() {
        let prefix = vec![0xFF, 0xD8]; // SOI
        let suffix = vec![0xFF, 0xDA, 0x00, 0x04, 0x00, 0x00, 0x11, 0x22, 0xFF, 0xD9];

        let mut h = Sha384Hasher::new();
        h.update(&prefix);
        h.update(&suffix);
        let digest384 = h.finalize();

        // Split JUMBF store across 2 APP11 segments (Z=1 and Z=2) for En=1.
        let build_app11_pair = |store: &[u8]| -> Vec<u8> {
            assert_eq!(&store[4..8], b"jumb");
            let box_header = &store[0..8]; // LBox + "jumb"
            let box_payload = &store[8..];
            let split = box_payload.len() / 2;

            let make_seg = |z: u32, body: &[u8]| -> Vec<u8> {
                let mut seg_payload = Vec::new();
                seg_payload.extend_from_slice(b"JP");
                seg_payload.extend_from_slice(&1u16.to_be_bytes()); // En=1
                seg_payload.extend_from_slice(&z.to_be_bytes());
                seg_payload.extend_from_slice(box_header);
                seg_payload.extend_from_slice(body);
                let mut seg = vec![0xFF, 0xEB];
                seg.extend_from_slice(&((seg_payload.len() + 2) as u16).to_be_bytes());
                seg.extend_from_slice(&seg_payload);
                seg
            };

            let mut both = make_seg(1, &box_payload[..split]);
            both.extend_from_slice(&make_seg(2, &box_payload[split..]));
            both
        };

        let mut excl_len = 0u64;
        for _ in 0..3 {
            let store = build_full_c2pa_manifest_store("sha384", &digest384, &[(2, excl_len)]);
            excl_len = build_app11_pair(&store).len() as u64;
        }
        let store = build_full_c2pa_manifest_store("sha384", &digest384, &[(2, excl_len)]);
        let app11_bytes = build_app11_pair(&store);
        assert_eq!(app11_bytes.len() as u64, excl_len);

        let mut jpg = Vec::new();
        jpg.extend_from_slice(&prefix);
        jpg.extend_from_slice(&app11_bytes);
        jpg.extend_from_slice(&suffix);

        let report = analyze_c2pa_full(&jpg, &[]);
        assert!(report.has_jumbf);
        assert_eq!(report.container_format.as_deref(), Some("JPEG"));
        assert_eq!(report.segments_reassembled, 2);
        assert_eq!(report.hash_status, C2paHashStatus::Verified);
        assert_eq!(
            report.active_manifest.as_ref().unwrap().hash_algorithm.as_deref(),
            Some("sha384")
        );
    }

    #[test]
    fn c2pa_webp_extraction_and_xmp_fallback() {
        // 1. WebP C2PA chunk
        let dummy_hash = sha256(b"dummy");
        let store = build_full_c2pa_manifest_store("sha256", &dummy_hash, &[]);
        let mut webp = Vec::new();
        webp.extend_from_slice(b"RIFF");
        let riff_size = (4 + 8 + store.len() + (store.len() & 1)) as u32;
        webp.extend_from_slice(&riff_size.to_le_bytes());
        webp.extend_from_slice(b"WEBP");
        webp.extend_from_slice(b"C2PA");
        webp.extend_from_slice(&(store.len() as u32).to_le_bytes());
        webp.extend_from_slice(&store);
        if (store.len() & 1) != 0 {
            webp.push(0);
        }

        let report = analyze_c2pa_full(&webp, &[]);
        assert!(report.has_jumbf);
        assert_eq!(report.container_format.as_deref(), Some("WebP"));
        assert_eq!(report.manifests.len(), 1);

        // 2. XMP-only fallback (no binary JUMBF)
        let xmp = "<x:xmpmeta><rdf:Description iptcExt:DigitalSourceType=\"http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia\" c2pa:manifest=\"present\"/></x:xmpmeta>";
        let xmp_report = analyze_c2pa_full(b"NOT_A_JUMBF_FILE", &[("XMP".to_owned(), xmp.to_owned())]);
        assert!(!xmp_report.has_jumbf);
        assert!(xmp_report.has_xmp_c2pa);
        assert!(xmp_report.has_ai_action);
        assert!(xmp_report
            .digital_source_types
            .iter()
            .any(|s| s == "trainedAlgorithmicMedia"));
    }

    // --- Test 5A: DWT-DCT Invisible Watermark Probe (Positive + Zero False-Positive Guards) ---

    fn idct4_2d(dct: &[[f64; 4]; 4], basis: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
        // tmp = basis^T * dct
        let mut tmp = [[0.0f64; 4]; 4];
        for r in 0..4 {
            for v in 0..4 {
                let mut sum = 0.0;
                for u in 0..4 {
                    sum += basis[u][r] * dct[u][v];
                }
                tmp[r][v] = sum;
            }
        }
        // out = tmp * basis
        let mut out = [[0.0f64; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let mut sum = 0.0;
                for v in 0..4 {
                    sum += tmp[r][v] * basis[v][c];
                }
                out[r][c] = sum;
            }
        }
        out
    }

    fn make_textured_rgba(w: u32, h: u32) -> RgbaImageBuffer {
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for y in 0..h {
            for x in 0..w {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let noise = ((state >> 33) & 0x1F) as i32 - 16;
                let base_r = (80 + (x * 90 / w) as i32 + noise).clamp(32, 224) as u8;
                let base_g = (90 + (y * 80 / h) as i32 - noise / 2).clamp(32, 224) as u8;
                let base_b = (100 + ((x + y) * 50 / (w + h)) as i32 + noise).clamp(32, 224) as u8;
                pixels.extend_from_slice(&[base_r, base_g, base_b, 255]);
            }
        }
        RgbaImageBuffer::from_raw(w, h, pixels).unwrap()
    }

    /// Synthesizes a Haar-DWT + 4x4 DCT watermarked Blue channel for unit testing.
    fn embed_dwtdct_b_channel(img: &mut RgbaImageBuffer, payload: &[u8], use_mid_freq: bool) {
        let w = img.width as usize;
        let h = img.height as usize;
        let ll_w = w / 2;
        let ll_h = h / 2;
        let bx_count = ll_w / 4;
        let by_count = ll_h / 4;
        let basis = build_dct4_basis();

        let mut bits = Vec::with_capacity(payload.len() * 8);
        for &byte in payload {
            for b in (0..8).rev() {
                bits.push((byte >> b) & 1);
            }
        }

        let mut ll = compute_haar_ll(img, w, h, DwtDctChannel::B);
        let mut block_idx = 0usize;
        for by in 0..by_count {
            for bx in 0..bx_count {
                let target_bit = bits[block_idx % bits.len()] as i64;
                let mut blk = [[0.0f64; 4]; 4];
                for r in 0..4 {
                    for c in 0..4 {
                        blk[r][c] = ll[(by * 4 + r) * ll_w + (bx * 4 + c)];
                    }
                }
                let mut dct = dct4_2d(&blk, &basis);
                if use_mid_freq {
                    let step = 16.0;
                    let mut q = (dct[1][2] / step).floor() as i64;
                    if q.rem_euclid(2) != target_bit {
                        q += 1;
                    }
                    dct[1][2] = (q as f64 + 0.5) * step;
                } else {
                    let step = 36.0;
                    let mut q = (dct[0][0] / step).floor() as i64;
                    if q.rem_euclid(2) != target_bit {
                        q += 1;
                    }
                    dct[0][0] = (q as f64 + 0.5) * step;
                }
                let recon = idct4_2d(&dct, &basis);
                for r in 0..4 {
                    for c in 0..4 {
                        let old_ll = ll[(by * 4 + r) * ll_w + (bx * 4 + c)];
                        let delta_px = (recon[r][c] - old_ll) * 0.5;
                        ll[(by * 4 + r) * ll_w + (bx * 4 + c)] = recon[r][c];
                        let y0 = (by * 4 + r) * 2;
                        let x0 = (bx * 4 + c) * 2;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let idx = ((y0 + dy) * w + (x0 + dx)) * 4 + 2;
                                let nb = (img.pixels[idx] as f64 + delta_px)
                                    .round()
                                    .clamp(0.0, 255.0) as u8;
                                img.pixels[idx] = nb;
                            }
                        }
                    }
                }
                block_idx += 1;
            }
        }
    }

    #[test]
    fn dwtdct_probe_detects_sdv1_48bit_and_sdv2_32bit_and_rejects_clean_images() {
        // 1. Clean textured image -> must return None
        let clean = make_textured_rgba(128, 128);
        assert!(
            probe_invisible_watermark_dwtdct(&clean).is_none(),
            "clean textured image triggered false positive"
        );

        // 2. Solid flat image -> must return None
        let flat = RgbaImageBuffer::from_raw(128, 128, vec![120u8; 128 * 128 * 4]).unwrap();
        assert!(probe_invisible_watermark_dwtdct(&flat).is_none());

        // 3. Embedded 48-bit Diffusers StableDiffusionV1 signature (DC parity)
        let mut sd1_img = make_textured_rgba(128, 128);
        embed_dwtdct_b_channel(&mut sd1_img, &DIFFUSERS_SDV1_48BIT, false);
        let hit1 = probe_invisible_watermark_dwtdct(&sd1_img)
            .expect("should detect embedded 48-bit Diffusers signature");
        assert_eq!(hit1.tier, WatermarkConfidenceTier::StrongFingerprint);
        assert_eq!(hit1.bit_length, 48);
        assert!(hit1.bit_consensus >= 0.78);
        assert!(hit1.bit_match_ratio >= 0.875);
        assert!(hit1
            .matched_signature
            .as_deref()
            .unwrap()
            .contains("StableDiffusionV1"));

        // 4. Embedded 32-bit SDV2 signature (Mid-frequency DCT parity)
        let mut sd2_img = make_textured_rgba(128, 128);
        embed_dwtdct_b_channel(&mut sd2_img, &SDV2_32BIT, true);
        let hit2 = probe_invisible_watermark_dwtdct(&sd2_img)
            .expect("should detect embedded 32-bit SDV2 signature");
        assert_eq!(hit2.tier, WatermarkConfidenceTier::StrongFingerprint);
        assert_eq!(hit2.bit_length, 32);
        assert!(hit2.bit_consensus >= 0.78);
        assert!(hit2
            .matched_signature
            .as_deref()
            .unwrap()
            .contains("SDV2"));
    }

    // --- Test 5B: Extended Chinese & Global AI Platform Registry ---

    #[test]
    fn extended_platform_registry_detects_chinese_and_global_platforms_without_false_positives() {
        let blobs = vec![
            (
                "PNG iTXt: AIGC".to_owned(),
                r#"{"Label":"1","ContentProducer":"即梦AI / Dreamina","ProduceID":"jm-2026"}"#
                    .to_owned(),
            ),
            (
                "EXIF: Software".to_owned(),
                "豆包 Seedream · 可灵 KlingAI · 通义万相 · 文心一格 · 智谱清言 CogView · 海螺AI · LiblibAI · RunningHub".to_owned(),
            ),
            (
                "XMP".to_owned(),
                "Black Forest Labs FLUX.1-dev; Ideogram.ai; Recraft-v3; Leonardo.ai; Adobe Firefly; OpenAI gpt-image-1; Google SynthID; Midjourney; Stability AI SDXL; RunwayML; Luma Dream Machine".to_owned(),
            ),
        ];

        let hits = detect_extended_platform_signatures(&blobs);
        let ids: Vec<&str> = hits.iter().map(|h| h.platform_id.as_str()).collect();
        for expected in [
            "jimeng",
            "doubao",
            "kling",
            "wenxin_yige",
            "tongyi_wanxiang",
            "zhipu_cogview",
            "hailuo_minimax",
            "liblibai",
            "runninghub",
            "flux_bfl",
            "ideogram",
            "recraft",
            "leonardo",
            "adobe_firefly",
            "openai_dalle_gpt",
            "google_imagen_synthid",
            "midjourney",
            "stability_sd",
            "runway",
            "luma",
        ] {
            assert!(
                ids.contains(&expected),
                "missing expected platform signature: {expected}; got {ids:?}"
            );
        }

        // Benign camera metadata with substrings ("sparkling", "influx", "gemini star") without AI context -> 0 hits!
        let benign = vec![
            (
                "EXIF: ImageDescription".to_owned(),
                "Sparkling water under influx of sunlight at runway 09R, constellation gemini photo"
                    .to_owned(),
            ),
            (
                "EXIF: Software".to_owned(),
                "Adobe Lightroom Classic 13.4".to_owned(),
            ),
        ];
        let benign_hits = detect_extended_platform_signatures(&benign);
        assert!(
            benign_hits.is_empty(),
            "benign photo metadata triggered false platform hits: {benign_hits:?}"
        );
    }

    #[test]
    fn user_facing_chinese_strings_contain_no_exclamation_or_emoji() {
        let blobs = vec![("XMP".to_owned(), "Dreamina / OpenAI".to_owned())];
        for hit in detect_extended_platform_signatures(&blobs) {
            assert!(!hit.explanation_zh.contains('!'));
            assert!(!hit.explanation_zh.contains('！'));
            assert!(!hit.platform_name_zh.contains('!'));
            assert!(!hit.platform_name_zh.contains('！'));
        }
        let empty_report = analyze_c2pa_bytes(b"plain");
        assert!(!empty_report.summary_zh.contains('!'));
        assert!(!empty_report.summary_zh.contains('！'));
    }

    #[test]
    fn c2pa_multi_manifest_sha512_and_malformed_inputs_never_panic() {
        // Multi-manifest PNG: parent ingredient manifest (old digest) + active manifest (valid SHA-512)
        let mut prefix = PNG_SIG.to_vec();
        prefix.extend_from_slice(&make_png_chunk(b"IHDR", &[0; 13]));
        let mut suffix = make_png_chunk(b"IDAT", b"MULTI_MANIFEST_PAYLOAD_SHA512");
        suffix.extend_from_slice(&make_png_chunk(b"IEND", &[]));

        let mut h512 = Sha512Hasher::new();
        h512.update(&prefix);
        h512.update(&suffix);
        let digest512 = h512.finalize();

        let make_two_manifest_store = |excl_len: u64| -> Vec<u8> {
            let parent_store = build_full_c2pa_manifest_store("sha256", &[0x11; 32], &[(0, 4)]);
            let active_store = build_full_c2pa_manifest_store(
                "sha512",
                &digest512,
                &[(prefix.len() as u64, excl_len)],
            );
            // Extract inner manifest boxes from each synthetic store
            let parent_boxes = parse_jumbf_boxes(&parent_store);
            let active_boxes = parse_jumbf_boxes(&active_store);
            let p_off = parent_boxes[0].children[1].offset;
            let p_sz = parent_boxes[0].children[1].size;
            let a_off = active_boxes[0].children[1].offset;
            let a_sz = active_boxes[0].children[1].size;
            make_jumb(
                UUID_C2PA_STORE,
                Some("c2pa"),
                &[
                    parent_store[p_off..p_off + p_sz].to_vec(),
                    active_store[a_off..a_off + a_sz].to_vec(),
                ],
            )
        };

        let mut excl_len = 0u64;
        for _ in 0..3 {
            let s = make_two_manifest_store(excl_len);
            excl_len = make_png_chunk(b"caBX", &s).len() as u64;
        }
        let s = make_two_manifest_store(excl_len);
        let cabx = make_png_chunk(b"caBX", &s);
        assert_eq!(cabx.len() as u64, excl_len);

        let mut png = Vec::new();
        png.extend_from_slice(&prefix);
        png.extend_from_slice(&cabx);
        png.extend_from_slice(&suffix);

        let rep = analyze_c2pa_full(&png, &[]);
        assert_eq!(rep.manifests.len(), 2);
        assert!(!rep.manifests[0].is_active);
        assert!(rep.manifests[1].is_active);
        assert_eq!(rep.hash_status, C2paHashStatus::Verified);
        assert_eq!(
            rep.active_manifest.as_ref().unwrap().hash_algorithm.as_deref(),
            Some("sha512")
        );

        // Malformed / truncated inputs across all parsers must return cleanly without panicking
        assert!(parse_jumbf_boxes(&[0x00, 0x00, 0x00, 0x02, b'j', b'u', b'm', b'b']).is_empty());
        assert!(parse_cose_sign1_certificate(&[0xFF, 0x00, 0x01]).is_none());
        assert!(parse_x509_der_basic(&[0x30, 0x84, 0xFF, 0xFF, 0xFF, 0xFF]).is_none());
        let tiny = RgbaImageBuffer::new_transparent(16, 16);
        assert!(probe_invisible_watermark_dwtdct(&tiny).is_none());
    }

    #[test]
    fn dwtdct_probe_handles_generic_bit_lock_and_rejects_striped_texture() {
        // 1. Custom non-public 48-bit balanced payload across >= 4 tiles (192+ blocks -> 160x160 = 400 blocks)
        // -> must report ProbabilityInference (NOT StrongFingerprint)
        let custom_payload = [0xA5, 0x3C, 0x69, 0x96, 0x5A, 0xC3];
        let mut custom_img = make_textured_rgba(160, 160);
        embed_dwtdct_b_channel(&mut custom_img, &custom_payload, true);
        let finding = probe_invisible_watermark_dwtdct(&custom_img)
            .expect("should detect strong custom 48-bit periodic bit lock as ProbabilityInference");
        assert_eq!(finding.tier, WatermarkConfidenceTier::ProbabilityInference);
        assert!(finding.matched_signature.is_none());
        assert_eq!(finding.extracted_hex, "a53c69965ac3");
        assert!(!finding.summary_zh.contains('!'));
        assert!(!finding.summary_zh.contains('！'));

        // 2. Repeating synthetic vertical stripes (non-watermark periodic pattern) -> anti-periodicity guard rejects!
        let mut striped_px = Vec::with_capacity(160 * 160 * 4);
        for _y in 0..160 {
            for x in 0..160 {
                let v = if (x / 8) % 2 == 0 { 60u8 } else { 200u8 };
                striped_px.extend_from_slice(&[v, v.wrapping_add(20), v.wrapping_sub(10), 255]);
            }
        }
        let striped = RgbaImageBuffer::from_raw(160, 160, striped_px).unwrap();
        assert!(
            probe_invisible_watermark_dwtdct(&striped).is_none(),
            "synthetic striped texture must not trigger watermark false positive"
        );
    }
}
