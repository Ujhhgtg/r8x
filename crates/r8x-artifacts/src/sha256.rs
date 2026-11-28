//! Pure-Rust streaming SHA-256 helper with runtime x86_64 SHA-NI hardware acceleration.

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const INIT: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Streaming SHA-256 hasher (avoids concatenating large multi-hundred-MB buffers).
pub(crate) struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
    use_shani: bool,
}

impl Sha256Hasher {
    pub(crate) fn new() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_shani = std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("sse4.1")
            && std::arch::is_x86_feature_detected!("ssse3");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let use_shani = false;

        Self {
            state: INIT,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
            use_shani,
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let blk = self.buf;
            self.compress_blocks(&blk);
            self.buf_len = 0;
            data = &data[need..];
        }
        let full_len = data.len() & !63;
        if full_len > 0 {
            self.compress_blocks(&data[..full_len]);
            data = &data[full_len..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub(crate) fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        let rem = self.buf_len;
        let pad_len = if rem < 56 { 56 - rem } else { 120 - rem };
        let mut tail = [0u8; 128];
        let tail_len = rem + pad_len + 8;
        tail[..rem].copy_from_slice(&self.buf[..rem]);
        tail[rem] = 0x80;
        tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
        self.compress_blocks(&tail[..tail_len]);

        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write as _;
            let _ = write!(out, "{word:08x}");
        }
        out
    }

    #[inline]
    fn compress_blocks(&mut self, blocks: &[u8]) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.use_shani {
            // SAFETY: runtime feature check verified `sha`, `sse4.1`, and `ssse3`.
            unsafe { compress_blocks_shani(&mut self.state, blocks) };
            return;
        }
        for chunk in blocks.chunks_exact(64) {
            let block: &[u8; 64] = chunk.try_into().unwrap();
            compress_scalar(&mut self.state, block);
        }
    }
}

/// Compute lowercase 64-char hex SHA-256 digest of `data`.
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256Hasher::new();
    hasher.update(data);
    hasher.finalize_hex()
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn compress_blocks_shani(state: &mut [u32; 8], blocks: &[u8]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let shuf_mask = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    let mut abef = _mm_set_epi32(
        state[0] as i32,
        state[1] as i32,
        state[4] as i32,
        state[5] as i32,
    );
    let mut cdgh = _mm_set_epi32(
        state[2] as i32,
        state[3] as i32,
        state[6] as i32,
        state[7] as i32,
    );

    macro_rules! k4 {
        ($i:expr) => {
            _mm_set_epi32(
                K[$i + 3] as i32,
                K[$i + 2] as i32,
                K[$i + 1] as i32,
                K[$i] as i32,
            )
        };
    }

    macro_rules! rounds4 {
        ($msg:expr, $kidx:expr) => {{
            let mut m = _mm_add_epi32($msg, k4!($kidx));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, m);
            m = _mm_shuffle_epi32(m, 0x0E);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, m);
        }};
    }

    macro_rules! sched {
        ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {{
            let mut m0 = _mm_sha256msg1_epu32($m0, $m1);
            let tmp = _mm_alignr_epi8($m3, $m2, 4);
            m0 = _mm_add_epi32(m0, tmp);
            _mm_sha256msg2_epu32(m0, $m3)
        }};
    }

    for chunk in blocks.chunks_exact(64) {
        let abef_save = abef;
        let cdgh_save = cdgh;

        let ptr = chunk.as_ptr() as *const __m128i;
        let mut msg0 = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(ptr) }, shuf_mask);
        let mut msg1 = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(ptr.add(1)) }, shuf_mask);
        let mut msg2 = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(ptr.add(2)) }, shuf_mask);
        let mut msg3 = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(ptr.add(3)) }, shuf_mask);

        rounds4!(msg0, 0);
        rounds4!(msg1, 4);
        rounds4!(msg2, 8);
        rounds4!(msg3, 12);

        msg0 = sched!(msg0, msg1, msg2, msg3);
        rounds4!(msg0, 16);
        msg1 = sched!(msg1, msg2, msg3, msg0);
        rounds4!(msg1, 20);
        msg2 = sched!(msg2, msg3, msg0, msg1);
        rounds4!(msg2, 24);
        msg3 = sched!(msg3, msg0, msg1, msg2);
        rounds4!(msg3, 28);

        msg0 = sched!(msg0, msg1, msg2, msg3);
        rounds4!(msg0, 32);
        msg1 = sched!(msg1, msg2, msg3, msg0);
        rounds4!(msg1, 36);
        msg2 = sched!(msg2, msg3, msg0, msg1);
        rounds4!(msg2, 40);
        msg3 = sched!(msg3, msg0, msg1, msg2);
        rounds4!(msg3, 44);

        msg0 = sched!(msg0, msg1, msg2, msg3);
        rounds4!(msg0, 48);
        msg1 = sched!(msg1, msg2, msg3, msg0);
        rounds4!(msg1, 52);
        msg2 = sched!(msg2, msg3, msg0, msg1);
        rounds4!(msg2, 56);
        msg3 = sched!(msg3, msg0, msg1, msg2);
        rounds4!(msg3, 60);

        abef = _mm_add_epi32(abef, abef_save);
        cdgh = _mm_add_epi32(cdgh, cdgh_save);
    }

    let mut abef_arr = [0u32; 4];
    let mut cdgh_arr = [0u32; 4];
    unsafe {
        _mm_storeu_si128(abef_arr.as_mut_ptr() as *mut __m128i, abef);
        _mm_storeu_si128(cdgh_arr.as_mut_ptr() as *mut __m128i, cdgh);
    }
    state[0] = abef_arr[3];
    state[1] = abef_arr[2];
    state[2] = cdgh_arr[3];
    state[3] = cdgh_arr[2];
    state[4] = abef_arr[1];
    state[5] = abef_arr[0];
    state[6] = cdgh_arr[1];
    state[7] = cdgh_arr[0];
}

#[inline]
fn compress_scalar(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, chunk) in block.chunks_exact(4).enumerate() {
        w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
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
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_hex(data: &[u8]) -> String {
        let mut h = Sha256Hasher {
            state: INIT,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
            use_shani: false,
        };
        h.update(data);
        h.finalize_hex()
    }

    #[test]
    fn matches_nist_vectors_and_scalar_streaming() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let big: Vec<u8> = (0..10_000).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        let expected = scalar_hex(&big);
        assert_eq!(sha256_hex(&big), expected);
        let mut streamed = Sha256Hasher::new();
        for chunk in big.chunks(37) {
            streamed.update(chunk);
        }
        assert_eq!(streamed.finalize_hex(), expected);
    }
}
