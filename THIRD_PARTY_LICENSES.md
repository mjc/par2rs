# Third-Party Notices and Licenses

`par2rs` is licensed under `GPL-3.0-only` (see [`LICENSE`](LICENSE)). Portions of the checksum assembly kernels in `src/checksum/` incorporate or adapt third-party components under compatible permissive/public-domain terms:

## OpenSSL (`md5-x86_64.pl`, `md5-aarch64.pl`)

- **Used in**: Modified inline-assembly single-stream MD5 loops in [`src/checksum/md5_asm.rs`](src/checksum/md5_asm.rs) (`compress_1x_blocks_x86` and `compress_1x_blocks_aarch64`).
- **Upstream sources & copyright notices**:
  - OpenSSL `crypto/md5/asm/md5-x86_64.pl` (OpenSSL 3.5.0; originally authored by Marc Bevand and modified in OpenSSL) — Copyright 2005-2025 The OpenSSL Project Authors. All Rights Reserved.
  - OpenSSL `crypto/md5/asm/md5-aarch64.pl` (OpenSSL 3.5.0) — Copyright 2021-2025 The OpenSSL Project Authors. All Rights Reserved.
- **License**:
  Licensed under the Apache License, Version 2.0 (see [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)). These inline-assembly ports are modified from upstream OpenSSL.

## ParPar (`animetosho/ParPar`)

- **Used in**: Paired and AVX-512VL single/pair MD5 assembly include templates [`src/checksum/md5_pair_x86.inc`](src/checksum/md5_pair_x86.inc), [`src/checksum/md5_pair_x86_sse2.inc`](src/checksum/md5_pair_x86_sse2.inc), [`src/checksum/md5_pair_x86_avx512.inc`](src/checksum/md5_pair_x86_avx512.inc), [`src/checksum/md5_x86_avx512.inc`](src/checksum/md5_x86_avx512.inc), and [`src/checksum/md5_pair_aarch64.inc`](src/checksum/md5_pair_aarch64.inc).
- **License**: CC0-1.0 / Public Domain.
