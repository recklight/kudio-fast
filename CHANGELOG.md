# Changelog

All notable changes to **kudio-fast** are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-16

The first release: the loops behind kudio's enhancement, error rates, `min_cllr`
and `f0`, for kudio 5.2 and later, which pick them up on their own.

- The `mcra`, `minimum` and `initial` noise trackers; the decision-directed
  loop with the `wiener`, `mmse_stsa`, `logmmse` and `omlsa` rules; the gains
  of `specsub` and `multiband`; the frames of `StreamEnhancer`, FFT included;
  the frame loop of `trad_enhance`.
- To the bit with kudio's Python for every offline path except `mmse_stsa`,
  whose I0 and I1 come from their own series; `StreamEnhancer` and
  `trad_enhance` go through realfft and are within one float32 ulp a sample.
  E1 takes the Euler constant of the scipy installed.
- `StreamCore` copies and pickles, part way through a stream too, and on the
  same machine the copy goes on to the bit as the original would. The saved
  state carries a version, and a kudio-fast that reads another version refuses
  it.
- `edit_cost`, the table behind kudio's `wer`, `cer`, `word_errors` and
  `char_errors`. kudio hands it the tokens as ints and works the counts out of
  the cost it gives back, all in whole numbers, so the counts are the ones
  kudio's Python gives. Ctrl-C stops a pair that takes long, as it does in
  Python.
- `pool_blocks`, the pool-adjacent-violators loop behind kudio's `min_cllr`. It
  takes the targets and the trials at each distinct score and gives back those
  of each block, compared as fractions in 128 bits.
- `search_pitch`, the Viterbi search of kudio's `f0`, a block of frames at a
  time. It adds and compares in the order kudio's numpy does and takes the first
  of two courses as good, so the pitch, the voicing and the probability are the
  same to the bit.
- Wheels for Windows x64 and for manylinux x86_64 and aarch64, on the stable ABI
  of CPython 3.9, which the free-threaded builds do not load. On other platforms
  `pip install "kudio[fast]"` installs kudio alone, and `pip install kudio-fast`
  builds the sdist, which needs Rust. macOS is one of them, and this release has
  not been tested there. musl Linux on those two processors, a 32-bit Python on
  64-bit Windows or Linux and the free-threaded CPython 3.14 have no wheel either,
  but `kudio[fast]` takes them for the platforms that do and builds the sdist.
