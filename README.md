# docprep

**GPU document-image preprocessing for KYC and OCR pipelines.**
docprep takes phone photos of documents and, in batches on the GPU:

1. **Gates quality:** rejects blurry, glare-spotted, too-dark or washed-out photos *while
   the customer is still on the upload screen*, with a reason they can act on.
2. **Binarises:** Sauvola adaptive thresholding that copes with shadows and uneven light.
3. **Deskews:** finds the text angle to ±0.1° and straightens the page for OCR.

All of it is served over a FastAPI API: single image → PNG, many images → JSON report,
.zip → background job.

```
docprep synth --n 50 --out samples/             # labelled synthetic documents
docprep quality samples/*.png                   # ACCEPT / REJECT blurry,glare ...
docprep preprocess samples/*.png --out clean/   # binarised + deskewed PNGs
docprep evaluate --n 200                        # accuracy against ground truth
docprep serve
```

## Why
In digital onboarding (mobile money, lending, SACCO and bank KYC), a large share of failed
verifications come from bad photos, not bad customers. Every rejected document that
reaches OCR or a human reviewer costs money and a frustrated user. Checking quality in a
fraction of a second, and asking for a retake with a specific reason ("glare: tilt the
card away from the light"), is one of the highest-leverage fixes in the funnel. Doing it
in GPU batches keeps the cost per image low at onboarding-campaign volumes.

## Pipeline

```mermaid
flowchart LR
    A[JPEG / PNG bytes] -->|CPU threads: decode,<br/>EXIF rotate, letterbox| B[RGB batch<br/>N x H x W x 3 uint8]
    B -->|upload| C[rgb_to_gray]
    C --> Q[sharpness_maps<br/>Laplacian + Sobel] --> Q2[quality gate<br/>tenengrad, glare,<br/>brightness, contrast]
    C --> D[gauss_row / gauss_col<br/>shared tiles + constant weights]
    D --> E[integral images<br/>int64 CUB scans] --> F[sauvola kernel]
    F --> G[ink mask] --> H[projection_hist<br/>shared-memory histograms<br/>coarse 0.5 deg -> fine 0.05 deg]
    H --> I[rotate_bilinear] --> F2[sauvola again] --> O[binary, deskewed]
```

Every kernel processes the whole batch in one launch (`blockIdx.z` = image).

## Results (synthetic documents with exact ground truth)

Held-out set: 160 documents (seed 11) that weren't used for calibration (seed 7), at 1024×640.

| Task | Result |
|---|---|
| Skew estimation (true skew −12°…+12°) | mean error **0.025°**, p95 0.062°, max 0.107° |
| Blur detection, Tenengrad (configured threshold) | **97.5%** accuracy |
| Blur detection, variance of Laplacian (*best possible* threshold) | 84.4% |
| Glare detection | 100% |

**Why not the textbook blur metric?** Variance of the Laplacian amplifies sensor noise. On
photos that are blurred *and* noisy, it reports them as sharp: documents blurred with
σ = 3.5 scored higher than σ = 2.5. Tenengrad (Sobel energy) smooths while it
differentiates and separates them cleanly. → [Lesson 5](docs/lessons/05-quality-gates.md)

### Throughput

| | CPU (NumPy) | GPU |
|---|---:|---:|
| decode + letterbox (8 threads) | 356 img/s | (CPU-side) |
| full pipeline, batch of 16 | 4.8 img/s | *run notebook* |

Fill in the GPU column with `notebooks/colab_benchmark.ipynb` on a free T4. Once the GPU
path is fast, **decoding becomes the bottleneck**: the next step is GPU JPEG decoding
(nvJPEG / DALI). → [Lesson 4](docs/lessons/04-feeding-the-gpu.md)

## Quick start
```bash
pip install -e ".[dev]"            # CPU
pip install -e ".[gpu,dev]"        # + CuPy
pytest                             # 27 tests; GPU parity tests skip without a GPU
```

```bash
docprep serve &
curl -F files=@id_front.jpg -F files=@id_back.jpg localhost:8000/v1/quality
curl -F file=@statement.jpg "localhost:8000/v1/preprocess?output=binary" -o clean.png -D headers.txt
curl -F file=@batch.zip localhost:8000/v1/jobs          # then GET /v1/jobs/{id}, /results
```

## Design decisions → lessons
1. **Separable filters, shared-memory tiles and constant memory.** A Gaussian in 2k instead
   of k² multiplies per pixel, each input read from DRAM once. → [Lesson 1](docs/lessons/01-separable-filters-and-tiles.md)
2. **Integral images.** Any window's mean and variance in O(1). int64 keeps it exact.
   → [Lesson 2](docs/lessons/02-integral-images.md)
3. **Skew as histogramming.** Projection profiles with privatised shared-memory histograms
   and a coarse-to-fine search. → [Lesson 3](docs/lessons/03-skew-as-histograms.md)
4. **Feeding the GPU.** Batching, decode threads, prefetching, and where the bottleneck moves.
   → [Lesson 4](docs/lessons/04-feeding-the-gpu.md)
5. **Quality gates calibrated on labelled data.** Tenengrad vs Laplacian, held-out
   evaluation. → [Lesson 5](docs/lessons/05-quality-gates.md)
6. **Batched kernels and image layout.** `blockIdx.z` per image, interleaved RGB vs planar,
   clamp borders. → [Lesson 6](docs/lessons/06-batched-image-kernels.md)

More: [`docs/DESIGN.md`](docs/DESIGN.md) · [`docs/RESOURCES.md`](docs/RESOURCES.md) · [`ARTICLES.md`](ARTICLES.md)

## Talking about this project in an interview
- **Problem:** bad photos waste KYC money. Gate them early and clean the good ones for OCR.
- **CUDA techniques:** separable convolution with halo tiles in shared memory, weights in
  `__constant__` memory, integral images via scans, privatised shared-memory histograms with
  atomics, bilinear warping, all batched with 3D grids.
- **Correctness:** every op matches scipy/PIL (blur to 2e-4, Sobel exactly, rotation
  r > 0.999). Sauvola matches a brute-force window loop exactly. GPU kernels are tested
  against the NumPy versions.
- **Data-driven decision:** I measured that the standard blur metric fails under noise and
  replaced it, with held-out accuracy to back it up.
- **Limitations:** synthetic training and evaluation data (real photos add perspective
  distortion, so a homography from document corner detection is next), and fixed thresholds
  per resolution.

## Layout
```
docprep/   synthetic (labelled docs), ops (xp reference), kernels (CUDA), pipeline, evaluate, api, cli, bench
tests/     ops vs scipy/PIL/brute force + CUDA compile, pipeline accuracy + gate, API, GPU parity
docs/      DESIGN.md, RESOURCES.md, lessons/
```

## License
MIT
