# Benchmarks

[日本語](benchmarks.ja.md) · [README](../README.en.md) · [Performance changes since v26.12.125 (Japanese)](performance-26.12.125.ja.md)

## Japanese OCR speed

We measured OCR on 23 screenshots and on 605 individual lines cropped from those screens. Times are medians with four CPU threads.

| Task | miwake 27.1.101 | PaddleOCR 3.8.0 |
|---|---:|---:|
| Detect and recognize all lines on a screen | 0.68 s/screen | 2.44 s/screen |
| Recognize one cropped line | 15.7 ms/line | 59.6 ms/line |

Both libraries used PP-OCRv6 small for detection and PP-OCRv6 medium for recognition. miwake used its fine-tuned release model and PaddleOCR used the official model. The full-screen runs returned 785 lines for miwake and 757 for PaddleOCR. False detections and split lines can increase those counts.

## Recognition accuracy on cropped lines

We scored recognition alone on the same 605 line crops. An exact match required the entire line to match the reference, including spaces. For each line, we counted the fewest substitutions, insertions and deletions needed to match the reference. We divided the total edits by the reference character count to get the character error rate (CER). Lower is better.

| Library | Exact lines | Edits / reference characters | CER |
|---|---:|---:|---:|
| miwake 27.1.101 | 568 / 605 | 50 / 3,637 | 1.37% |
| PaddleOCR 3.8.0 | 535 / 605 | 95 / 3,637 | 2.61% |

We removed line breaks, applied Unicode NFC and normalized character widths and punctuation variants such as the wave dash in both references and predictions. We counted an ellipsis as three periods. We previously used these screens to select miwake settings, so the results describe this image set.

## Full-screen template matching

We cropped templates from 19 screens at 1,280×720 and searched the entire screen after JPEG compression. All three implementations used normalized correlation with a threshold of 0.8. A result counted as correct only if the best match landed at the exact original coordinates. Times are medians per search with four CPU threads.

| Template | Correct (all three) | miwake 27.1.101 | OpenCV 4.14.0 | OpenCV 5.1.0 |
|---|---:|---:|---:|---:|
| 32×32 | 54 / 59 | 2.84 ms | 32.98 ms | 23.18 ms |
| 64×64 | 63 / 69 | 3.21 ms | 39.65 ms | 26.87 ms |
| Overall | 117 / 128 (91.4%) | 3.12 ms | 39.02 ms | 26.29 ms |

## Small-template accuracy and speed

We searched 96×96 RGB regions from 336 screenshots for square templates 1, 2, 4, 8 or 16 pixels across. Of the 6,410 cases, 5,608 required a correct location. The remaining 802 required rejecting a region after a brightness shift left no candidate within the color tolerance. Each library used one thread.

| Method | Correct locations | Correct rejections | Overall accuracy | Median per search |
|---|---:|---:|---:|---:|
| miwake 27.1.101 `auto` | 5,587 / 5,608 | 802 / 802 | 99.67% | 4.2 µs |
| OpenCV 4.14.0 `TM_CCOEFF_NORMED` | 3,979 / 5,608 | 0 / 802 | 62.07% | 248.8 µs |
| OpenCV 5.1.0 `TM_CCOEFF_NORMED` | 3,979 / 5,608 | 0 / 802 | 62.07% | 253.2 µs |
| OpenCV 4.14.0 `TM_SQDIFF` | 5,587 / 5,608 | 768 / 802 | 99.14% | 288.2 µs |
| OpenCV 5.1.0 `TM_SQDIFF` | 5,587 / 5,608 | 768 / 802 | 99.14% | 275.2 µs |

At these sizes, miwake's `auto` uses the maximum absolute channel difference and breaks ties by choosing the lowest mean squared difference. Normalized correlation can remain high after a brightness shift, which puts it at a disadvantage when a color change should count as a mismatch. [Thresholds and results by case](python.md#small-template-results)

## Hardware and measurement procedure

- On January 2, 2027, we benchmarked the PyPI build of miwake 27.1.101 and the other libraries on Windows 11 x64 with a Ryzen 7 5700X and Python 3.12.14. We limited every benchmark process to one logical CPU per physical core.
- For each input we ran one warm-up and took the median of three timed calls. The tables show the median across inputs from the first of two full runs. We excluded model loading, image loading, cropping, input conversion and scoring.
- We repeated the first full-screen OCR measurement for miwake because average system CPU use reached 37.1%, above the 33.75% limit. The two accepted runs took 680 and 679 ms per screen.
- We ran a third check wherever the second median differed from the first by more than 3%. In run order, line recognition took 15.7, 16.6 and 16.3 ms for miwake and 59.6, 61.5 and 61.5 ms for PaddleOCR. Full-screen searches with 64×64 templates took 3.21, 3.35 and 3.20 ms for miwake. For all other timings in the tables, the second run was within 1.4% of the first.
- OCR used 19 screens at 1,280×720 and two each at 1,136×640 and 960×640. We reused the engines and passed one screen at a time to `OcrEngine.recognize` and `PaddleOCR.predict`. For recognition alone, we expanded each annotated box by 2 px on all sides and passed one crop at a time to `recognize_line` and `TextRecognition.predict`.
- PaddleOCR used PaddlePaddle 3.2.2 with oneDNN. We capped the long side at 1,280 px for detection and set the recognition batch size to six for full screens. We disabled document orientation, text line orientation and document unwarping.
- We took full-screen templates from the center of each screen and the centers of its four quadrants. We excluded repeated patches and patches where the square root of the mean of the three channel variances was at most 2. We encoded each search image as JPEG with Pillow 13.0.0 (quality 80, 4:2:0).
- Matching times include finding the best location or rejecting the match using miwake's `find` and OpenCV's `matchTemplate` plus `minMaxLoc`. Full-screen searches used `zncc` and `TM_CCOEFF_NORMED`, respectively.

## CPU performance before and after optimization

We tested thread reuse, early rejection of template candidates and smaller convolution buffers together. We alternated between release builds of the [baseline](https://github.com/owayo/miwake/commit/8a329dc001e99a6dc0fb95194480690aa3d430bf) and the optimized code, calling the Python API on identical inputs. The last column shows the reduction in median latency.

| Operation | Inputs | Before | After | Reduction |
|---|---:|---:|---:|---:|
| Full-screen line detection and recognition | 23 screens | 1,355.1 ms | 1,235.4 ms | 8.8% |
| Recognition of cropped lines | 605 lines | 35.47 ms | 32.80 ms | 7.5% |
| Full-screen matching (normalized correlation) | 128 cases | 4.218 ms | 3.929 ms | 6.9% |
| Small-template matching (maximum color difference) | 1,427 cases | 0.2504 ms | 0.0300 ms | 88.0% |

Both builds returned the same OCR text, boxes, directions and confidence scores, and the same match coordinates, scores and no-match decisions on every input. We used the same hardware, thread counts and repetitions as above. We regenerated the small-template inputs using the same procedure, so some differ from those in the OpenCV comparison.

After 26.12.114 we reworked how inference buffers are allocated and how matrix products are laid out, the depthwise convolution, GELU and pooling kernels, and how short lines are read together. This table compares [26.12.114](https://github.com/owayo/miwake/commit/ee56ec0661a8ed2c0d2f381a393b25a8bb743974) with the reworked code using the same procedure. Its last column is the median of the per-input reductions.

| Operation | Inputs | Before | After | Reduction |
|---|---:|---:|---:|---:|
| Full-screen line detection and recognition | 23 screens | 1,288.6 ms | 831.7 ms | 31.0% |
| Recognition of cropped lines | 605 lines | 31.94 ms | 21.48 ms | 31.9% |

Both builds returned the same text, boxes, directions and confidence scores on every input. The full-screen row was measured without two changes: a region without text no longer yields a single weakly supported character, and lines where nothing was read are left out of the page result. With them, the 23 screens return 786 lines instead of 789 (three one-character lines disappear and the other 786 lines are unchanged). Template matching was not changed.

After 26.12.116 we made four changes, released in 26.12.117: recognition reuses its workspaces from line to line, the AVX2 matrix product computes each strip in one call, the detector input is built in parallel from a normalization lookup table, and the next line starts as soon as any line finishes. This table compares the [code before](https://github.com/owayo/miwake/commit/06c26e9738ca56a269b19764b229ee4ee2d8f17f) and [after](https://github.com/owayo/miwake/commit/8d7cafd05f6e2e9f6bc7a8c72f33efffa7ce1acb) these changes using the same procedure. Its last column is also the median of the per-input reductions.

| Operation | Inputs | Before | After | Reduction |
|---|---:|---:|---:|---:|
| Full-screen line detection and recognition | 23 screens | 822.6 ms | 730.3 ms | 10.6% |
| Recognition of cropped lines | 605 lines | 21.39 ms | 18.11 ms | 12.4% |

Both builds returned the same text, boxes, directions and confidence scores on every input. Template matching was not changed.

### Faster OCR and template matching in 26.12.119

OCR now processes more rows per matrix multiplication step and reduces work in convolution and character selection. Full-screen matching computes pixel sums for adjacent positions together. Small searches check for an exact match first. Python's `find` runs short, single-threaded searches on the calling thread.

On December 20, 2026, we built [26.12.118 from source](https://github.com/owayo/miwake/commit/57cb5ee352f345a990e07750243e5e8dde83948d) and [the optimized code](https://github.com/owayo/miwake/commit/ea7ed0bb0f893d28f09577cbf09df6ca2ab6f6f8) with the same release settings. We alternated between builds in Python using the same inputs and thread counts as above. The table shows the first of two runs. Times are medians across inputs. The last column gives the median of the reductions calculated separately for each input.

| Operation | Inputs | 26.12.118 | Updated | Reduction |
|---|---:|---:|---:|---:|
| Full-screen line detection and recognition | 23 screens | 728.4 ms | 686.2 ms | 5.7% |
| Recognition of cropped lines | 605 lines | 18.29 ms | 16.25 ms | 10.7% |
| Full-screen matching (`zncc`) | 128 cases | 3.62 ms | 3.10 ms | 12.9% |
| Small-template matching (`auto`) | 6,410 cases | 22.7 µs | 4.3 µs | 82.5% |

Both runs gave identical OCR text, boxes, directions, confidence scores and ruby positions. Match locations, scores and no-match decisions also agreed on every input. We verified the same outputs on additional inputs. Median reductions were 5.7% for OCR on 11 screens, 12.8% for 96 full-screen searches and 82.5% for 5,445 small-template searches from 298 frames.
