# GPU-resident attention forward

Status: passed

| B | H | N | D | Status | Unfused GPU ms | Fused GPU ms | Flash GPU ms | U/F | U/FA | F/FA |
|---:|---:|---:|---:|:---|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 39 | 32 | passed | 0.109568 | 0.079872 | 0.015360 | 1.372 | 7.133 | 5.200 |
| 1 | 8 | 64 | 32 | passed | 0.126976 | 0.098816 | 0.017408 | 1.285 | 7.294 | 5.676 |
| 1 | 8 | 128 | 32 | passed | 0.224256 | 0.118784 | 0.023552 | 1.888 | 9.522 | 5.043 |
| 1 | 8 | 256 | 32 | passed | 0.507904 | 0.272384 | 0.044032 | 1.865 | 11.535 | 6.186 |
| 1 | 8 | 512 | 32 | passed | 1.571840 | 0.948224 | 0.113152 | 1.658 | 13.891 | 8.380 |
| 1 | 8 | 1024 | 32 | passed | 4.974080 | 3.303936 | 0.302080 | 1.506 | 16.466 | 10.937 |
| 128 | 8 | 39 | 32 | passed | 1.386496 | 1.118208 | 0.120832 | 1.240 | 11.475 | 9.254 |
| 128 | 8 | 64 | 32 | passed | 2.203136 | 1.535488 | 0.212480 | 1.435 | 10.369 | 7.227 |
| 128 | 8 | 128 | 32 | passed | 9.539072 | 6.037504 | 0.633856 | 1.580 | 15.049 | 9.525 |
| 128 | 8 | 256 | 32 | passed | 40.367105 | 22.694912 | 2.042880 | 1.779 | 19.760 | 11.109 |
| 128 | 8 | 512 | 32 | passed | 164.396545 | 89.918465 | 7.499264 | 1.828 | 21.922 | 11.990 |

GPU times are CUDA-event intervals for the whole native forward sequence, including any launch gaps. Allocation, uploads, downloads and validation are outside timing. Host completion times include event recording, dispatch and waiting; see JSON/CSV. All outputs are GPU FP32 [B,H,N,D]. These are course-kernel adaptations, not cuBLAS/PyTorch optimized baselines or full-training results. The shared preallocated workspace is not a per-method peak-memory measurement.
