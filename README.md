# High-Performance ML Inference Engine — CPU prototype

C++20 native CPU inference prototype with a deterministic dense layer (128 inputs, 32 ReLU outputs), asynchronous futures, a bounded request queue, configurable worker threads and deadline-based dynamic request grouping. Workers drain accepted requests on shutdown; invalid shapes and submissions to unavailable queues are rejected.

## Build and run
Requires CMake 3.16+ and a C++20 compiler.
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/benchmark
```
## Correctness
Tests compare concurrent predictions with direct single-request inference, independently check one output, validate shape rejection, and verify draining and rejection after shutdown. GitHub Actions workflow runs the same build and tests.

## Benchmark methodology
20,000 identical 128-element vectors per configuration, two worker threads, up to 128 outstanding requests per client window, group limits 1, 8 and 32, 100 microsecond grouping deadline. Throughput includes submission and result collection. Observed latency is measured from submission to future retrieval in submission order, so includes client observation delay, not just execution. The checksum consumes all output elements. See benchmark-results.txt and environment.txt for actual local results. Single runs on shared hardware are noisy; repeat before claiming improvements.

## Limitations and next steps
Native CPU dense layer only, not a trained neural model. Grouped requests are evaluated sequentially inside each group; this is scheduling batching, not vectorized tensor batching. No ONNX Runtime, PyTorch export, gRPC, GPU or network transport yet. Next steps: integrate ONNX Runtime with true batched tensor input, add model export and a gRPC endpoint, then measure realistic models and multi-client traffic. Do not claim these integrations as implemented.
