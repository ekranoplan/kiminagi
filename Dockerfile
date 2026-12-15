FROM rocm/dev-ubuntu-26.04:10.2.0-full AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build git ca-certificates
WORKDIR /engine
RUN git init && git remote add origin https://github.com/ggml-org/llama.cpp && \
    git fetch --depth=1 origin 17cc84664dc95481dbd1dd3bf207a67a81261269 && git checkout FETCH_HEAD
COPY src/greedy.cuh ggml/src/ggml-cuda/kiminagi-greedy.cuh
COPY src/qwen4-*.cuh ggml/src/ggml-cuda/
COPY patches/gfx1101.patch /tmp/gfx1101.patch
RUN git apply /tmp/gfx1101.patch && \
    HIPCXX=/opt/rocm/llvm/bin/clang++ HIP_PATH=/opt/rocm cmake -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1101 \
    -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
    && cmake --build build --target llama --parallel 14
COPY licenses/*.txt /tmp/kiminagi-licenses/
RUN cmp LICENSE /tmp/kiminagi-licenses/llama.cpp.txt
COPY src src-kiminagi
COPY benchmark/*.cpp benchmark/*.h benchmark/
RUN set -e; flags="-std=c++20 -O3 -Isrc-kiminagi -Isrc -Iinclude -Iggml/include"; \
    g++ $flags -c src-kiminagi/engine.cpp -o engine.o; \
    for app in src-kiminagi/main benchmark/quick benchmark/suite; do \
      g++ $flags "$app.cpp" engine.o -Lbuild/bin -Wl,-rpath,/opt/kiminagi -Wl,-rpath-link,build/bin \
        -lllama -lggml -lggml-base -o "build/bin/${app##*/}"; \
    done; mv build/bin/main build/bin/kiminagi

FROM rocm/dev-ubuntu-26.04:10.2.0-full
COPY --from=build /engine/build/bin/ /opt/kiminagi/
COPY --from=build /tmp/kiminagi-licenses/ /usr/share/doc/kiminagi/licenses/
ENV GGML_CUDA_P2P=1
ENV LD_LIBRARY_PATH=/opt/kiminagi:/opt/rocm/lib
ENTRYPOINT ["/opt/kiminagi/kiminagi"]
