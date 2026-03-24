# Build From Source
TRITON_BUILD_WITH_CLANG_LLD=ON TRITON_BUILD_PROTON=OFF TRITON_BUILD_LITTLE_KERNEL=OFF TRITON_PLUGIN_DIRS=${REPO_PATH}/3rdparty/triton-ascend/third_party/ascend pip install ./python --verbose --no-build-isolation
