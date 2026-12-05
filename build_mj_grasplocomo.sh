#rm -rf build
mkdir -p build
pushd build


#sudo apt update
#sudo apt install libc++-18-dev
#sudo apt install libc++abi-18-dev
#sudo apt install libomp-18-dev
mkdir -p build
export CC=clang-18
export CXX=clang++-18
export CMAKE=~/CMAKE/3.30.0/bin/cmake

$CMAKE .. -G Ninja -DMUJOCO_HARDEN:BOOL=ON \
         -DCMAKE_INSTALL_PREFIX=../Release \
	 -DCMAKE_BUILD_TYPE:STRING=Release \
	 -DCMAKE_CXX_FLAGS:STRING="-stdlib=libc++ -D_GLIBCXX_USE_CXX11_ABI=1" \
         -DCMAKE_EXE_LINKER_FLAGS:STRING="-Wl,--no-as-needed -stdlib=libc++"

$CMAKE --build . -j8 --config=Release
$CMAKE --install .
popd
