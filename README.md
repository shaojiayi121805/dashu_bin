# dashu_bin

一个用 C++ 写的任意精度整数（大整数）头文件库，目前仍在开发中，接口和实现都可能变化。

这个仓库之前放过较早的版本。现在整理为只保留当前的主要源码、一个最小示例和一组基础自检；旧版内容可以在 git 历史里查看。

## 仓库内容

| 路径 | 说明 |
|---|---|
| `dashu_bin.h` | 主头文件。命名空间 `gjbin`，`BigInt` 使用以 2^64 为底的符号-绝对值表示，不依赖额外库。 |
| `dashu_bin_cuda.cu` | 可选的 CUDA 后端源码，默认不启用。CPU 路径不需要它。 |
| `examples/quickstart.cpp` | 最小用法示例。 |
| `tests/test_basic.cpp` | 不依赖测试框架的基础自检，全部通过返回 0。 |
| `LICENSE` | MIT 许可证。 |

## 编译与运行

需要支持 C++11 的编译器。以下命令和输出是在 Windows + MinGW-w64 g++ 16.2 上实际运行的结果：

```powershell
g++ -O2 -std=c++11 -I . examples/quickstart.cpp -o quickstart
.\quickstart.exe
```

输出：

```text
a = 123456789012345678901234567890
a (hex) = 18ee90ff6c373e0ee4e3f0ad2
bits of b = 257
divmod exact = yes
(2^64 + 1) / 3 = 6148914691236517205.66666666666666666666666666666666666666666666666667
1/3 + 1/6 = 1/2
powMod nonzero = yes
modInverse ok = yes
a * inv mod m == 1: yes
```

基础自检：

```powershell
g++ -O2 -std=c++11 -I . tests/test_basic.cpp -o test_basic
.\test_basic.exe
```

实测输出：

```text
all basic checks passed (15 checks)
```

## 目前验证到什么程度

- 上面的示例和 15 项基础自检在 g++ 16.2（C++11，`-O2`）下编译并运行通过。
- `dashu_bin_cuda.cu` 在 CUDA 13.4 下用 `nvcc -c ... -arch=sm_120` 编译成目标文件成功；尚未做链接和 GPU 运行验证，因此 GPU 路径是否可用没有确认。
- 没有做完整正确性验证，也没有做性能测试；本项目不提供性能对比数据。
- `dashu_bin.h` 中部分中文注释存在历史编码混杂（乱码），源码未改写，不影响本次编译运行。

这是一个新手项目，不保证可用性，仅供学习和试验使用。