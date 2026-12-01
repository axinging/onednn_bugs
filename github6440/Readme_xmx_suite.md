## Quick start
```sh
g++ -O2 -std=c++17 xmx_suite.cpp -o xmx_suite -I<dir that contains CL/cl.h> -lOpenCL
./xmx_suite --list                    # shows the device selector, e.g. "--device 0:0"
./xmx_suite --stress 30               # all tests plus a 30 s stress run, about 40 s in total
```
Use the same environment as for your other OpenCL runs (`LD_LIBRARY_PATH`, `OCL_ICD_VENDORS`, ...). oneDNN ships the OpenCL headers in `third_party/opencl`. The program writes the same text to `xmx_suite_report.txt`; **please send that file.**

Options: `--device P:D` platform and device index