// Lab 3 haftalik - CUDA ile kontrast germe, histogram esitleme, 3x3 ortalama ve 5x5 medyan
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

#define BLOK 256

bool cudaVarMi() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
    return n > 0;
}

__global__ void minMaxKernel(const unsigned char* g, int n, int* mn, int* mx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        atomicMin(mn, (int)g[i]);
        atomicMax(mx, (int)g[i]);
    }
}

__global__ void tabloKernel(const unsigned char* g, unsigned char* c, int n, const unsigned char* tablo) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = tablo[g[i]];
}

// her blok once kendi histogramini shared memory'de tutar, sonra global histograma ekler
__global__ void histKernel(const unsigned char* g, int n, int* hist) {
    __shared__ int yerel[256];
    for (int k = threadIdx.x; k < 256; k += blockDim.x) yerel[k] = 0;
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&yerel[g[i]], 1);
    __syncthreads();
    for (int k = threadIdx.x; k < 256; k += blockDim.x) atomicAdd(&hist[k], yerel[k]);
}

__global__ void ortalamaKernel(const unsigned char* g, unsigned char* c, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int t = 0;
    for (int i = -1; i <= 1; i++)
        for (int j = -1; j <= 1; j++) {
            int yy = min(max(y + i, 0), h - 1);
            int xx = min(max(x + j, 0), w - 1);
            t += g[yy * w + xx];
        }
    c[y * w + x] = (unsigned char)((2 * t + 9) / 18);  // t/9 yuvarlanmis
}

__global__ void medyanKernel(const unsigned char* g, unsigned char* c, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    unsigned char p[25];
    int n = 0;
    for (int i = -2; i <= 2; i++)
        for (int j = -2; j <= 2; j++) {
            int yy = min(max(y + i, 0), h - 1);
            int xx = min(max(x + j, 0), w - 1);
            p[n++] = g[yy * w + xx];
        }
    // insertion sort
    for (int i = 1; i < 25; i++) {
        unsigned char k = p[i];
        int j = i - 1;
        while (j >= 0 && p[j] > k) {
            p[j + 1] = p[j];
            j--;
        }
        p[j + 1] = k;
    }
    c[y * w + x] = p[12];
}

static unsigned char kirp(double v) { return (unsigned char)fmax(0.0, fmin(255.0, round(v))); }

void cudaKontrastGerme(const unsigned char* giris, unsigned char* cikis, int n) {
    unsigned char *dg, *dc, *dt;
    int *dmn, *dmx;
    cudaMalloc(&dg, n);
    cudaMalloc(&dc, n);
    cudaMalloc(&dt, 256);
    cudaMalloc(&dmn, sizeof(int));
    cudaMalloc(&dmx, sizeof(int));
    int mn = 255, mx = 0;
    cudaMemcpy(dg, giris, n, cudaMemcpyHostToDevice);
    cudaMemcpy(dmn, &mn, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dmx, &mx, sizeof(int), cudaMemcpyHostToDevice);
    minMaxKernel<<<(n + BLOK - 1) / BLOK, BLOK>>>(dg, n, dmn, dmx);
    cudaMemcpy(&mn, dmn, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&mx, dmx, sizeof(int), cudaMemcpyDeviceToHost);
    unsigned char tablo[256];
    for (int v = 0; v < 256; v++) tablo[v] = (mx == mn) ? v : kirp((v - mn) * 255.0 / (mx - mn));
    cudaMemcpy(dt, tablo, 256, cudaMemcpyHostToDevice);
    tabloKernel<<<(n + BLOK - 1) / BLOK, BLOK>>>(dg, dc, n, dt);
    cudaMemcpy(cikis, dc, n, cudaMemcpyDeviceToHost);
    cudaFree(dg);
    cudaFree(dc);
    cudaFree(dt);
    cudaFree(dmn);
    cudaFree(dmx);
}

void cudaHistogramEsitle(const unsigned char* giris, unsigned char* cikis, int n) {
    unsigned char *dg, *dc, *dt;
    int* dh;
    cudaMalloc(&dg, n);
    cudaMalloc(&dc, n);
    cudaMalloc(&dt, 256);
    cudaMalloc(&dh, 256 * sizeof(int));
    cudaMemcpy(dg, giris, n, cudaMemcpyHostToDevice);
    cudaMemset(dh, 0, 256 * sizeof(int));
    histKernel<<<(n + BLOK - 1) / BLOK, BLOK>>>(dg, n, dh);
    int hist[256];
    cudaMemcpy(hist, dh, sizeof(hist), cudaMemcpyDeviceToHost);

    long long cdf[256];
    cdf[0] = hist[0];
    for (int i = 1; i < 256; i++) cdf[i] = cdf[i - 1] + hist[i];
    long long cdfMin = 0;
    for (int i = 0; i < 256; i++)
        if (cdf[i] > 0) {
            cdfMin = cdf[i];
            break;
        }
    unsigned char tablo[256];
    for (int i = 0; i < 256; i++)
        tablo[i] = (n == cdfMin) ? i : kirp((double)(cdf[i] - cdfMin) / (n - cdfMin) * 255.0);
    cudaMemcpy(dt, tablo, 256, cudaMemcpyHostToDevice);
    tabloKernel<<<(n + BLOK - 1) / BLOK, BLOK>>>(dg, dc, n, dt);
    cudaMemcpy(cikis, dc, n, cudaMemcpyDeviceToHost);
    cudaFree(dg);
    cudaFree(dc);
    cudaFree(dt);
    cudaFree(dh);
}

void cudaOrtalama3x3(const unsigned char* giris, unsigned char* cikis, int w, int h) {
    int n = w * h;
    unsigned char *dg, *dc;
    cudaMalloc(&dg, n);
    cudaMalloc(&dc, n);
    cudaMemcpy(dg, giris, n, cudaMemcpyHostToDevice);
    dim3 blok(16, 16), izgara((w + 15) / 16, (h + 15) / 16);
    ortalamaKernel<<<izgara, blok>>>(dg, dc, w, h);
    cudaMemcpy(cikis, dc, n, cudaMemcpyDeviceToHost);
    cudaFree(dg);
    cudaFree(dc);
}

void cudaMedyan5x5(const unsigned char* giris, unsigned char* cikis, int w, int h) {
    int n = w * h;
    unsigned char *dg, *dc;
    cudaMalloc(&dg, n);
    cudaMalloc(&dc, n);
    cudaMemcpy(dg, giris, n, cudaMemcpyHostToDevice);
    dim3 blok(16, 16), izgara((w + 15) / 16, (h + 15) / 16);
    medyanKernel<<<izgara, blok>>>(dg, dc, w, h);
    cudaMemcpy(cikis, dc, n, cudaMemcpyDeviceToHost);
    cudaFree(dg);
    cudaFree(dc);
}
