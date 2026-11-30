// Goruntu Isleme - Lab 3: Uzamsal Filtreler
//
// Derleme:
//   g++ -O2 -std=c++17 main.cpp -o lab3 `pkg-config --cflags --libs opencv4` -pthread
// CUDA ile (NVIDIA GPU varsa):
//   nvcc -O2 -c cuda.cu -o cuda.o
//   g++ -O2 -std=c++17 -DCUDA_VAR main.cpp cuda.o -o lab3 `pkg-config --cflags --libs opencv4` -pthread -L/usr/local/cuda/lib64 -lcudart
// Calistirma: ./lab3   (sonuclar "sonuclar" klasorune kaydedilir)

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

using namespace cv;
using namespace std;

#ifdef CUDA_VAR
// cuda.cu icindeki fonksiyonlar
bool cudaVarMi();
void cudaKontrastGerme(const unsigned char* giris, unsigned char* cikis, int n);
void cudaHistogramEsitle(const unsigned char* giris, unsigned char* cikis, int n);
void cudaOrtalama3x3(const unsigned char* giris, unsigned char* cikis, int w, int h);
void cudaMedyan5x5(const unsigned char* giris, unsigned char* cikis, int w, int h);
#endif

// ---------------------------------------------------------------- yardimci fonksiyonlar

// satirlari thread'lere boler. her thread kendi satir araligini isler: is(threadNo, basSatir, sonSatir)
void paralelCalistir(int satirSayisi, int threadSayisi, function<void(int, int, int)> is) {
    if (threadSayisi <= 1) {
        is(0, 0, satirSayisi);
        return;
    }
    vector<thread> th;
    int parca = (satirSayisi + threadSayisi - 1) / threadSayisi;
    for (int t = 0; t < threadSayisi; t++) {
        int bas = t * parca;
        int son = min(satirSayisi, bas + parca);
        if (bas >= son) break;
        th.push_back(thread(is, t, bas, son));
    }
    for (auto& x : th) x.join();
}

double sureOlc(function<void()> f) {
    auto t0 = chrono::high_resolution_clock::now();
    f();
    auto t1 = chrono::high_resolution_clock::now();
    return chrono::duration<double, milli>(t1 - t0).count();
}

// iki resim arasinda farkli olan piksel sayisi (sadece kontrol icin)
int farkliPiksel(const Mat& a, const Mat& b) {
    Mat d;
    absdiff(a, b, d);
    return countNonZero(d);
}

double ortalamaFark(const Mat& a, const Mat& b) {
    Mat d;
    absdiff(a, b, d);
    return mean(d)[0];
}

uchar kirp(double v) { return (uchar)max(0.0, min(255.0, round(v))); }

// histogrami basit bir sutun grafigi olarak cizer
Mat histogramCiz(const int hist[256]) {
    int mx = *max_element(hist, hist + 256);
    Mat res(200, 512, CV_8UC3, Scalar(255, 255, 255));
    for (int i = 0; i < 256; i++) {
        int h = mx > 0 ? (int)(190.0 * hist[i] / mx) : 0;
        rectangle(res, Point(2 * i, 199 - h), Point(2 * i + 1, 199), Scalar(80, 80, 80), FILLED);
    }
    return res;
}

// ---------------------------------------------------------------- 1) kontrast germe

Mat kontrastGerme(const Mat& img, int threadSayisi = 1) {
    vector<int> mnler(max(1, threadSayisi), 255), mxler(max(1, threadSayisi), 0);
    // her thread kendi parcasinin min ve max degerini bulur
    paralelCalistir(img.rows, threadSayisi, [&](int t, int bas, int son) {
        int mn = 255, mx = 0;  // yerel degiskende tutuluyor, her pikselde ortak diziye yazmak yavas
        for (int y = bas; y < son; y++)
            for (int x = 0; x < img.cols; x++) {
                int v = img.at<uchar>(y, x);
                mn = min(mn, v);
                mx = max(mx, v);
            }
        mnler[t] = mn;
        mxler[t] = mx;
    });
    int mn = *min_element(mnler.begin(), mnler.end());
    int mx = *max_element(mxler.begin(), mxler.end());
    if (mx == mn) return img.clone();

    uchar tablo[256];
    for (int v = 0; v < 256; v++) tablo[v] = kirp((v - mn) * 255.0 / (mx - mn));

    Mat out(img.size(), CV_8UC1);
    paralelCalistir(img.rows, threadSayisi, [&](int, int bas, int son) {
        for (int y = bas; y < son; y++)
            for (int x = 0; x < img.cols; x++) out.at<uchar>(y, x) = tablo[img.at<uchar>(y, x)];
    });
    return out;
}

void madde1(const Mat& img, const string& ad) {
    int mn = 255, mx = 0;
    for (int y = 0; y < img.rows; y++)
        for (int x = 0; x < img.cols; x++) {
            mn = min(mn, (int)img.at<uchar>(y, x));
            mx = max(mx, (int)img.at<uchar>(y, x));
        }
    Mat sonuc = kontrastGerme(img);
    Mat cvSonuc;
    normalize(img, cvSonuc, 0, 255, NORM_MINMAX);  // sadece kontrol icin
    cout << "[1] " << ad << ": min=" << mn << " max=" << mx
         << " | normalize ile farkli piksel: " << farkliPiksel(sonuc, cvSonuc) << endl;
    imwrite("sonuclar/m1_" + ad + "_germe.png", sonuc);
}

// ---------------------------------------------------------------- 2) histogram esitleme

void histogramHesapla(const Mat& img, int hist[256], int threadSayisi = 1) {
    int n = max(1, threadSayisi);
    vector<vector<int>> yerel(n, vector<int>(256, 0));  // her thread'in kendi histogrami
    paralelCalistir(img.rows, threadSayisi, [&](int t, int bas, int son) {
        for (int y = bas; y < son; y++)
            for (int x = 0; x < img.cols; x++) yerel[t][img.at<uchar>(y, x)]++;
    });
    for (int i = 0; i < 256; i++) {
        hist[i] = 0;
        for (int t = 0; t < n; t++) hist[i] += yerel[t][i];
    }
}

Mat histogramEsitle(const Mat& img, int threadSayisi = 1) {
    int hist[256];
    histogramHesapla(img, hist, threadSayisi);

    long long cdf[256];
    cdf[0] = hist[0];
    for (int i = 1; i < 256; i++) cdf[i] = cdf[i - 1] + hist[i];

    long long cdfMin = 0;
    for (int i = 0; i < 256; i++)
        if (cdf[i] > 0) {
            cdfMin = cdf[i];
            break;
        }
    long long N = (long long)img.rows * img.cols;
    if (N == cdfMin) return img.clone();

    uchar tablo[256];
    for (int i = 0; i < 256; i++) tablo[i] = kirp((double)(cdf[i] - cdfMin) / (N - cdfMin) * 255.0);

    Mat out(img.size(), CV_8UC1);
    paralelCalistir(img.rows, threadSayisi, [&](int, int bas, int son) {
        for (int y = bas; y < son; y++)
            for (int x = 0; x < img.cols; x++) out.at<uchar>(y, x) = tablo[img.at<uchar>(y, x)];
    });
    return out;
}

void madde2(const Mat& img, const string& ad) {
    Mat sonuc = histogramEsitle(img);
    Mat cvSonuc;
    equalizeHist(img, cvSonuc);  // sadece kontrol icin
    cout << "[2] " << ad << ": equalizeHist ile farkli piksel: " << farkliPiksel(sonuc, cvSonuc) << endl;

    int h1[256], h2[256];
    histogramHesapla(img, h1);
    histogramHesapla(sonuc, h2);
    imwrite("sonuclar/m2_" + ad + "_esitlenmis.png", sonuc);
    imwrite("sonuclar/m2_" + ad + "_histogram_once.png", histogramCiz(h1));
    imwrite("sonuclar/m2_" + ad + "_histogram_sonra.png", histogramCiz(h2));
}

// ---------------------------------------------------------------- 3) CLAHE

// resim tx * ty parcaya bolunur, her parcanin histogrami kirpilip esitlenir,
// sonra pikseller komsu 4 parcanin tablolari arasinda bilinear interpolasyon ile bulunur
Mat claheKendi(const Mat& img, double clipLimit, int tx, int ty, int threadSayisi = 1) {
    int tw = (img.cols + tx - 1) / tx;
    int th = (img.rows + ty - 1) / ty;
    vector<vector<uchar>> tablo(tx * ty, vector<uchar>(256));

    for (int j = 0; j < ty; j++)
        for (int i = 0; i < tx; i++) {
            int x0 = i * tw, x1 = min(img.cols, x0 + tw);
            int y0 = j * th, y1 = min(img.rows, y0 + th);
            int alan = (x1 - x0) * (y1 - y0);
            int hist[256] = {0};
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++) hist[img.at<uchar>(y, x)]++;

            // kirpma: limitin ustundeki kisim kesilir ve tum degerlere esit dagitilir
            int limit = max(1, (int)(clipLimit * alan / 256));
            int fazla = 0;
            for (int k = 0; k < 256; k++)
                if (hist[k] > limit) {
                    fazla += hist[k] - limit;
                    hist[k] = limit;
                }
            int ek = fazla / 256, kalan = fazla % 256;
            for (int k = 0; k < 256; k++) hist[k] += ek;
            for (int k = 0; k < kalan; k++) hist[k * 256 / kalan]++;

            int toplam = 0;
            for (int k = 0; k < 256; k++) {
                toplam += hist[k];
                tablo[j * tx + i][k] = kirp(toplam * 255.0 / alan);
            }
        }

    Mat out(img.size(), CV_8UC1);
    paralelCalistir(img.rows, threadSayisi, [&](int, int bas, int son) {
        for (int y = bas; y < son; y++) {
            double fy = (y + 0.5) / th - 0.5;
            int j0 = (int)floor(fy);
            double ay = fy - j0;
            int j1 = min(ty - 1, j0 + 1);
            j0 = max(0, j0);
            for (int x = 0; x < img.cols; x++) {
                double fx = (x + 0.5) / tw - 0.5;
                int i0 = (int)floor(fx);
                double ax = fx - i0;
                int i1 = min(tx - 1, i0 + 1);
                i0 = max(0, i0);
                int v = img.at<uchar>(y, x);
                double ust = tablo[j0 * tx + i0][v] * (1 - ax) + tablo[j0 * tx + i1][v] * ax;
                double alt = tablo[j1 * tx + i0][v] * (1 - ax) + tablo[j1 * tx + i1][v] * ax;
                out.at<uchar>(y, x) = kirp(ust * (1 - ay) + alt * ay);
            }
        }
    });
    return out;
}

void madde3(const Mat& img, const string& ad) {
    Ptr<CLAHE> clahe = createCLAHE(2.0, Size(8, 8));
    Mat cvSonuc;
    clahe->apply(img, cvSonuc);
    Mat sonuc = claheKendi(img, 2.0, 8, 8);
    cout << "[3] " << ad << ": OpenCV CLAHE ile ortalama fark: " << ortalamaFark(sonuc, cvSonuc) << " gri seviye" << endl;
    imwrite("sonuclar/m3_" + ad + "_clahe_opencv.png", cvSonuc);
    imwrite("sonuclar/m3_" + ad + "_clahe_kendi.png", sonuc);
}

// ---------------------------------------------------------------- 4) ortalama filtre

Mat gaussGurultu(const Mat& img, double sigma) {
    mt19937 gen(42);
    normal_distribution<double> dagilim(0, sigma);
    Mat out = img.clone();
    for (int y = 0; y < img.rows; y++)
        for (int x = 0; x < img.cols; x++) out.at<uchar>(y, x) = kirp(img.at<uchar>(y, x) + dagilim(gen));
    return out;
}

// konvolusyon: cekirdek resim uzerinde gezdirilir, kenarlarda en yakin piksel kullanilir
Mat konvolusyon(const Mat& img, const Mat& kernel, int threadSayisi = 1) {
    int kh = kernel.rows, kw = kernel.cols;
    Mat out(img.size(), CV_8UC1);
    paralelCalistir(img.rows, threadSayisi, [&](int, int bas, int son) {
        for (int y = bas; y < son; y++)
            for (int x = 0; x < img.cols; x++) {
                double t = 0;
                for (int i = 0; i < kh; i++)
                    for (int j = 0; j < kw; j++) {
                        int yy = min(max(y + i - kh / 2, 0), img.rows - 1);
                        int xx = min(max(x + j - kw / 2, 0), img.cols - 1);
                        t += img.at<uchar>(yy, xx) * kernel.at<float>(kh - 1 - i, kw - 1 - j);
                    }
                out.at<uchar>(y, x) = kirp(t);
            }
    });
    return out;
}

Mat ortalamaFiltre3x3(const Mat& img, int threadSayisi = 1) {
    Mat kernel(3, 3, CV_32F, Scalar(1.0 / 9.0));
    return konvolusyon(img, kernel, threadSayisi);
}

void madde4(const Mat& img, const string& ad) {
    Mat gurultulu = gaussGurultu(img, 20);
    Mat sonuc = ortalamaFiltre3x3(gurultulu);
    Mat cvSonuc;
    blur(gurultulu, cvSonuc, Size(3, 3), Point(-1, -1), BORDER_REPLICATE);  // sadece kontrol icin
    cout << "[4] " << ad << ": PSNR gurultulu=" << PSNR(gurultulu, img) << " dB, 3x3 ortalama sonrasi=" << PSNR(sonuc, img)
         << " dB | blur ile farkli piksel: " << farkliPiksel(sonuc, cvSonuc) << endl;
    imwrite("sonuclar/m4_" + ad + "_gurultulu.png", gurultulu);
    imwrite("sonuclar/m4_" + ad + "_ortalama3x3.png", sonuc);
}

// ---------------------------------------------------------------- 5) medyan filtre

Mat tuzBiber(const Mat& img, double oran) {
    mt19937 gen(42);
    uniform_real_distribution<double> u(0, 1);
    Mat out = img.clone();
    for (int y = 0; y < img.rows; y++)
        for (int x = 0; x < img.cols; x++) {
            double r = u(gen);
            if (r < oran / 2)
                out.at<uchar>(y, x) = 0;
            else if (r < oran)
                out.at<uchar>(y, x) = 255;
        }
    return out;
}

Mat medyan5x5(const Mat& img, int threadSayisi = 1) {
    Mat out(img.size(), CV_8UC1);
    paralelCalistir(img.rows, threadSayisi, [&](int, int bas, int son) {
        uchar pencere[25];
        for (int y = bas; y < son; y++)
            for (int x = 0; x < img.cols; x++) {
                int n = 0;
                for (int i = -2; i <= 2; i++)
                    for (int j = -2; j <= 2; j++) {
                        int yy = min(max(y + i, 0), img.rows - 1);
                        int xx = min(max(x + j, 0), img.cols - 1);
                        pencere[n++] = img.at<uchar>(yy, xx);
                    }
                sort(pencere, pencere + 25);
                out.at<uchar>(y, x) = pencere[12];
            }
    });
    return out;
}

void madde5(const Mat& img, const string& ad) {
    Mat gurultulu = tuzBiber(img, 0.05);
    Mat cvSonuc;
    medianBlur(gurultulu, cvSonuc, 5);
    Mat sonuc = medyan5x5(gurultulu);
    cout << "[5] " << ad << ": PSNR gurultulu=" << PSNR(gurultulu, img) << " dB, medianBlur=" << PSNR(cvSonuc, img)
         << " dB, kendi medyan=" << PSNR(sonuc, img) << " dB | medianBlur ile farkli piksel: " << farkliPiksel(sonuc, cvSonuc)
         << endl;
    imwrite("sonuclar/m5_" + ad + "_tuzbiber.png", gurultulu);
    imwrite("sonuclar/m5_" + ad + "_medyan_opencv.png", cvSonuc);
    imwrite("sonuclar/m5_" + ad + "_medyan_kendi.png", sonuc);
}

// ---------------------------------------------------------------- haftalik: multithread ve CUDA

void haftalikMultithread(const Mat& kaynak) {
    Mat img;
    resize(kaynak, img, Size(3840, 2160));  // farki gormek icin buyuk resim (4K)
    cout << "\n[haftalik] multithread, resim " << img.cols << "x" << img.rows
         << ", donanim thread sayisi: " << thread::hardware_concurrency() << endl;

    Mat r1 = kontrastGerme(img), r2 = histogramEsitle(img), r3 = claheKendi(img, 2.0, 8, 8);
    Mat r4 = ortalamaFiltre3x3(img), r5 = medyan5x5(img);

    for (int n : {1, 2, 4, 8}) {
        Mat a, b, c, d, e;
        double t1 = sureOlc([&] { a = kontrastGerme(img, n); });
        double t2 = sureOlc([&] { b = histogramEsitle(img, n); });
        double t3 = sureOlc([&] { c = claheKendi(img, 2.0, 8, 8, n); });
        double t4 = sureOlc([&] { d = ortalamaFiltre3x3(img, n); });
        double t5 = sureOlc([&] { e = medyan5x5(img, n); });
        bool ayni = farkliPiksel(a, r1) == 0 && farkliPiksel(b, r2) == 0 && farkliPiksel(c, r3) == 0 &&
                    farkliPiksel(d, r4) == 0 && farkliPiksel(e, r5) == 0;
        printf("  %d thread: germe %.1f ms | esitleme %.1f ms | clahe %.1f ms | ortalama %.1f ms | medyan %.1f ms | tek thread ile ayni: %s\n",
               n, t1, t2, t3, t4, t5, ayni ? "evet" : "HAYIR");
    }
}

void haftalikCuda(const Mat& img) {
#ifdef CUDA_VAR
    if (!cudaVarMi()) {
        cout << "\n[haftalik] CUDA: GPU bulunamadi, atlandi." << endl;
        return;
    }
    Mat src = img.clone();  // surekli bellek
    Mat a(src.size(), CV_8UC1), b(src.size(), CV_8UC1), c(src.size(), CV_8UC1), d(src.size(), CV_8UC1);
    int n = src.rows * src.cols;
    double t1 = sureOlc([&] { cudaKontrastGerme(src.data, a.data, n); });
    double t2 = sureOlc([&] { cudaHistogramEsitle(src.data, b.data, n); });
    double t3 = sureOlc([&] { cudaOrtalama3x3(src.data, c.data, src.cols, src.rows); });
    double t4 = sureOlc([&] { cudaMedyan5x5(src.data, d.data, src.cols, src.rows); });
    cout << "\n[haftalik] CUDA (" << src.cols << "x" << src.rows << ")" << endl;
    printf("  germe %.1f ms, CPU ile farkli piksel %d\n", t1, farkliPiksel(a, kontrastGerme(src)));
    printf("  esitleme %.1f ms, CPU ile farkli piksel %d\n", t2, farkliPiksel(b, histogramEsitle(src)));
    printf("  ortalama 3x3 %.1f ms, CPU ile farkli piksel %d\n", t3, farkliPiksel(c, ortalamaFiltre3x3(src)));
    printf("  medyan 5x5 %.1f ms, CPU ile farkli piksel %d\n", t4, farkliPiksel(d, medyan5x5(src)));
#else
    (void)img;
    cout << "\n[haftalik] CUDA: -DCUDA_VAR ile derlenmedi." << endl;
#endif
}

int main() {
    filesystem::create_directories("sonuclar");

    // dusuk kontrastli resimler tek kanalli (gri) olarak aciliyor
    Mat sis = imread("fog_road.jpg", IMREAD_GRAYSCALE);
    Mat dag = imread("mountains_gray.jpg", IMREAD_GRAYSCALE);
    if (sis.empty() || dag.empty()) {
        cout << "resimler bulunamadi (fog_road.jpg, mountains_gray.jpg)" << endl;
        return 1;
    }

    madde1(sis, "fog_road");
    madde1(dag, "mountains");
    madde2(sis, "fog_road");
    madde2(dag, "mountains");
    madde3(sis, "fog_road");
    madde4(dag, "mountains");
    madde5(sis, "fog_road");

    haftalikMultithread(dag);
    haftalikCuda(dag);
    return 0;
}
