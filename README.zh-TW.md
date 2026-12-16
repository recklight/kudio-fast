# kudio-fast

[English](https://github.com/recklight/kudio-fast/blob/master/README.md) | **繁體中文**

[![PyPI](https://img.shields.io/pypi/v/kudio-fast.svg)](https://pypi.org/project/kudio-fast/)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/recklight/kudio-fast/blob/master/LICENSE)
[![kudio](https://img.shields.io/pypi/v/kudio.svg?label=kudio)](https://pypi.org/project/kudio/)

[kudio](https://pypi.org/project/kudio/) 語音增強的迴圈，編譯版。kudio 的雜訊追蹤器和
decision-directed 增益規則都是遞迴的：每一幀要用到前一幀的結果，numpy 沒辦法一次算完整張頻譜圖，
所以 kudio 是用 Python 一幀一幀跑。這個套件把這些迴圈改用 Rust 跑，kudio 詞錯誤率和字錯誤率用的編輯
距離也是，那張表的每一格都要用到左邊那一格。`min_cllr` 的區塊合併也在這裡：一個區塊併進前一個之後，
可能還要再往前併。`f0` 的搜尋也是：一個音高在這一幀有多可能，要看前一幀的每一個音高。

不用呼叫任何東西。裝在 kudio 5.2 以上的旁邊，kudio 就會用它；移除它，或設 `KUDIO_FAST=off`，
kudio 就回到自己的 Python。結果就是 kudio 自己的。錯誤次數、`min_cllr` 和 `f0` 相同；增強的離線路徑
除了 MMSE-STSA 都逐位元相同，其餘每個樣本最多差一個 float32 ulp（見「結果相同」）。前提是 numpy 的
exp、log10、power 和 scipy 的 E1 都用 C 函式庫，這份文件所有的數字都是在一台這樣的電腦上量的：
Windows 11 x64，沒有 AVX-512。換成 numpy 的 AVX-512 版本，或 scipy 1.13 和 1.10 的 Windows wheel，
最多會再有三條路徑變成後一種。

## 安裝

```bash
pip install kudio-fast
```

裝在 kudio 旁邊。kudio 從 5.2 起會找它；kudio 5.0 不會找它，裝了也照樣用自己的 Python。Windows x64、
Linux x86_64 和 aarch64（manylinux）有 wheel，每個平台一個，CPython 3.9 以後都能用，free-threaded 的除外；
在這些平台上 `pip install "kudio[fast]"` 可以一次裝兩個。依賴只有 numpy；它會去看裝的 scipy 用哪個 Euler
常數，scipy 由 kudio 帶進來。

在其他平台，`pip install kudio-fast` 會從原始碼建置，需要 Rust；`pip install "kudio[fast]"` 只裝 kudio，
不會報錯，kudio 用自己的 Python 跑。Mac 就是這樣：沒有 macOS 的 wheel，0.2 也沒有在 macOS 上測過。有些環境
也沒有 wheel，但 `kudio[fast]` 分不出來，一樣會建置這個套件：x86_64 或 aarch64 上的 musl Linux，例如
Alpine；64 位元 Windows 或 Linux 上的 32 位元 Python；free-threaded 的 CPython 3.14。free-threaded 的 3.13
有 Rust 也建置不起來：這裡用的 PyO3 0.29 只收 3.14 以後的 free-threaded。

## 哪些在這裡跑

| kudio | 改由 Rust 跑的部分 |
|---|---|
| `estimate_noise_psd`，以及 `spectral_enhance` 和 `compare_enhancers` 裡的雜訊估計 | `mcra`、`minimum`、`initial` 三個追蹤器的逐幀更新 |
| `spectral_enhance` 的 `wiener`、`mmse_stsa`、`logmmse`、`omlsa` | decision-directed 迴圈連同增益規則 |
| `spectral_enhance` 的 `specsub`、`multiband` | 增益 |
| `StreamEnhancer` | 每一幀：加窗、FFT、追蹤器、增益、反 FFT、overlap-add |
| `trad_enhance` | 逐幀迴圈 |
| `wer`、`cer`、`word_errors`、`char_errors` | 編輯距離的表 |
| `min_cllr` | 區塊合併 |
| `f0` | 在各幀之間找最可能走法的搜尋 |

其餘都留在 kudio：所有輸入檢查和拒絕，有沒有這個套件都一樣；STFT 和它的反轉換；`quantile` 估計器；
spectral gate 的遮罩；錯誤率的斷詞和計數，以及有一邊只剩一個詞或字要對齊的，這時 Python 一樣快；
`min_cllr` 的排序、同分的分組和成本；`f0` 每一幀裡各個音高有多可能。設定給的是 numpy 純量時
（`alpha=np.float32(0.9)`），用到它的那個迴圈也留在 Python，因為這時 numpy 有些步驟會換成另一種精度，
而這些迴圈只照 numpy 對 Python 數字的規則走。

編譯的迴圈內部出錯（Rust panic）時，Python 這邊收到的是 `PanicException`。它繼承 `BaseException`，不是
`Exception` 的子類，`except Exception` 接不到。

在這裡跑每一幀的 `StreamEnhancer`，和沒裝這個套件時一樣可以 `copy.deepcopy`、可以 pickle，串流做到一
半也行。副本是照原本的設定重建一個 core，再交給它追蹤器和增益規則學到的東西，以及 overlap-add 裡還沒
輸出的部分，所以在同一台機器上，接下去的輸出和原本的逐位元相同。FFT 會依 CPU 選用不同的程式，換一台
機器，捨入可能不一樣。存下來的狀態帶一個版本號，讀到不認得的版本，kudio-fast 會拒絕，不會用猜的。這
樣 pickle 的串流，讀回來的地方也要裝 kudio-fast。

## 結果相同

這一節的數字都來自同一台機器：Intel Core i5-13600K、Windows 11（x64，沒有 AVX-512），配三組套件：
Python 3.13.9 加 numpy 2.5.5、scipy 1.18.1；Python 3.9.13 加 numpy 2.0.2、scipy 1.13.1；Python 3.9.13
加 numpy 1.24.4、scipy 1.10.1。只在其中幾組成立的數字會寫明是哪幾組。Linux、macOS 和有 AVX-512 的處理器
都還沒有量過。

編輯距離從頭到尾都是整數，測試要求它和 kudio 自己的兩種填表法都相等。`min_cllr` 的區塊也是整數，
測試要求和 kudio 的相等，算出來的值逐位元相同。`f0` 的搜尋是 float64 的加法和比大小，順序照 numpy，
測試要求音高、有聲無聲的判斷和機率都逐位元相同。這一節接下來講的是增強。

每個迴圈都照它所代替的 kudio 程式做同樣的運算，順序和精度都相同：numpy 用 float32 算的地方就用
float32（`spectral_enhance` 交給 `specsub` 和 `multiband` 的 power 是 float32），頻帶加總照 numpy
的 pairwise 加法，numpy 每次只加一個 8192 個元素的 buffer 時也照做（2.0 和 1.24 是這樣，頻帶比這寬
時才有差），E1 用和 scipy 一樣的演算法，Euler 常數則跟著裝的 scipy 走（scipy 1.15 以後用最
接近真值的那個 double，之前的版本低一個 ulp）。有兩處做法不同：

- `mmse_stsa` 要用乘上 exp(-x) 的 I0 和 I1，在 Ephraim 和 Malah 式 (7) 的 v/2 取值。scipy 的 `ive`
  走 AMOS；這個套件在 20 以內用冪級數，20 以上用漸近級數。在測試用的網格上每 20 點取一點，和算到 60 位
  的值比，這裡的在 9 ulp 以內；scipy 的在 5 以內，但 I1 在 1 以下最多差到 27 ulp。整份網格上兩者最多差
  13 ulp，I1 在 1 以下差 31；增益連同 decision-directed 的回饋，在測試用的頻譜圖上最多差 14 ulp：
  float32 在三版 scipy 都是 13，float64 在 scipy 1.18.1 和 1.13.1 是 12、在 1.10.1 是 14。NaN、無限
  大，以及 AMOS 不收的 1073741823.5 以上的 x，這裡都回 NaN，scipy 從 1.13 起也一樣；scipy 1.10.1 還收
  到 2^30。照步驟移植 AMOS 的複數運算不划算；在迴圈裡回頭呼叫 scipy 的 `ive` 雖然會得到它的結果，但
  也付它的代價。Python 版 MMSE-STSA 串流每幀呼叫它兩次，I0、I1 各一次，各 257 個 bin，單獨計時這兩次
  呼叫每幀就要 42.9 µs（三次的中位數；Python 3.13.9、numpy 2.5.5、scipy 1.18.1）。這已經是速度表裡裝
  了這個套件時一整幀 14.2 µs（1250 幀共 17.7 ms）的 3 倍，從 Rust 呼叫只會更多，所以改用 scipy 的
  `ive`，串流最多只能比 Python 快 2.2 倍（Python 一幀 95.1 µs，1250 幀共 118.9 ms），不是 6.7 倍；這
  個上限是從這幾個數字算出來的，不是量的。
- `StreamEnhancer` 和 `trad_enhance` 用 [realfft](https://crates.io/crates/realfft) 的 FFT，不是
  numpy 的 pocketfft，所以 float64 的結果在最後幾位不同。

kernel 的 exp、log10 和 power 用 C 函式庫的，scipy 的 E1 也是。沒有 AVX-512 的處理器上 numpy 也用 C
函式庫的；有 AVX-512 時 numpy 有自己的版本，最後一位可能和 C 函式庫不同，這時 `logmmse`、`omlsa` 和
`multiband` 也就不會逐位元相同。測試會先檢查是哪一種：numpy 這三個和 C 函式庫一致時，這些路徑必須逐
位元相同；不一致時，增益允許 64 ulp，輸出則照下面的界限。64 是在模擬的結果上留了餘裕，不是量到的：
在 kudio 自己的程式裡把 numpy 的 exp 和 log10 隨機錯最後一位，log-MMSE 的增益最多差 20 ulp、OM-LSA
差 15。scipy 的 E1 也一樣：Windows 上的 scipy 1.18.1 和 kernel 逐位元相同，但 scipy 1.13.1 和 1.10.1
的 Windows wheel 算 exp(-x) 用的 exp，在 x 大於 1 時約每七個 x 有一個和 C 函式庫差一個 ulp，所以 E1
最多差 2 ulp；在測試用的頻譜圖上，log-MMSE 的增益最多差 4 ulp、OM-LSA 差 8。下表在 numpy 2.0.2、
scipy 1.13.1 重跑時，log-MMSE 和 OM-LSA 每個案例的 float32 輸出仍然逐位元相同。

`tools/compare_with_kudio.py` 把增強的每個呼叫在同一份輸入上兩種方式各跑一次：
8 到 192 kHz 的七種取樣率；
類語音片段、白雜訊、數位靜音、1e-30 的雜訊、削峰的雜訊和單一個 click，float32 或 float64；八種音框
配置，從 64 點的 boxcar 到 2048 點的 Blackman，其中有奇數的 511 和 400/160；串流的區塊從 1 到 3000
個樣本；以及 0 到 4097 個樣本的 16 種長度。seed 5 在 Python 3.13.9、numpy 2.5.5、scipy 1.18.1 的結果：

| 呼叫 | 案例 | 沒有逐位元相同 | 最大差異 |
|---|---|---|---|
| `spectral_enhance` 的 `specsub`、`multiband`、`wiener`、`logmmse`、`omlsa`、`spectral_gate`，各配四種估計器 | 各 488 | 0 | |
| `spectral_enhance` 的 `mmse_stsa` | 488 | 13，都是 click | 峰值的 2.4e-16 |
| `StreamEnhancer`，四種規則各配三種追蹤器 | 各 370 | 66 或 67 | 一個 float32 ulp，或峰值的 3.3e-16 |
| `trad_enhance` | 58 | 7，都是 click | 峰值的 1.4e-16 |

輸出是 float32，大部分最後幾位的差異都被捨入蓋掉了。看得到的差異只有兩種。一種是某個樣本落到相鄰的
float32 值：差那個樣本的一個 ulp，最大是峰值的 9.9e-11，出現在一個低 57 dB 的樣本。另一種是在 FFT
捨入雜訊裡、低於峰值 1e-15 的樣本，最多移動峰值的 3.3e-16；這出現在 click 附近，以及 2048 點
Blackman 窗的兩端，那個窗從零開始。所有拒絕的型別和訊息都相同。測試要求這些路徑的每個輸出樣本和
kudio 的差在一個 float32 ulp 以內，是捨入雜訊的樣本則在片段峰值的 2e-15 以內；上面峰值的 9.9e-11
是那個安靜樣本的一個 ulp，不是界限，大聲的樣本一個 ulp 就比這大。

## 速度

`tools/bench.py`：十秒的諧波人聲加白雜訊、SNR 5 dB，暖身一次後跑五次取最快，機器是 Intel Core
i5-13600K、Windows 11、Python 3.13.9、numpy 2.5.5、scipy 1.18.1。每個數字是腳本跑三次的中間那次。只
有 kudio 5.2 以上會用這個套件，所以第二欄要配 5.2 以上。

| 呼叫 | 只有 kudio | 加上 kudio-fast | |
|---|---:|---:|---:|
| `spectral_enhance` logmmse（預設） | 53.7 ms | 24.5 ms | 2.2x |
| `spectral_enhance` omlsa | 70.8 ms | 33.4 ms | 2.1x |
| `spectral_enhance` mmse_stsa | 100.3 ms | 23.1 ms | 4.3x |
| `spectral_enhance` wiener | 33.6 ms | 14.8 ms | 2.3x |
| `spectral_enhance` specsub | 27.1 ms | 12.7 ms | 2.1x |
| `spectral_enhance` multiband | 24.5 ms | 11.7 ms | 2.1x |
| `spectral_enhance` logmmse 配 `minimum` | 75.4 ms | 29.4 ms | 2.6x |
| `spectral_enhance` logmmse，48 kHz | 163.2 ms | 72.6 ms | 2.2x |
| `estimate_noise_psd` mcra | 6.7 ms | 1.4 ms | 4.8x |
| `estimate_noise_psd` minimum | 16.1 ms | 2.8 ms | 5.8x |
| `compare_enhancers`，全部七種方法 | 589.4 ms | 364.8 ms | 1.6x |
| `StreamEnhancer` logmmse，10 ms 區塊 | 79.9 ms | 25.9 ms | 3.1x |
| `StreamEnhancer` logmmse，48 kHz、10 ms 區塊 | 222.1 ms | 59.8 ms | 3.7x |
| `StreamEnhancer` mmse_stsa，100 ms 區塊 | 118.9 ms | 17.7 ms | 6.7x |
| `trad_enhance` | 46.8 ms | 7.4 ms | 6.3x |

`spectral_enhance` 剩下的時間大多是 STFT，兩邊都是 numpy 的 FFT；log-MMSE 和 OM-LSA 還有指數積分：每
個 bin 最多一百步、每步兩個相依的除法，而且要照 scipy 的算法才會得到 scipy 的結果。這裡讓四個 bin 並
排一起算；一次只算一個 bin 時，log-MMSE 大約只到 1.5x。在 16 kHz、預設 512/128 音框下，
`StreamEnhancer` 用 log-MMSE、10 ms 區塊，每幀這裡約 21 µs，Python 約 64 µs，每 8 ms 才來一幀。

錯誤率是另一種量法，機器和套件版本相同：kudio 5.0.1 的 Python 和 kudio 5.2 加這個套件在同一個行程裡輪流
跑，各十五次，行程綁在一顆大核，平常的桌面程式都開著。數字是這樣量三次的中間那次。大約 15% 的詞是錯的；
短句取自十個單字母的詞，長句取自一千個詞。

| 呼叫 | Python | 加上 kudio-fast | |
|---|---:|---:|---:|
| `wer`，2,000 對、每句 12 個詞 | 8.0 ms | 4.1 ms | 2.0x |
| `cer`，同一批 | 8.3 ms | 4.4 ms | 1.9x |
| `word_errors`，同一批，一對呼叫一次 | 8.5 ms | 6.3 ms | 1.4x |
| `wer`，100 對、每句 300 個詞 | 108.4 ms | 9.7 ms | 11.1x |
| `cer`，同一批 | 606.7 ms | 69.9 ms | 8.6x |

短句剩下的時間是填表以外的事，這些留在 Python。每次呼叫還要檢查輸入、找一次這個套件，所以整批交給 `wer`
比一對呼叫一次省得多。

`min_cllr` 和 `f0` 用同樣的量法，單執行緒，數字是量五次的中間那次。分數是常態分布，長的名單一個目標
配十個非目標，短的一個配九個；人聲是 140 Hz 的十三個諧波，有起伏、有停頓，16 kHz，分乾淨的和
加白雜訊到 SNR 5 dB 的。

| 呼叫 | Python | 加上 kudio-fast | |
|---|---:|---:|---:|
| `min_cllr`，55,000 筆試驗 | 11.4 ms | 4.4 ms | 2.6x |
| `min_cllr`，1,000 筆試驗 | 0.176 ms | 0.056 ms | 3.1x |
| `f0`，10 秒，乾淨 | 99.8 ms | 61.9 ms | 1.6x |
| `f0`，60 秒，乾淨 | 533.8 ms | 308.7 ms | 1.7x |
| `f0`，10 秒，SNR 5 dB | 140.6 ms | 108.3 ms | 1.3x |

有雜訊時 `f0` 的倍數比較小。搜尋的時間和乾淨時差不多，可是每一幀裡各個音高有多可能，這一步留在 numpy，
那一幀的差值函數波谷越多就算得越久。在 Python 版裡，這一步乾淨時大約佔三分之一，加了雜訊超過一半。

## 關掉它

```python
import kudio

kudio.use_fast("off")      # kudio 自己的 Python，和沒裝這個套件一樣
kudio.use_fast("require")  # 寧可停下來，也不讓這些迴圈改用 Python 跑
kudio.use_fast("auto")     # 預設：能用就在這裡跑，不能用就用 Python
```

環境變數 `KUDIO_FAST` 設 `off`（或 `0`）、`auto`、`require`，整個執行都照這個，設其他值會報錯；程式裡
的 `use_fast()` 優先。`spectral_enhance`、`estimate_noise_psd`、`trad_enhance`、錯誤率的四個函式、
`min_cllr` 和 `f0` 每次呼叫都會看一次；`StreamEnhancer` 只在建立和 `reset()` 時看，它的 `backend` 說它
跑的是哪一邊；kudio 自己開的 worker 行程也會拿到這個設定。`require` 只管「哪些在這裡跑」那張表裡的
迴圈。`kudio.fast_info()` 回傳現在的模式、能不能用這個套件、它的版本，不能用時再加原因：
`'not installed'`、`'no compiled module'`、`'does not import'` 或 `'other interface'`。
`kudio --version` 的第二行印的是同樣的事。

裝了卻匯入不了，或介面版本是裝的 kudio 不認得的 kudio-fast，kudio 不會用它，會在自己的 log 留一則警告。
沒有編譯迴圈的版本，也就是這個套件只有 Python、沒有 `_kernels`，kudio 也不用，但不留警告：它的
`import kudio_fast` 會丟名稱是 `kudio_fast._kernels` 的 `ModuleNotFoundError`，WHEEL 檔也寫明是純
Python 的 wheel。這個版本是給沒有自己 wheel 的平台用的，還沒放上 PyPI。

kudio-fast 只在次版本變動、而且已經有的東西非改不可時，才改介面版本。所以 kudio 的 `[fast]` 只裝其中一個
系列，kudio 5.2 裝的是 0.2.x。

## 測試

```bash
pip install maturin
maturin develop --release
pip install pytest scipy kudio
pytest
```

`tests/test_kernels.py` 拿每個迴圈和 kudio 自己的 Python 元件比，也就是追蹤器類別、增益函式、編輯距離
的兩種填表法、`min_cllr` 的區塊合併和 `f0` 的搜尋，kudio 5.0 以上都能跑。`tests/test_with_kudio.py`
把 kudio 的公開呼叫在 `KUDIO_FAST=0` 下和不設時各跑一次，包括拒絕的情況，要會找 kudio-fast 的
kudio 5.2 以上；kudio 比較舊時就跳過。設 `KUDIO_REQUIRE_HOOK=1` 時改成失敗，免得一次本來要測到它的執行
只靠跳過就通過。它也把這個套件去掉 `_kernels` 裝進一個自己的資料夾，看 kudio 怎麼處理：純
Python 的 wheel 不出聲，掉了編譯模組的平台 wheel 警告一次。
`tests/test_without_kernels.py` 檢查沒有 `_kernels` 時 `import kudio_fast` 丟的是 kudio 認的那個錯誤；
`tests/test_pickle.py` 在串流做到一半時複製和 pickle 一個 `StreamCore`，之後的輸出要逐位元相同，也檢查
對不上的狀態用什麼錯誤拒絕。這兩個都不需要 kudio。餵 NaN 和無限大的測試在子程序裡跑，有時間上限，迴圈
停不下來時是測試失敗，不會讓整個測試卡住。跑完時 `tests/conftest.py` 會印一張表：經過 `ulps`、
`same_or_near`、`multiband_near` 比較的 kernel 測試，各自和 kudio 最多差多少，以及這台機器用的是逐位元
還是較寬的界限；它不影響哪些測試通過。`cargo test` 檢查一次算四個 E1 和一次算一個的結果相同，以及
`ive` 和 MMSE-STSA 遇到 NaN 會回來。

## 從原始碼建置

需要 Rust 1.87 以上和 [maturin](https://www.maturin.rs/)：

```bash
maturin build --release
```

wheel 會放在 `target/wheels`。它是用 CPython 3.9 的 stable ABI 建的，所以一個 wheel 就能給 3.9 以後的
CPython 用，free-threaded 的除外。

## 授權

MIT，見 [LICENSE](https://github.com/recklight/kudio-fast/blob/master/LICENSE)。作者：RL。
