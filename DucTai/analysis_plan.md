# Analysis Plan – Nhiệm vụ 1 (RQ1/H1 và RQ4/H4)

| | |
|---|---|
| Phiên bản | 1.0 |
| Ngày đóng băng | ____/12/2026 |
| Commit | `________` (điền bằng `git log -1 --format=%h` ngay sau khi commit file này) |
| Người viết | Phạm Việt Hoàng |

Các mục đánh dấu ⚠️ là lựa chọn cần nhóm xác nhận **trước khi** commit. Sau khi commit, mọi thay đổi chỉ được ghi vào mục 12 (Nhật ký thay đổi).

---

## 1. Câu hỏi nghiên cứu và giả thuyết

### RQ1 (câu hỏi chính)
Trên các ngày thuộc đợt ô nhiễm đã xác nhận, dùng BART sai số vững thay BART Gauss thay đổi chất lượng khoảng dự báo một ngày tới bao nhiêu?

**H1.** Ở cùng quy tắc ACI và cùng γ, BART Student-t và BART hỗn hợp có mức thiếu phủ của khoảng 90% và điểm Winkler trung bình thấp hơn BART Gauss trên các ngày thuộc đợt xác nhận. Báo kèm độ rộng và số đợt độc lập. Đơn vị lấy mẫu lại là đợt (bootstrap theo đợt); ngoài đợt dùng bootstrap khối thời gian.

### RQ4
Khi chuyển mô hình đã khớp sang một trạm kiểm chứng ngoài không dùng khi huấn luyện, lớp ACI có duy trì độ phủ và chất lượng khoảng dự báo một ngày tới ổn định mà không cần huấn luyện lại cây BART?

**H4.** Trên trạm kiểm chứng ngoài, BART Student-t và BART hỗn hợp khi bật ACI có mức thiếu phủ của khoảng 90% gần ngưỡng danh định và điểm Winkler thấp hơn đáng kể so với mô hình tĩnh hoặc Gaussian BART + ACI.

### Ký hiệu
- M ∈ {T, X} là mô hình vững: T = Student-t BART, X = Mixture BART. G = Gaussian BART.
- `+ACI` là mô hình đã hiệu chỉnh bằng ACI (mục 4.3); `tĩnh` là cùng mô hình nhưng không có ACI.
- U(·) = 1 − PICP là mức thiếu phủ của khoảng 90%. W(·) là điểm Winkler trung bình với α = 0,1.
- Δ_U(M) = U(M+ACI) − U(G+ACI) và Δ_W(M) = W(M+ACI) − W(G+ACI), cùng γ, cùng tập ngày.

H1 dự đoán Δ_U(M) < 0 và Δ_W(M) < 0. Mọi kiểm định của H1 và H4 là **một phía** theo hướng giả thuyết.

---

## 2. Dữ liệu

### 2.1 File dùng chính thức

| Vai trò | File | Số dòng | Khoảng ngày | Target trống | SHA-256 (12 ký tự đầu) |
|---|---|---|---|---|---|
| Train/dev HN | `data/processed/hn_2161292_train_dev_fixed.csv` | 547 | 2024-02-03 → 2025-08-02 | 71 | `3e1a7133f52d` |
| Train/dev CMT8 | `data/processed/cmt8_3276359_train_dev.csv` | 377 | 2024-11-19 → 2025-11-30 | 57 | `d1f74bb53969` |
| Test HN | `data/processed/hn_2161292_test_frozen_fixed.csv` | 184 | 2025-08-03 → 2026-02-02 | 69 | `6124d1e9c1fc` |
| Test CMT8 | `data/processed/cmt8_3276359_test_frozen.csv` | 365 | 2025-12-01 → 2026-11-30 | 1 | `3dd53d9edb2a` |
| Golden (nhãn 2 người) | `data/golden_test_100.csv` | 100 | HN 2024-08-18 → 2025-07-29; CMT8 2024-12-01 → 2025-11-16 | – | `359227a4d44c` |

- Bản `_fixed` và bản không `_fixed` của HN chỉ khác nhau ở sai số làm tròn số thực (cỡ 1e-15). Dùng bản `_fixed` vì `data.py` đang trỏ tới nó.
- Các file `*_patched_labeled.csv` chứa nhãn `env_flag` sinh bằng **luật tự động** (không phải nhãn 2 người). Chỉ dùng cho phân tích phụ ở mục 8.2, không dùng cho H1.
- **Golden nằm trong giai đoạn train/dev, không nằm trong test.** Vì vậy chấm golden bắt buộc qua backtest rolling-origin (mục 4.2).

### 2.2 Nhãn golden
- Nhãn môi trường: cột **`final_episode_label`** (`trong_dot` / `ngoai_dot` / `chua_xac_dinh`), là kết quả phân xử của 2 người gán độc lập. Nhãn chất lượng đo: cột `final_quality_label`. Plan **không định nghĩa lại** nhãn; chỉ dùng nhãn đã phân xử.
- Phân bố: 20 ngày `trong_dot` (HN 17, CMT8 3), 67 ngày `ngoai_dot`, 13 ngày `chua_xac_dinh`. Cả 13 ngày `chua_xac_dinh` cũng có `final_quality_label = chua_xac_dinh`.
- Độ đồng thuận trước phân xử (Cohen's κ, tính trên 100 ngày): nhãn đợt ≈ 0,92; nhãn chất lượng = 1,00. CI của κ sẽ được báo trong bài.
- **Ngày `chua_xac_dinh`:** loại khỏi mọi phép chấm của H1 (cả trong đợt lẫn ngoài đợt). Số ngày bị loại được báo cáo.
- **Định nghĩa một đợt (đơn vị bootstrap):** các ngày `trong_dot` liền nhau theo lịch và cùng trạm tạo thành một đợt. Hai ngày `trong_dot` cách nhau ≥ 1 ngày không phải `trong_dot` là 2 đợt. Theo định nghĩa này có **17 đợt** (HN 14, CMT8 3), phần lớn chỉ dài 1 ngày.

### 2.3 Tiền xử lý (đã cài trong `data.py`)
- Chuẩn hóa `date` về ngày, bỏ múi giờ; kiểm tra không trùng ngày; reindex theo lịch liên tục (`freq="D"`).
- Các cột trễ và trượt trong file (`pm25_lag_*`, `pm25_roll_*_3d`) chỉ dùng dữ liệu đến ngày t để dự báo t+1.
- **Target thiếu:** vẫn sinh dự báo cho ngày đó; không chấm điểm; ACI **không cập nhật** α ở ngày đó.
- **Đặc trưng thiếu:** BART dùng được giá trị thiếu ở đặc trưng; với baseline không chấp nhận NaN, ngày đó bị bỏ khỏi dự báo của baseline và do đó khỏi tập chấm chung (mục 5.3).

### 2.4 Khai báo đã nhìn dữ liệu trước khi viết plan
- Đã làm EDA mô tả trên **train/dev** của cả 2 trạm (`EDA.ipynb`): phân phối target, QQ-plot, chuỗi thời gian, quan hệ mức–độ lệch chuẩn, phân bố nhãn golden.
- Đã làm EDA trên train/dev CMT8 trong bài tập môn TKMT (`Final.ipynb`), **gồm một phép so RMSE của dự báo điểm** (Ridge, Random Forest) có và không có `pm25_lag_7`. Phép so này là cơ sở để bỏ `pm25_lag_7`. Không có mô hình BART, không có khoảng dự báo, không có metric nào của H1/H4 được tính.
- **Chưa mở** dữ liệu test cho bất kỳ mục đích nào, kể cả vẽ hình.

---

## 3. Đặc trưng

| Nhóm | Cột | Dùng ở |
|---|---|---|
| PM2.5 hiện tại và trễ | `pm25_daily_mean`, `pm25_lag_1`, `pm25_lag_2`, `pm25_lag_3` | Cả 2 trạm |
| Động lực | `pm25_roll_mean_3d`, `pm25_roll_std_3d` | Cả 2 trạm |
| Tham chiếu mô hình | `pm25_cams_ref_mean` | Cả 2 trạm |
| Khí tượng | `temp_mean`, `rh_mean`, `rain_sum`, `wind_speed_mean`, `wind_sin`, `wind_cos` | Cả 2 trạm |
| Lịch | `month`, `day_of_week`, `day_of_year` | Cả 2 trạm |
| Lớp biên | `blh_mean`, `blh_min` | Chỉ CMT8 (file HN không có) |

- **Bỏ `pm25_lag_7`.** Lý do: PACF tại lag 7 không ý nghĩa nhất quán; bỏ cứu thêm 12 mẫu ở CMT8; RMSE dự báo điểm không xấu đi (mục 2.4). Thêm lại lag 7 là một ablation (mục 9).
- Không tạo thêm đặc trưng ngoài danh sách trên.
- **RQ1:** mỗi trạm fit riêng, dùng toàn bộ đặc trưng của trạm đó.
- **RQ4:** mô hình nguồn fit riêng, chỉ dùng **16 đặc trưng chung** (bỏ `blh_*`), để áp được sang trạm khác.
- Chuẩn hóa (nếu mô hình cần) chỉ fit trên phần train của từng fold. BART không cần chuẩn hóa.

---

## 4. Mô hình và hiệu chỉnh

### 4.1 Bốn biến thể BART

| Mô hình | Thư viện | Cấu hình cố định |
|---|---|---|
| Gaussian BART (G) | pymc-bart ⚠️ phiên bản | Likelihood Normal; σ ~ HalfNormal(sd(y_train)) |
| Student-t BART (T) | pymc-bart | Likelihood Student-t; ν ~ Gamma(2; 0,1); σ như G |
| Heteroscedastic BART (H) | stochtree ⚠️ phiên bản | `num_trees_variance` = 50 |
| Mixture BART (X) | pymc-bart + `pm.Mixture` | 2 thành phần cùng μ; σ₂ = κ·σ₁ với κ > 1 (ràng buộc thứ tự chống label switching); tỷ lệ thành phần rộng π ~ Beta(1; 9) |

- Số cây **m = 50** cho mọi BART. m = 200 là ablation.
- MCMC: 4 chuỗi, 1000 mẫu tune, 1000 mẫu giữ lại, seed = 42.
- **Hội tụ:** R-hat < 1,01 và ESS bulk > 400 cho mọi tham số vô hướng (σ, ν, π, κ). Không đạt thì nhân đôi số mẫu một lần; vẫn không đạt thì báo cáo kết quả kèm cờ "chưa hội tụ" và ghi vào mục 12.
- **Không tinh chỉnh siêu tham số BART.** Mọi cấu hình BART cố định như trên. Lý do: dev của HN (20% cuối) chồng lên giai đoạn golden, nên chọn cấu hình trên dev sẽ làm rò rỉ lựa chọn sang phép chấm H1.
- Khoảng dự báo của mô hình **tĩnh**: phân vị 5% và 95% của S = 1000 mẫu posterior predictive.

### 4.2 Quy trình dự báo
- **Rolling-origin, expanding window** (`data.make_folds`): refit mỗi `step = 30` ngày; train là mọi ngày trước mốc.
- `min_train = 180` ngày. Với HN, mốc đầu là 2024-08-01, bao phủ toàn bộ golden HN.
- **CMT8 không backtest được golden:** cả 3 ngày `trong_dot` của CMT8 (01/12/2024, 02/01/2025, 05/01/2025) nằm trong 50 ngày đầu chuỗi CMT8, không đủ lịch sử để huấn luyện một cách trung thực. Vì vậy **H1 chính chỉ chấm trên golden HN (17 ngày `trong_dot`, 14 đợt)**. Các ngày golden CMT8 trước mốc đầu tiên bị loại và được báo cáo số lượng.
- Test frozen: fit lại trên **toàn bộ** train/dev của trạm, dự báo cả giai đoạn test, không refit trong test.

### 4.3 ACI
- Công thức (Gibbs & Candès, 2021): **α_{t+1} = α_t + γ·(α − err_t)**, với α = 0,1, err_t = 1 nếu y_t nằm ngoài khoảng, 0 nếu nằm trong.
- Khởi tạo α_1 = 0,1 ở đầu mỗi chuỗi (đầu backtest của mỗi trạm; đầu test của mỗi trạm; đầu chuỗi trạm đích ở RQ4). Không mang α từ chuỗi này sang chuỗi khác.
- Khoảng ngày t: phân vị α_eff/2 và 1 − α_eff/2 của mẫu posterior predictive, với α_eff = min(max(α_t, 0), 1). α_eff = 0 cho khoảng [min, max] của mẫu; α_eff = 1 cho khoảng rộng 0 tại trung vị. Biến trạng thái α_t không bị cắt.
- **γ ∈ {0,005; 0,01; 0,05}. γ chính = 0,01** ⚠️. Kiểm định H1 và H4 dùng γ chính. Hai mức còn lại báo trong ablation, không kiểm định.
- AgACI (Zaffran et al., 2022): phân tích phụ, không nằm trong kiểm định H1/H4.

### 4.4 Baseline (phân tích phụ)
Persistence; Seasonal Naive; SARIMAX; LightGBM + CQR; QRF; NGBoost; LSTM điểm + Split Conformal. Mỗi baseline tối đa 20 cấu hình, chọn theo Winkler trung bình trên dev (20% cuối train/dev). Baseline được báo cáo kèm CI nhưng **không** nằm trong họ Holm.

---

## 5. Metric

### 5.1 Định nghĩa (cài trong `metrics.py`)
- **1 − PICP**: tỷ lệ ngày y nằm ngoài [lo, hi].
- **Winkler (α = 0,1)**: (hi − lo) + 20·(lo − y)₊ + 20·(y − hi)₊.
- **MPIW**: trung bình (hi − lo), µg/m³.
- **CRPS**: E|X − y| − ½·E|X − X′| từ S = 1000 mẫu. Baseline không có mẫu thì để trống, không xấp xỉ.
- **MAE**: sai số tuyệt đối trung bình của trung vị dự báo, µg/m³.

### 5.2 Vai trò

| | H1 | H4 |
|---|---|---|
| Metric chính | 1 − PICP, Winkler | Winkler (so sánh); 1 − PICP (tiêu chí độ phủ, mục 7.2) |
| Báo kèm bắt buộc | MPIW, số ngày, **số đợt độc lập** | MPIW, số ngày |
| Metric phụ | CRPS, MAE | CRPS, MAE |

### 5.3 Tập chấm chung
Mọi phép so sánh chỉ dùng những ngày mà **mọi mô hình trong phép so đều có dự báo** và y không thiếu. Code `bootstrap.compare` báo lỗi nếu điều kiện này bị vi phạm.

---

## 6. Suy luận thống kê

- Bootstrap ghép cặp (`bootstrap.compare`): cùng bộ chỉ số lấy mẫu lại cho 2 mô hình được so. **B = 2000, seed = 42.**
- **Trong đợt (golden `trong_dot`)**: bootstrap theo đợt (`cluster_sampler`, 14 đợt HN).
- **Ngoài đợt (golden `ngoai_dot`)**: các ngày golden được lấy mẫu rời rạc trên trục thời gian, nên bootstrap theo ngày (khối dài 1).
- **Chuỗi liên tục (test, RQ4)**: moving block bootstrap, **L = 7 ngày**, không vòng lại đầu chuỗi. L = 5 và 14 là ablation.
- CI: percentile 95%.
- p-value một phía: p = (1 + #{Δ* ≥ 0}) / (B + 1) cho giả thuyết Δ < 0. Giá trị nhỏ nhất là 1/2001.
- Diebold–Mariano cho MAE: phân tích phụ, không hiệu chỉnh.

### 6.1 Họ Holm của H1 (α = 0,05; 4 kiểm định; γ = 0,01; golden HN `trong_dot`)

| # | A | B | Metric | Giả thuyết |
|---|---|---|---|---|
| 1 | T + ACI | G + ACI | 1 − PICP | Δ < 0 |
| 2 | T + ACI | G + ACI | Winkler | Δ < 0 |
| 3 | X + ACI | G + ACI | 1 − PICP | Δ < 0 |
| 4 | X + ACI | G + ACI | Winkler | Δ < 0 |

### 6.2 Họ Holm của H4 (α = 0,05; 4 kiểm định; γ = 0,01; trạm đích)

| # | A | B | Metric | Giả thuyết |
|---|---|---|---|---|
| 1 | T + ACI | T tĩnh | Winkler | Δ < 0 |
| 2 | T + ACI | G + ACI | Winkler | Δ < 0 |
| 3 | X + ACI | X tĩnh | Winkler | Δ < 0 |
| 4 | X + ACI | G + ACI | Winkler | Δ < 0 |

Độ phủ của H4 là tiêu chí tương đương (mục 7.2), không phải so sánh, nên không nằm trong họ Holm.

---

## 7. Tiêu chí kết luận

### 7.1 H1
- **Được ủng hộ:** cả 4 kiểm định ở 6.1 có p hiệu chỉnh < 0,05.
- **Được ủng hộ một phần:** ít nhất 1 mô hình vững (T hoặc X) có **cả 2** kiểm định của nó đạt p hiệu chỉnh < 0,05. Ghi rõ mô hình nào.
- **Không được ủng hộ:** mọi trường hợp còn lại.
- Nếu một mô hình vững **tệ hơn** G (CI 95% của Δ nằm hoàn toàn trên 0), báo cáo là bằng chứng ngược hướng.
- Kết quả âm được báo cáo đầy đủ như một đóng góp, đúng như đề tài đã ghi.

### 7.2 H4
- **Tiêu chí độ phủ** (cho từng M + ACI): CI 95% (block bootstrap) của 1 − PICP nằm trọn trong [0,05; 0,15], tức lệch khỏi 10% không quá 5 điểm phần trăm.
- **Được ủng hộ:** với ít nhất 1 mô hình M ∈ {T, X}: đạt tiêu chí độ phủ **và** cả 2 kiểm định Winkler của M (so với bản tĩnh và so với G + ACI) có p hiệu chỉnh < 0,05.
- **Được ủng hộ một phần:** M đạt tiêu chí độ phủ và đúng 1 trong 2 kiểm định Winkler của M đạt.
- **Không được ủng hộ:** mọi trường hợp còn lại.

---

## 8. Thiết kế riêng của RQ4

### 8.1 Trạm kiểm chứng ngoài ⚠️
- **Hướng chính: HN → CMT8.** Mô hình nguồn fit trên toàn bộ train/dev HN (16 đặc trưng chung), đóng băng cây, rồi dự báo toàn bộ test frozen CMT8 (364 ngày có target). CMT8 không được dùng khi huấn luyện mô hình nguồn.
- **Hướng phụ: CMT8 → HN.** Tương tự, trên test frozen HN (115 ngày có target). Báo cáo mô tả, không vào họ Holm.
- **Trạm 2161306 (Minh Khai – Bắc Từ Liêm)** có trong `data/raw/`, nhưng chỉ khoảng 22% số ngày có PM2.5 hợp lệ và gần như trống từ quý 3/2025. Trạm này không đạt ngưỡng ≥ 80% của đề, nên chỉ dùng cho phân tích mô tả nếu còn thời gian.
- "**Mô hình tĩnh**": chính mô hình nguồn, khoảng 90% cố định từ posterior predictive (mục 4.1), không có ACI.
- ACI trên trạm đích khởi tạo α_1 = 0,1 tại ngày đầu của test trạm đích, không kế thừa trạng thái từ trạm nguồn.

### 8.2 Phân tích phụ trên test cho H1
- Trên test frozen, chấm H1 theo nhãn `env_flag` của file `*_patched_labeled` (nhãn theo luật). CMT8 test có 17 ngày `episode`; HN test không có ngày nào.
- Đây là phân tích phụ: nhãn không do 2 người gán, nên không dùng để kết luận H1, không hiệu chỉnh Holm.

---

## 9. Ablation và độ nhạy
Chỉ chạy trên **backtest** (train/dev), không chạy trên test. Không hiệu chỉnh Holm; chỉ báo ước lượng và CI 95%.

| Phân tích | Thay đổi | Câu hỏi |
|---|---|---|
| ACI bật/tắt | Mỗi BART có và không có ACI | Cải thiện đến từ ACI hay từ likelihood |
| γ | 0,005 và 0,05 so với 0,01; AgACI | Kết luận có phụ thuộc γ không |
| Biến đổi log | log(1 + y), đưa về µg/m³ bằng expm1 và kẹp cận dưới tại 0 trước khi chấm | Kết luận có phụ thuộc thang đo không |
| Độ dài khối | L = 5, 7, 14 | CI có ổn định không |
| Số cây | m = 50 so với 200 | Có nhạy với prior không |
| lag 7 | Thêm lại `pm25_lag_7` | Bỏ lag 7 có làm thay đổi kết luận không |
| Heteroscedastic BART | So H + ACI với G + ACI trên golden | Mô hình phương sai thay đổi có giúp không |
| Độ phủ đa mức | 50/80/90/95% và PIT histogram | Hiệu chỉnh có đúng ở mọi mức không |

---

## 10. Xử lý tình huống bất thường
- **MCMC không hội tụ** sau khi nhân đôi số mẫu: báo cáo kèm cờ, không đổi prior để "cứu" kết quả.
- **Mixture BART không tách được 2 thành phần** (π hậu nghiệm dồn về 0): báo cáo như vậy, vẫn chấm như mô hình thường, không bỏ khỏi H1.
- **Số đợt độc lập ít** (14 đợt HN): vẫn báo CI bootstrap theo đợt và nêu rõ trong Giới hạn rằng CI rộng và có ít tổ hợp lấy mẫu lại khác nhau.
- **Một mô hình fit quá lâu**: cắt theo thứ tự (1) refit mỗi 60 ngày thay vì 30; (2) giảm còn 2 chuỗi × 1000 mẫu; (3) báo cáo LSTM tối thiểu. Không cắt bootstrap, Holm hay bước đóng băng.
- **Lỗi phát hiện sau khi chạy test**: sửa, chạy lại, giữ kết quả cũ dưới nhãn `v1`, kết quả mới dưới nhãn `v2`, ghi mục 12.

---

## 11. Kiểm chứng mã nguồn
- Commit: `________`
- Lệnh: `pytest -q -rs`
- Kết quả: ____ passed, ____ failed, ____ skipped (điền nguyên dòng tổng kết của pytest)
- Môi trường: Python 3.__ ; numpy 2.5.5; pandas 3.1.2; scipy 1.18.1; statsmodels 0.15.0; scikit-learn 1.10.0; pymc-bart ____; stochtree ____; mapie ____; properscoring ____
- Đã kiểm tra bằng dữ liệu giả có đáp số tính tay:
  - `metrics.py`: PICP, MPIW, Winkler (trượt trên và dưới), CRPS (đối chiếu cách tính trực tiếp và công thức đóng của phân phối chuẩn), MAE, xử lý target thiếu.
  - `bootstrap.py`: block bootstrap, bootstrap theo cụm, bootstrap ghép cặp, độ phủ CI ≈ 95% dưới H0; Holm (ví dụ sách giáo khoa, đối chiếu statsmodels).
- Mọi sửa đổi ở `data.py`, `metrics.py`, `bootstrap.py` sau ngày đóng băng phải chạy lại pytest và ghi vào mục 12.

---

## 12. Nhật ký thay đổi

| Ngày | Mục | Thay đổi | Lý do | Đã thấy kết quả test chưa? |
|---|---|---|---|---|
| ____ | – | Phiên bản 1.0 đóng băng | – | Chưa |
