# Chuẩn bị dữ liệu: khảo sát, chốt catalog và tập đánh giá

> Chạy hết trên 💻 laptop, không tốn CU. Tài liệu này ghi lại **bản Electronics 200 nghìn món**; cửa hàng 23 nhóm sẽ làm lại theo [thiết kế](design.md).
> `data/files/` không vào git. Mọi lệnh chạy ở thư mục gốc repo.

## Mục tiêu

Đi từ file thô 1.6 triệu sản phẩm tới các file **đóng băng** mà các bước baseline và fine-tune dùng:

| File | Nội dung |
|---|---|
| `data/files/catalog.parquet` | 200 nghìn sản phẩm đưa vào index, cột `id` = id trong index |
| `data/files/e1.parquet` | khoảng 2.000 truy vấn chữ (tiêu đề rút gọn) → đáp án |
| `data/files/e2.parquet` | khoảng 2.000 truy vấn ảnh (ảnh phụ đã lọc) → đáp án |
| `data/files/splits.json` | chia train / val / test theo `parent_asin`, có seed và sha256 |

## Tải dữ liệu

Server ở California (ping khoảng 190 ms). Một kết nối TCP chỉ đạt khoảng 0.15–0.35 MB/s dù mạng nhà 80 Mbps, nên tải bằng **8 kết nối song song**, mỗi kết nối một đoạn byte (server hỗ trợ `Range`), rồi nối lại. Mất khoảng 3–5 phút thay vì 1–2 giờ.

```bash
mkdir -p data/files/raw && cd data/files/raw
U=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Electronics.jsonl.gz
TOTAL=$(curl -sI $U | awk 'tolower($1)=="content-length:"{print $2+0}')   # 1312900427
N=8; CH=$(( (TOTAL + N - 1) / N ))
for i in $(seq 0 $((N-1))); do
  a=$((i*CH)); b=$((a+CH-1)); [ $b -ge $TOTAL ] && b=$((TOTAL-1))
  curl -s --retry 20 --retry-all-errors -r $a-$b -o part$i $U &
done; wait
cat $(for i in $(seq 0 $((N-1))); do echo part$i; done) > meta_Electronics.jsonl.gz && rm part*
gzip -t meta_Electronics.jsonl.gz && echo OK   # không in lỗi = file nguyên vẹn
cd -
```

**Xong khi:** file khoảng 1.31 GB và `gzip -t` không báo lỗi.

## Khảo sát → `meta.parquet`

Script đọc file nén theo từng phần (100 nghìn dòng một lần, không nạp hết vào RAM) và chỉ giữ các cột cần dùng:
`parent_asin`, `title`, `store`, `categories`, `price`, `average_rating`, `rating_number`, `main_img` (link ảnh MAIN), `other_imgs` (link ảnh phụ).

```bash
uv sync --group ml                          # cài pandas, pyarrow (một lần)
uv run python data/survey_meta.py               # khoảng 5–10 phút
uv run python data/survey_meta.py --stats-only  # chỉ in lại thống kê
```

**Đọc kết quả:**
- **% có MAIN + tiêu đề**: số ứng viên catalog. Phải còn ≥ 200 nghìn.
- **rating_number của ứng viên thứ 200 nghìn**: sản phẩm cuối cùng lọt vào catalog có bao nhiêu đánh giá.
- **% có giá**: quyết định lọc theo giá có ý nghĩa không.
- **Danh mục cấp 2–3**: catalog có lệch hẳn về một nhóm không (chạy thử 20 nghìn dòng đầu: "Computers & Accessories" chiếm 42%).

**Xong khi:** có `data/files/meta.parquet` và đã chép bảng thống kê vào mục Kết quả.

## Link ảnh còn sống không

Dataset từ 2023, nên một số link ảnh có thể đã chết. Bước này lấy ngẫu nhiên 1.000 link MAIN (seed 0), gửi 8 request song song, đếm số link trả 200.

```bash
uv run python data/check_image_links.py                # khoảng 1–2 phút
```

**Đọc kết quả:**
- ≥ 95% sống: dùng link gốc như kế hoạch.
- Dưới 90%: phải lọc link chết khi chốt catalog, và bước baseline ghi lại % tải lỗi.

**Xong khi:** có con số % link sống.

## Lọc ảnh phụ (để làm truy vấn đề ảnh phụ)

Ảnh phụ thường là infographic hoặc sơ đồ kích thước, không giống ảnh người dùng tự chụp. Bước này cần một quy tắc để giữ ảnh chụp thật và bỏ phần còn lại.

```bash
uv run python data/label_images.py prepare   # lấy 200 ảnh phụ (seed 0, mỗi sản phẩm 1 ảnh), tạo trang gán nhãn
xdg-open data/files/labels/index.html
# gán xong, bấm "Tải labels.csv", lưu vào data/files/labels/labels.csv
uv run python data/label_images.py score     # CLIP ViT-B/32 trên CPU, bảng precision/recall theo ngưỡng
```

1. **Gán nhãn tay** trên trang `index.html`: phím **P** = ảnh chụp sản phẩm (`photo`), **O** = infographic, sơ đồ, nhiều chữ (`other`). Mũi tên trái/phải để lùi/tới. Nhãn tự lưu trong trình duyệt, đóng trang mở lại vẫn còn. Khoảng 10–15 phút.
2. `score` chấm từng ảnh theo hai cách: zero-shot (so điểm CLIP của câu "a photo of a product" với "an infographic with text") và linear probe (logistic regression trên vector CLIP, train bằng chính các nhãn, đánh giá 10-fold).
3. Chọn ngưỡng sao cho precision của nhãn `photo` cao: thà bỏ sót ảnh tốt còn hơn để lọt infographic vào đề ảnh phụ. Chạy thử trên 12 ảnh thấy `p_photo` dồn sát 1.0 (cả 12 ảnh đều từ 0.82 trở lên; hai ảnh infographic xem tay có điểm 0.82 và 0.93), nên bảng quét ngưỡng theo phân vị.
4. Precision vẫn thấp ở mọi ngưỡng thì phải đổi câu mô tả (prompt), hoặc thêm luật như "ảnh có nhiều chữ" trước khi chốt.

**Xong khi:** có quy tắc lọc, kèm precision/recall đo trên 200 nhãn.

## Chốt catalog, đề tên món, đề ảnh phụ, chia tập

Một script làm cả bốn việc dưới đây, cùng một seed, chạy lại ra đúng các file như cũ (khoảng 7 phút, phần lâu nhất là tải và nhúng 12.000 ảnh phụ):

```bash
uv run python data/build_eval_sets.py            # catalog, đề tên món, đề ảnh phụ, splits.json + trang kiểm đề ảnh phụ
xdg-open data/files/e2_audit/index.html                   # kiểm 200 ảnh đề ảnh phụ ngẫu nhiên, lưu labels.csv vào e2_audit/
uv run python data/build_eval_sets.py --audit    # tỉ lệ infographic còn sót + khoảng tin cậy
```

### Catalog

Điều kiện chọn sản phẩm: có MAIN còn sống, có tiêu đề. Sắp theo `rating_number` giảm dần, lấy **200 nghìn** (500 nghìn nếu VM được nâng x2). Đánh `id` từ 0 theo thứ tự đó.

**Xong khi:** có `catalog.parquet`, kèm thống kê phân bố danh mục của catalog.

### Đề tên món, chữ → sản phẩm

Rút gọn tiêu đề thành câu truy vấn: bỏ tên thương hiệu (`store`), bỏ các token vừa có chữ vừa có số (mã model), giữ số đơn thuần ("32 inch"), giữ 8 từ đầu rồi bỏ từ nối ở cuối ("for", "with", "to"…). Câu dưới 3 từ thì không lấy. Chọn 2.000 sản phẩm trong catalog, không trùng đề ảnh phụ.

**Xong khi:** có `e1.parquet`. Đọc tay 20 dòng ngẫu nhiên để chắc câu truy vấn trông giống câu người ta gõ.

### Đề ảnh phụ, ảnh → sản phẩm

Lấy ngẫu nhiên 12.000 sản phẩm trong catalog có ảnh phụ, mỗi sản phẩm một ảnh phụ ngẫu nhiên. Chấm bằng linear probe, giữ ảnh có điểm ≥ **0.998**, rồi lấy ngẫu nhiên 2.000. Ảnh truy vấn không được đưa vào index (index chỉ dùng ảnh MAIN và tiêu đề).

**Xong khi:** có `e2.parquet`, và đã kiểm 200 ảnh ngẫu nhiên để đo tỉ lệ infographic còn sót.

### Chia tập và đóng băng

Chia theo `parent_asin`, seed cố định:
- **test** = mọi sản phẩm thuộc đề tên món hoặc đề ảnh phụ;
- **val** = khoảng 2.000 sản phẩm khác, dùng để chọn `a_photo` / `a_text`;
- **train** = phần còn lại.

Sản phẩm test **không bao giờ** xuất hiện trong dữ liệu train, nhưng vẫn nằm trong index.

**Xong khi:** có `splits.json` (seed + sha256 của từng file). Từ đây không sửa các file trên nữa.

## Chốt bước này

- Điền mục Kết quả bên dưới.
- Sửa các ô *(chốt khi chuẩn bị dữ liệu)* trong thiết kế, ghi vào nhật ký thay đổi.
- Tải các file parquet và `splits.json` lên Google Drive để Colab dùng ở bước baseline.
- Commit, ví dụ: `git commit -m "docs(d0): data survey results and frozen eval sets"`.

## Kết quả

Chạy 2026-12-15 trên laptop (12 CPU, 14 GiB RAM), commit `e3d786a`.

| File | Kích thước | sha256 |
|---|---|---|
| `raw/meta_Electronics.jsonl.gz` | 1 312 900 427 byte | `a4a196a1c8e443e0942d8a5c79b5a5d2d68e29d483f2badec1126690b4b2790d` |
| `meta.parquet` | 266 MB | `06e1b97102897a579493047baa57173bbcb5dcef435dada20325a04b7adf15ca` |

### Khảo sát

`survey_meta.py`: 60 giây, RAM đỉnh 4.9 GB, 0 dòng lỗi JSON.

| Chỉ số | Giá trị |
|---|---|
| Số sản phẩm | **1 610 012** (mỗi dòng một `parent_asin`, không trùng) |
| Có tiêu đề | 100.0% (thiếu 94 sản phẩm) |
| Có ảnh MAIN | 99.9% |
| Có MAIN + ≥ 1 ảnh phụ | 81.2% |
| Có giá | **32.7%** |
| Có danh mục | 92.0% |
| Có MAIN + tiêu đề (ứng viên catalog) | 99.9% |

| `rating_number` | Số sản phẩm |
|---|---|
| ≥ 10 | 875 592 |
| ≥ 50 | 400 453 |
| ≥ 100 | 261 695 |
| ≥ 1 000 | 42 636 |
| ≥ 10 000 | 3 365 |

Sắp ứng viên theo `rating_number` giảm dần: sản phẩm thứ 100 nghìn có 371 đánh giá, thứ **200 nghìn có 148**, thứ 500 nghìn có 33.

- **Giá** (526 439 sản phẩm có giá): trung vị 22.90 $, 10% rẻ nhất ≤ 7.99 $, 90% ≤ 199 $, 99% ≤ 1 291 $.
- **Danh mục cấp 2:** 285 giá trị. Lớn nhất: Computers & Accessories 647 666 (40%), Camera & Photo 252 668, Television & Video 113 956, Headphones, Earbuds & Accessories 101 853, Car & Vehicle Electronics 69 006.
- **Danh mục cấp 3:** 217 giá trị. Lớn nhất: Accessories 190 780, Computer Accessories & Peripherals 166 204, Laptop Accessories 131 630, Tablet Accessories 126 147.
- **Tiêu đề:** trung vị 19 từ (10%: 8 từ, 90%: 31 từ, dài nhất 375 từ).
- **Ảnh phụ:** trung vị 5 ảnh mỗi sản phẩm, 90% ≤ 8 ảnh.

### Link ảnh MAIN

`check_image_links.py`: 1 000 link ngẫu nhiên (seed 0), 8 kết nối song song, 22 giây. **1 000/1 000 trả 200 (100%).** Dùng link gốc như kế hoạch, không cần lọc link chết khi chốt catalog.

### Lọc ảnh phụ

`label_images.py`: 200 ảnh phụ ngẫu nhiên (seed 0, mỗi sản phẩm 1 ảnh), tải được 220/220.

- **Nhãn tay:** người dùng gán 200 ảnh. Claude xem lại bằng bảng ảnh thu nhỏ và sửa 14 nhãn theo quy tắc "có chữ hoặc nhãn chèn thêm, ảnh ghép, hoặc sản phẩm dán đè lên ảnh khác thì là `other`": 10 nhãn `photo` → `other`, 4 nhãn `other` → `photo`. Bản gốc giữ ở `labels_user.csv`.
- **Kết quả:** 109 `photo`, 91 `other`. **45% ảnh phụ là infographic.**
- **CLIP ViT-B/32 zero-shot**, so "a photo of a product" với "an infographic with text": AUC **0.86**. Thử thêm bộ 4 câu `photo` + 6 câu `other` (sơ đồ kích thước, ảnh ghép, quảng cáo nhiều chữ…) thì kém hơn (AUC 0.80), nên giữ 2 câu.
- `p_photo` dồn sát 1.0. Precision không vượt quá khoảng 0.92 trừ khi giữ dưới 10% ảnh:

| Ngưỡng `p_photo` | Giữ (/200) | Precision | Recall |
|---|---|---|---|
| 0.9645 | 120 | 0.77 | 0.84 |
| 0.9866 | 100 | 0.85 | 0.78 |
| 0.9961 | 70 | 0.90 | 0.58 |
| 0.9979 | 60 | 0.92 | 0.50 |
| 0.9991 | 42 | 0.93 | 0.36 |
| 0.9995 | 18 | 1.00 | 0.17 |

**Linear probe** (logistic regression trên vector ảnh CLIP, train bằng chính 200 nhãn):
- Điểm của mỗi ảnh lấy từ model **không thấy ảnh đó lúc train** (10-fold, seed 0), nên không tự chấm cho chính mình.
- AUC **0.955** (zero-shot: 0.861). Hệ số regularization `lam` từ 0.001 tới 1 đều cho AUC 0.950–0.955, nên chọn `lam` gần như không ảnh hưởng tới kết quả.

| Ngưỡng probe | Giữ (/200) | Precision | Recall |
|---|---|---|---|
| 0.58 | 110 | 0.91 | 0.92 |
| 0.91 | 100 | 0.93 | 0.85 |
| 0.9955 | 60 | 0.95 | 0.52 |
| 0.9984 | 50 | 0.98 | 0.45 |
| 0.9997 | 27 | 1.00 | 0.25 |

So với zero-shot: cùng precision khoảng 0.92 thì probe giữ được 85% ảnh tốt thay vì 50%. Lưu ý:
- 200 nhãn là ít, precision 0.98 trên 50 ảnh vẫn có sai số vài điểm %.
- Nhãn có phần do Claude sửa, nên probe học theo đúng quy tắc của bộ nhãn này.

Probe train lại trên cả 200 nhãn lưu ở `data/files/labels/probe.pt`. Chi tiết từng ảnh: `data/files/labels/scores.csv`.

### Catalog, đề tên món, đề ảnh phụ, chia tập

`build_eval_sets.py`, seed 0, ngưỡng probe 0.998.

| File | Nội dung | sha256 |
|---|---|---|
| `catalog.parquet` (36.9 MB) | 200 000 sản phẩm | `9e8da2de07271294e08f49b75c66af40cffcba688dbed34fd931fe26d8b368ac` |
| `e1.parquet` | 2 000 truy vấn chữ | `aefd1b04aa87293b6abc07c4cd356c2cb1ae3bf9474181df0e86fc5a168e268b` |
| `e2.parquet` | 2 000 truy vấn ảnh | `f78d7cdca824e5b9b1b612aef4757b5d97753da113b23791717c1f70af4bae5f` |
| `splits.json` | train 194 000 · val 2 000 · test 4 000 | `f28243d98b7c07bc12722bbc15fd3c2a2da215d5c8e4fae4107bba1e68080d4e` |

**Catalog:**
- Sản phẩm cuối có 148 đánh giá, trung vị 371.
- 51.4% có giá (cả dataset chỉ 32.7%: hàng bán chạy hay có giá hơn).
- 92.8% có ít nhất 1 ảnh phụ.
- 152 danh mục cấp 2, 4.1% không có danh mục cấp 2.
- Danh mục lớn nhất: Computers & Accessories 44.4%, Camera & Photo 12.3%, Headphones, Earbuds & Accessories 10.1%, Television & Video 7.6%.

**Đề tên món:**
- Truy vấn dài 3–8 từ, trung bình 7.6.
- Phân bố danh mục khớp catalog (lệch tối đa 0.7 điểm %).
- Đọc tay 20 câu ngẫu nhiên: phần lớn giống câu người ta gõ, ví dụ "Wireless Over-Ear Headphones Black", "Magnetic Cable Holders 3 PCS Premium Cable Clips".
- **Hạn chế:** chỉ bỏ được thương hiệu trùng với `store`. Tên dòng sản phẩm vẫn còn (SuperNOVA, IdeaPad, eufyCam, SportWatch), nên đề tên món dễ hơn câu của người không biết tên sản phẩm.

**Đề ảnh phụ:**
- 2 262/12 000 ảnh phụ qua ngưỡng 0.998 (18.9%).
- Phân bố danh mục gần catalog (lệch tối đa 2.2 điểm %: Camera & Photo 10.1% so với 12.3%, Television & Video 9.6% so với 7.6%).
- **Kiểm 200 ảnh đề ảnh phụ ngẫu nhiên**, hai người kiểm độc lập:

| Người kiểm | File | Infographic còn sót | Khoảng tin cậy 95% |
|---|---|---|---|
| Người dùng | `e2_audit/labels.csv` | **4/200 = 2.0%** | 0.8–5.0% |
| Claude | `e2_audit/labels_claude.csv` | 8/200 = 4.0% | 2.0–7.7% |

  - Hai bên đồng ý 196/200 ảnh (98%). Cả 4 ảnh người dùng chấm `other` thì Claude cũng chấm `other`: chữ mô tả chèn vào ảnh, đường đo kích thước.
  - 4 ảnh lệch, Claude chấm `other` còn người dùng chấm `photo`: chữ quảng cáo nhỏ kèm hình ghép lớp, dòng chú thích kèm mũi tên, logo chèn đè lên ảnh, ảnh ghép 9 màu sản phẩm. Đây là các ca ranh giới; Claude áp quy tắc chặt hơn.
  - Lấy con số của người dùng làm chính: **khoảng 2–4% infographic còn sót**, đạt mức đặt ra trước đó (≤ khoảng 3%). Giữ nguyên đề ảnh phụ.

**Chia tập:** đề tên món và đề ảnh phụ không trùng sản phẩm. test = 4 000 sản phẩm của đề tên món ∪ đề ảnh phụ; val = 2 000 sản phẩm khác; train = 194 000 còn lại. `splits.json` ghi danh sách `parent_asin` của val và test; train là phần còn lại của catalog.

### Hệ quả cho các bước sau

- Catalog 200 nghìn chỉ cần lấy theo `rating_number` (sản phẩm cuối có 148 đánh giá). Ảnh MAIN và tiêu đề gần như luôn có.
- Đề ảnh phụ có khoảng 2–4% câu hỏi là infographic. Khi so hai model chênh nhau ít hơn vài điểm Recall trên đề ảnh phụ, cần xem thêm đề ảnh tự chụp (ảnh tự chụp) trước khi kết luận.
- Chỉ 1/3 sản phẩm có giá → lọc theo khoảng giá sẽ loại phần lớn kết quả. Giữ đúng đặc tả: lọc "Any" vẫn hiện sản phẩm thiếu giá.
- Catalog lệch về phụ kiện máy tính (44.4% danh mục cấp 2). Khi báo cáo Recall nên tách theo danh mục, để con số không chỉ phản ánh nhóm này.
