# Chuẩn bị dữ liệu: khảo sát, chốt catalog và tập đánh giá

> Chạy hết trên 💻 laptop, không tốn CU. Đặc tả: [`SPEC.md`](../SPEC.md) mục 4. Kế hoạch: [`PLAN.md`](../PLAN.md) mục 3.
> `ml-serving/data/` không vào git. Mọi lệnh chạy ở thư mục gốc repo.

## Mục tiêu

Đi từ file thô 1.6 triệu sản phẩm tới các file **đóng băng** mà các bước baseline và fine-tune dùng:

| File | Nội dung |
|---|---|
| `ml-serving/data/catalog.parquet` | 200 nghìn sản phẩm đưa vào index, cột `id` = id trong index |
| `ml-serving/data/e1.parquet` | khoảng 2.000 truy vấn chữ (tiêu đề rút gọn) → đáp án |
| `ml-serving/data/e2.parquet` | khoảng 2.000 truy vấn ảnh (ảnh phụ đã lọc) → đáp án |
| `ml-serving/data/splits.json` | chia train / val / test theo `parent_asin`, có seed và sha256 |

## Tải dữ liệu

Server của UCSD chậm (khoảng 11 MB/phút) và hay ngắt giữa chừng. `wget -c` tải tiếp từ chỗ dừng, `--tries=0` thử lại mãi.

```bash
mkdir -p ml-serving/data/raw && cd ml-serving/data/raw
wget -c --tries=0 --waitretry=10 --read-timeout=60 \
  https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Electronics.jsonl.gz
gzip -t meta_Electronics.jsonl.gz && echo OK   # không in lỗi = file nguyên vẹn
cd -
```

**Xong khi:** file khoảng 1.31 GB và `gzip -t` không báo lỗi.

## Khảo sát → `meta.parquet`

Script đọc file nén theo từng phần (100 nghìn dòng một lần, không nạp hết vào RAM) và chỉ giữ các cột cần dùng:
`parent_asin`, `title`, `store`, `categories`, `price`, `average_rating`, `rating_number`, `main_img` (link ảnh MAIN), `other_imgs` (link ảnh phụ).

```bash
uv sync --group ml                          # cài pandas, pyarrow (một lần)
uv run python ml-serving/scripts/survey_meta.py               # khoảng 5–10 phút
uv run python ml-serving/scripts/survey_meta.py --stats-only  # chỉ in lại thống kê
```

**Đọc kết quả:**
- **% có MAIN + tiêu đề**: số ứng viên catalog. Phải còn ≥ 200 nghìn.
- **rating_number của ứng viên thứ 200 nghìn**: sản phẩm cuối cùng lọt vào catalog có bao nhiêu đánh giá.
- **% có giá**: quyết định lọc theo giá có ý nghĩa không.
- **Danh mục cấp 2–3**: catalog có lệch hẳn về một nhóm không (chạy thử 20 nghìn dòng đầu: "Computers & Accessories" chiếm 42%).

**Xong khi:** có `ml-serving/data/meta.parquet` và đã chép bảng thống kê vào mục Kết quả.

## Link ảnh còn sống không

Dataset từ 2023, nên một số link ảnh có thể đã chết. Bước này lấy ngẫu nhiên 1.000 link MAIN (seed 0), gửi 8 request song song, đếm số link trả 200.

```bash
uv run python ml-serving/scripts/check_image_links.py                # khoảng 1–2 phút
```

**Đọc kết quả:**
- ≥ 95% sống: dùng link gốc như kế hoạch.
- Dưới 90%: phải lọc link chết khi chốt catalog, và bước baseline ghi lại % tải lỗi.

**Xong khi:** có con số % link sống.

## Lọc ảnh phụ (để làm truy vấn E2)

Ảnh phụ thường là infographic hoặc sơ đồ kích thước, không giống ảnh người dùng tự chụp. Bước này cần một quy tắc để giữ ảnh chụp thật và bỏ phần còn lại.

```bash
uv run python ml-serving/scripts/label_images.py prepare   # lấy 200 ảnh phụ (seed 0, mỗi sản phẩm 1 ảnh), tạo trang gán nhãn
xdg-open ml-serving/data/labels/index.html
# gán xong, bấm "Tải labels.csv", lưu vào ml-serving/data/labels/labels.csv
uv run python ml-serving/scripts/label_images.py score     # CLIP ViT-B/32 trên CPU, bảng precision/recall theo ngưỡng
```

1. **Gán nhãn tay** trên trang `index.html`: phím **P** = ảnh chụp sản phẩm (`photo`), **O** = infographic, sơ đồ, nhiều chữ (`other`). Mũi tên trái/phải để lùi/tới. Nhãn tự lưu trong trình duyệt, đóng trang mở lại vẫn còn. Khoảng 10–15 phút.
2. `score` so điểm CLIP của câu "a photo of a product" với "an infographic with text", ra `p_photo` cho từng ảnh.
3. Chọn ngưỡng sao cho precision của nhãn `photo` cao: thà bỏ sót ảnh tốt còn hơn để lọt infographic vào E2. Chạy thử trên 12 ảnh thấy `p_photo` dồn sát 1.0 (cả 12 ảnh đều từ 0.82 trở lên; hai ảnh infographic xem tay có điểm 0.82 và 0.93), nên bảng quét ngưỡng theo phân vị.
4. Precision vẫn thấp ở mọi ngưỡng thì phải đổi câu mô tả (prompt), hoặc thêm luật như "ảnh có nhiều chữ" trước khi chốt.

**Xong khi:** có quy tắc lọc, kèm precision/recall đo trên 200 nhãn.

## Chốt catalog

Điều kiện chọn sản phẩm: có MAIN còn sống, có tiêu đề. Sắp theo `rating_number` giảm dần, lấy **200 nghìn** (500 nghìn nếu VM được nâng x2). Đánh `id` từ 0 theo thứ tự đó.

**Xong khi:** có `catalog.parquet`, kèm thống kê phân bố danh mục của catalog.

## E1, chữ → sản phẩm

Rút gọn tiêu đề thành câu truy vấn: bỏ tên thương hiệu (`store`), bỏ các token vừa có chữ vừa có số (mã model), giữ khoảng 8 từ đầu. Chọn khoảng 2.000 sản phẩm trong catalog.

**Xong khi:** có `e1.parquet`. Đọc tay 20 dòng ngẫu nhiên để chắc câu truy vấn trông giống câu người ta gõ.

## E2, ảnh → sản phẩm

Chọn khoảng 2.000 sản phẩm trong catalog có ảnh phụ qua được bộ lọc ảnh phụ ở trên. Với mỗi sản phẩm, lấy một ảnh phụ làm truy vấn. Ảnh truy vấn không được đưa vào index.

**Xong khi:** có `e2.parquet`.

## Chia tập và đóng băng

Chia theo `parent_asin`, seed cố định:
- **test** = mọi sản phẩm thuộc E1 hoặc E2;
- **val** = khoảng 2.000 sản phẩm khác, dùng để chọn `a_photo` / `a_text`;
- **train** = phần còn lại.

Sản phẩm test **không bao giờ** xuất hiện trong dữ liệu train, nhưng vẫn nằm trong index.

**Xong khi:** có `splits.json` (seed + sha256 của từng file). Từ đây không sửa các file trên nữa.

## Chốt bước này

- Điền mục Kết quả bên dưới.
- Sửa các ô *(chốt khi chuẩn bị dữ liệu)* trong `SPEC.md` mục 4, ghi vào nhật ký thay đổi của file đó.
- Tải các file parquet và `splits.json` lên Google Drive để Colab dùng ở bước baseline.
- Commit, ví dụ: `git commit -m "docs(d0): data survey results and frozen eval sets"`.

## Kết quả

*(điền khi chạy xong từng bước)*

- Commit:
- Seed:
- Máy: laptop, 12 CPU, 14 GiB RAM
