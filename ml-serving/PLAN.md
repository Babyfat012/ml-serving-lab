# Track D: ml-serving-lab, kế hoạch cuối cùng và bàn giao

> Cập nhật 2026-12-15. File này để **bắt đầu một session mới mà không cần đọc lại lịch sử chat**.
> Nguồn chuẩn của bài toán: [`SPEC.md`](SPEC.md). Nếu hai file mâu thuẫn, `SPEC.md` thắng; sửa file này cho khớp.

## 0. Bàn giao (cập nhật 2026-12-15)

**Đã xong: chuẩn bị dữ liệu.** Số liệu và lệnh đầy đủ ở [`docs/data-prep.md`](docs/data-prep.md), mục Kết quả. Tóm tắt:
- 1 610 012 sản phẩm; link ảnh MAIN sống 100% (mẫu 1 000); chỉ 32.7% có giá; 45% ảnh phụ là infographic.
- **Catalog 200 000** sản phẩm theo `rating_number` (sản phẩm cuối 148 đánh giá, 51.4% có giá, 44% là Computers & Accessories).
- **E1** 2 000 truy vấn chữ, **E2** 2 000 truy vấn ảnh (lọc bằng linear probe trên vector CLIP, AUC 0.955, ngưỡng 0.998; kiểm tay 200 ảnh còn 2.0% infographic, Claude kiểm 4.0%). E1 và E2 không trùng sản phẩm.
- **Chia tập** (seed 0): train 194 000 · val 2 000 · test 4 000 = E1 ∪ E2. `splits.json` có sha256 của catalog/E1/E2 → **không sửa các file này nữa**.

**Dữ liệu trên máy** (`ml-serving/data/`, không vào git): `catalog.parquet`, `e1.parquet`, `e2.parquet` (cột `query_img` = link ảnh truy vấn), `splits.json`, `labels/probe.pt` (bộ lọc ảnh phụ: `(mean, std, w, b)`, dùng `predict()` trong `scripts/label_images.py`), `e2_img/` (12 000 ảnh phụ đã tải, tên `<parent_asin>.jpg`, 2 000 cái thuộc E2), `meta.parquet`, `raw/`.

**Google Drive:** người dùng đang tải cả thư mục `data/` lên Drive (khoảng 2 GB, 12 416 file, gồm cả `raw/` 1.3 GB và `meta.parquet` mà Colab không cần). Session sau: hỏi đường dẫn thư mục trên Drive trước khi viết notebook.

**Việc tiếp theo: Baseline CLIP v0 trên Colab** (mục 3). Những điều cần biết trước khi bắt đầu:
- **Tập val chưa có truy vấn.** `splits.json` chỉ có danh sách 2 000 `parent_asin` của val. Muốn chọn `a_photo` / `a_text` phải tạo truy vấn val theo **đúng quy tắc** của E1 (`short_title` trong `scripts/build_eval_sets.py`) và E2 (một ảnh phụ ngẫu nhiên qua probe ≥ 0.998). Nên thêm vào `build_eval_sets.py`, ghi ra `val_text.parquet` / `val_photo.parquet`, không đụng 4 file đã đóng băng.
- Tải ảnh: từ laptop đạt khoảng 30 ảnh/s với 8 luồng → 200 000 ảnh MAIN mất khoảng 2 giờ. Làm trên Colab **runtime CPU** (không tốn GPU), tăng số luồng. Dùng link `large` (đã có trong `main_img`).
- `transformers` 5: `get_image_features()` / `get_text_features()` trả về object, lấy vector bằng `.pooler_output` rồi chuẩn hóa độ dài 1.
- Ghi số đo kèm commit, seed, phiên bản catalog (sha256), số CU (theo mục 5).

**Chưa commit** (người dùng tự chạy, xem lệnh cuối session): `scripts/build_eval_sets.py`, cập nhật `docs/data-prep.md`, `SPEC.md`, đổi tên FindIt → ml-serving-lab.

## 1. Bản đồ file

Đường dẫn tính từ `ml-serving/`, trừ khi ghi khác.

| File | Nội dung |
|---|---|
| `SPEC.md` | Đặc tả ml-serving-lab (nguồn chuẩn): bài toán, UX, dữ liệu, model, metric, kiến trúc, tài nguyên, rủi ro, lộ trình từng bước |
| `docs/search.md` | Cách tìm kiếm hoạt động: embedding, công thức trộn điểm, chọn hệ số `a`, faiss SQ8, metric, fine-tune, điều kiện deploy. Viết bằng lời, không LaTeX |
| `docs/diagrams/architecture.html` → `.png` | Sơ đồ kiến trúc (lệnh render ở đầu file html). Logo trong `docs/diagrams/logos/` |
| `docs/design/mockup.html` | Thiết kế FE gốc (Google Stitch, đã sửa). 6 sản phẩm thật, ảnh lấy từ link Amazon. Xem trạng thái: `?state=loading`, `?state=error` |
| `docs/data-prep.md` | Hướng dẫn và kết quả bước chuẩn bị dữ liệu (khảo sát, catalog, tập đánh giá). Doc và script đặt tên theo nội dung, không dùng mã bước |
| `scripts/` | Script Python, đặt tên theo việc nó làm (`survey_meta.py`, `check_image_links.py`, `label_images.py`, `build_eval_sets.py`) |
| `../llm-serving/PLAN.md` | Kế hoạch Track S |
| `../deploy/` | Cấu hình VM, dùng chung với Track S: nginx, bench-mode, docker-compose (Open WebUI + Prometheus), alerts |
| `data/` | Dữ liệu tải về. **Không vào git** (đã có trong `.gitignore`) |

## 2. Đã chốt (không đề xuất lại)

- **Bài toán:** tìm sản phẩm Amazon Electronics bằng ảnh chụp hoặc mô tả chữ. Trả về top-20 thẻ, bấm vào thì mở `amazon.com/dp/<parent_asin>`.
- **Dữ liệu:** Amazon Reviews 2023, file `meta_Electronics.jsonl.gz` (1.31 GB, 1.6 triệu sản phẩm). Chỉ dùng học tập, không phát tán lại.
- **Model:** CLIP ViT-B/32. v0 là bản gốc, v1 là bản fine-tune (InfoNCE) trên Colab. Trên VM chạy ONNX int8.
- **Tìm kiếm:** faiss-cpu SQ8 trên vector ghép 1024 chiều `[ảnh | tiêu đề]`. Truy vấn là `[a·u | (1−a)·u]`, dùng hai hệ số riêng `a_photo` / `a_text`, chọn trên tập val. Thông tin sản phẩm nằm trong `catalog.db` (SQLite chỉ đọc).
- **VM:** Nginx → Next.js **static export** (build trên laptop, chép lên VM) + FastAPI. SQLite lưu log, click, feedback. systemd timer chạy job hằng đêm. Prometheus chỉ đo độ trễ, lỗi, RAM.
- **Ảnh:** dataset chỉ có link. Hiển thị bằng link Amazon gốc. Colab tải ảnh một lần, cache 224 px thành shard WebDataset trên Drive. Không dùng object storage.
- **FE:** theo mockup. Mỗi lần chỉ một loại truy vấn (ảnh **hoặc** chữ). Không hiện "% match". Thu nhỏ ảnh ≤ 512 px trên điện thoại trước khi upload.
- **Deploy:** đổi symlink `models/current → v<n>/`. Điều kiện deploy: Recall@10 trên E2 tăng (cận dưới bootstrap CI > 0), E1 không giảm quá 1 điểm, độ trễ và RAM đạt mục tiêu.
- **Tên:** app không có tên riêng, gọi là **ml-serving-lab** (trùng tên repo). Đã bỏ tên "FindIt".
- **Lọc ảnh phụ:** linear probe trên vector ảnh CLIP (train bằng 200 nhãn tay, 10-fold), ngưỡng 0.998. Zero-shot quá yếu (AUC 0.861).
- **Đã loại:** độc tính bình luận YouTube, dự đoán YouTube, OCR hóa đơn, phân loại sản phẩm CLIP→LLM, vLLM trong ml-serving-lab, vector DB server, Next.js SSR, MinIO/object storage, Grafana/Alertmanager.

## 3. Kế hoạch

Ký hiệu nơi chạy: 💻 laptop · ☁️ Colab · 🖥️ VM.

### Chuẩn bị dữ liệu: khảo sát, chốt catalog và tập đánh giá 💻 (không tốn CU)

| Việc | Đầu ra |
|---|---|
| Tải `meta_Electronics.jsonl.gz` về `ml-serving/data/raw/` bằng 8 kết nối `curl` song song (server xa, một kết nối chỉ khoảng 0.3 MB/s), khoảng 3–5 phút | File 1.31 GB, kiểm tra `gzip -t` |
| `scripts/survey_meta.py`: đọc stream → `data/meta.parquet` (chỉ giữ cột cần). Thống kê: % có ảnh `MAIN`, % có giá, phân bố `rating_number`, phân bố danh mục cấp 2–3, độ dài tiêu đề | Bảng số |
| Kiểm tra link sống: lấy ngẫu nhiên 1.000 link ảnh `MAIN` (seed cố định), gửi tối đa 8 request song song, đếm % trả 200 | % link sống |
| Lọc ảnh phụ: gán nhãn tay khoảng 200 ảnh phụ (ảnh chụp thật hay infographic/sơ đồ). Thử CLIP zero-shot ("a photo of a product" vs "an infographic with text") trên laptop CPU, chọn ngưỡng theo nhãn tay | Quy tắc lọc + precision/recall đo trên 200 nhãn |
| Chốt catalog: có `MAIN` sống, có tiêu đề, sắp theo `rating_number`, lấy **200 nghìn** (500 nghìn nếu VM x2) | `catalog.parquet` (cột `id` = id trong index) |
| E1: quy tắc rút gọn tiêu đề (bỏ thương hiệu `store`, bỏ mã model là token có cả chữ và số, giữ khoảng 8 từ đầu). Khoảng 2.000 sản phẩm | `e1.parquet` |
| E2: khoảng 2.000 sản phẩm có ảnh phụ qua bộ lọc ảnh phụ ở trên. Ảnh truy vấn không đưa vào index | `e2.parquet` |
| Chia theo `parent_asin`: test = E1 ∪ E2; val khoảng 2.000 (để chọn `a`); còn lại là train. Ghi seed và sha256 của từng file, **đóng băng** | `splits.json` |
| Viết `docs/data-prep.md` (đủ số liệu); bỏ hết các chỗ "*(chốt khi chuẩn bị dữ liệu)*" trong `SPEC.md` mục 4; tải parquet lên Drive | Xong bước này |

### Baseline CLIP v0 ☁️ (≤ 5 CU)

1. Runtime **CPU**: tải ảnh (`MAIN` + ảnh phụ đã lọc) → resize 224 px → shard WebDataset trên Drive (khoảng 3 GB). Ghi lại % tải lỗi.
2. Runtime **GPU**: embed ảnh và tiêu đề của catalog bằng CLIP v0 → index faiss SQ8.
3. Đo Recall@1, Recall@10, MRR trên E1/E2. Baseline BM25 (SQLite FTS5) cho E1.
4. Chọn `a_photo` / `a_text` trên val (lưới 0..1 bước 0.05).
5. Xuất ONNX int8 (cả hai encoder) + `index_sq8.faiss` + `catalog.db` + `metrics.json` + `card.md` → `models/v0/` trên Drive.
6. Trả lời **Q1**. Nếu VM x2: đo thêm ViT-B/16.

### Dựng app trên VM 🖥️💻 (**chờ RAM**)

- API FastAPI:
  - `POST /api/search` (chữ | ảnh | `similar_id`);
  - `POST /api/click`, `POST /api/feedback`;
  - `GET /metrics`.
  
  onnxruntime 2 luồng, một process. Lọc xong còn dưới 20 kết quả thì tìm lại với top-2000.
- FE Next.js static export, dựng theo `docs/design/mockup.html`. Build trên laptop, `scp` lên VM.
- Nginx: thêm route cho ml-serving-lab (xem câu hỏi mở 4), Prometheus scrape API.
- Đo độ trễ p95 và RAM đỉnh theo cách của `bench.py`. Trả lời **Q4** (int8 so với fp32 trên E1/E2).

### Fine-tune → v1 ☁️ (10–20 CU)
Chạy InfoNCE trên cặp (ảnh, tiêu đề) của tập train, rồi xét theo điều kiện deploy. Đạt thì đổi symlink, có thử rollback. Ghi `card.md`. Trả lời **Q2**.

### Vận hành + E3 🖥️
- systemd timer 02:00: tính chỉ số online, backup SQLite, xóa ảnh quá 30 ngày, xuất feedback lên Drive.
- Cảnh báo RAM và lỗi.
- Chụp khoảng 100 ảnh thật, chấm tay Success@5. Trả lời **Q3**.

### Mở cho người dùng thật (cần S11)
HTTPS, mã mời hoặc Basic Auth, `limit_req`, ô tick cho phép dùng ảnh, nút feedback.

### (Mở rộng) Tìm bằng ảnh + chữ cùng lúc
Cộng vector ảnh và vector chữ (có trọng số), chuẩn hóa lại. Cần tập đánh giá riêng E4.

## 4. Câu hỏi mở

1. Admin: balloon và tài nguyên mới. Khi xong: đo lại `free -m`, `nproc`, cập nhật mục 8 của `SPEC.md`, chốt catalog 200 nghìn hay 500 nghìn.
2. Admin: forward cổng 443 (cho S11 và bước mở cho người dùng).
3. Colab: mức CU/giờ thật và hạn dùng của 200 CU.
4. **Route Nginx cho ml-serving-lab:** Open WebUI đang chiếm `/`. Chọn subpath `/ml-serving-lab/` (Next `basePath`) hay một tên miền hoặc cổng riêng → chốt ở bước dựng app.
5. Drive còn trống bao nhiêu? (Cần ≥ 5 GB cho cache ảnh + model.)
6. **Hướng bài toán (2026-12-16, người dùng nêu):** E1 không sát thực tế, vì người mua thường gõ chung chung chứ ít khi gõ đúng tên món. Đề xuất chuyển sang **recommendation**. Dataset có sẵn bộ benchmark recsys: `benchmark/5core/last_out_w_his/Electronics.{train,test}.csv.gz` (273 MB + 136 MB; cột `user_id, parent_asin, rating, timestamp, history`: biết lịch sử, đoán món mua tiếp theo). Ba hướng: (A) giữ tìm kiếm, thêm đề chữ chung chung; (B) chuyển hẳn sang recommendation; (C) tìm kiếm + recommendation. **Chốt trước khi làm baseline.**

## 5. Cách làm việc (cho session mới)

- Trả lời bằng tiếng Việt. Văn phong kỹ thuật đơn giản, ít toán, không LaTeX.
- Đưa lệnh sẵn để dán, **ghi rõ chạy ở đâu** (💻 laptop / 🖥️ VM / ☁️ Colab).
- **Không chạy lệnh ghi vào git** (commit, push…); chỉ đề xuất lệnh và thông điệp commit.
- Lệnh `sudo` hoặc thay đổi bảo mật trên VM: **người dùng tự chạy**. Claude chỉ đọc, `scp`, và chạy thử tạm trong `/tmp` (dọn sau khi xong).
- SSH VM: `ssh -p 1109 phattl@eonsr.ddns.net` (key `~/.ssh/id_ed25519`).
- **Không in API key** của vLLM (`~/.config/llm-serving/env`).
- Số đo ghi kèm: commit, seed, phiên bản catalog, phiên bản model, máy chạy, số CU.
- **Không dùng mã bước** (D0, D0.1, S-, v1 cho app…) trong doc, tên file hay khi nói chuyện; gọi bằng tên bước ("chuẩn bị dữ liệu", "baseline", "dựng app", "fine-tune"…). Tên file và script đặt theo việc nó làm. (Track S vẫn giữ `S0.md`…`S10.md`; v0/v1 chỉ dùng cho phiên bản model.)
- Thông điệp commit gợi ý theo Conventional Commits, **không** có dòng `Co-Authored-By`. Không dùng cả `git mv` (đổi tên file bằng `mv`).
- Không ghi bảng tiến độ (⏳/⬜) vào doc; doc chỉ giữ đặc tả, hướng dẫn và kết quả. Riêng mục 0 của file này là ghi chú bàn giao, cập nhật khi kết thúc session.
- Giải thích cho người dùng bằng ví dụ cụ thể trước, thuật ngữ sau (precision/recall → "100 ảnh giữ lại thì bao nhiêu ảnh sai").
- Việc cần người làm tay (gán nhãn, kiểm mẫu): chuẩn bị sẵn trang HTML (`label_images.py` có `PAGE` dùng lại được), quy tắc rõ ràng có ví dụ. Claude có thể kiểm lại bằng bảng ảnh thu nhỏ và báo chỗ lệch.
- Tải file lớn từ server ở xa: dùng nhiều kết nối song song (ping 190 ms làm một kết nối rất chậm dù mạng nhanh).

**Câu mở đầu gợi ý cho session mới:**
> Đọc `ml-serving/PLAN.md` (mục 0 trước) và `ml-serving/SPEC.md`, rồi bắt đầu bước baseline CLIP v0 trên Colab.
