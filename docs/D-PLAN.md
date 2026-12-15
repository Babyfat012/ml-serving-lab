# Track D: FindIt, kế hoạch cuối cùng và bàn giao

> Cập nhật 2026-12-15. File này để **bắt đầu một session mới mà không cần đọc lại lịch sử chat**.
> Nguồn chuẩn của bài toán: [`ML-PROBLEM.md`](../ML-PROBLEM.md). Nếu hai file mâu thuẫn, `ML-PROBLEM.md` thắng; sửa file này cho khớp.

## 1. Hiện trạng

| Mảng | Trạng thái |
|---|---|
| Track S (LLM serving) | S0–S10 xong, có ghi chép trong `docs/S*.md`. S11 (HTTPS) chờ admin forward cổng 443 |
| Track D (FindIt) | **Đặc tả, sơ đồ, thiết kế FE xong. Chưa viết dòng code nào.** Bước tiếp theo: **D0** |
| VM test-vm | Admin **đang xử lý** balloon và cấp thêm tài nguyên (có thể 4 vCPU / 8 GiB). Đo gần nhất: Linux chỉ thấy 2050 MB, trống 687 MB, **chưa đủ** chạy chung Open WebUI + FindIt. D0 và D1 không bị chặn; **D2 bị chặn** tới khi có RAM |
| Git | Mọi thứ đã commit (commit cuối `6804972`) |

## 2. Bản đồ file

| File | Nội dung |
|---|---|
| `ML-PROBLEM.md` | Đặc tả FindIt (nguồn chuẩn): bài toán, UX, dữ liệu, model, metric, kiến trúc, tài nguyên, rủi ro, lộ trình D0–D6 |
| `ml/README.md` | Cách tìm kiếm hoạt động: embedding, công thức trộn điểm, chọn hệ số `a`, faiss SQ8, metric, fine-tune, điều kiện deploy. Viết bằng lời, không LaTeX |
| `docs/diagrams/findit-architecture.html` → `.png` | Sơ đồ kiến trúc (lệnh render ở đầu file html). Logo trong `docs/diagrams/logos/` |
| `docs/design/findit-mockup.html` | Thiết kế FE gốc (Google Stitch, đã sửa). 6 sản phẩm thật, ảnh lấy từ link Amazon. Xem trạng thái: `?state=loading`, `?state=error` |
| `PLAN.md` | Kế hoạch tổng của repo (Track S + liên kết Track D) |
| `deploy/` | Cấu hình VM của Track S: nginx, bench-mode, docker-compose (Open WebUI + Prometheus), alerts |
| `ml/data/` | Dữ liệu tải về. **Không vào git** (đã có trong `.gitignore`) |

## 3. Đã chốt (không đề xuất lại)

- **Bài toán:** tìm sản phẩm Amazon Electronics bằng ảnh chụp hoặc mô tả chữ. Trả về top-20 thẻ, bấm vào thì mở `amazon.com/dp/<parent_asin>`.
- **Dữ liệu:** Amazon Reviews 2023, file `meta_Electronics.jsonl.gz` (1.31 GB, 1.6 triệu sản phẩm). Chỉ dùng học tập, không phát tán lại.
- **Model:** CLIP ViT-B/32. v0 là bản gốc, v1 là bản fine-tune (InfoNCE) trên Colab. Trên VM chạy ONNX int8.
- **Tìm kiếm:** faiss-cpu SQ8 trên vector ghép 1024 chiều `[ảnh | tiêu đề]`. Truy vấn là `[a·u | (1−a)·u]`, dùng hai hệ số riêng `a_photo` / `a_text`, chọn trên tập val. Thông tin sản phẩm nằm trong `catalog.db` (SQLite chỉ đọc).
- **VM:** Nginx → Next.js **static export** (build trên laptop, chép lên VM) + FastAPI. SQLite lưu log, click, feedback. systemd timer chạy job hằng đêm. Prometheus chỉ đo độ trễ, lỗi, RAM.
- **Ảnh:** dataset chỉ có link. Hiển thị bằng link Amazon gốc. Colab tải ảnh một lần, cache 224 px thành shard WebDataset trên Drive. Không dùng object storage.
- **FE:** theo mockup. Mỗi lần chỉ một loại truy vấn (ảnh **hoặc** chữ). Không hiện "% match". Thu nhỏ ảnh ≤ 512 px trên điện thoại trước khi upload.
- **Deploy:** đổi symlink `models/current → v<n>/`. Điều kiện deploy: Recall@10 trên E2 tăng (cận dưới bootstrap CI > 0), E1 không giảm quá 1 điểm, độ trễ và RAM đạt mục tiêu.
- **Đã loại:** độc tính bình luận YouTube, dự đoán YouTube, OCR hóa đơn, phân loại sản phẩm CLIP→LLM, vLLM trong FindIt, vector DB server, Next.js SSR, MinIO/object storage, Grafana/Alertmanager.

## 4. Kế hoạch

Ký hiệu nơi chạy: 💻 laptop · ☁️ Colab · 🖥️ VM.

### D0: khảo sát dữ liệu, chốt catalog và tập đánh giá 💻 (không tốn CU)

| # | Việc | Đầu ra |
|---|---|---|
| D0.1 | Tải `meta_Electronics.jsonl.gz` về `ml/data/raw/` bằng `wget -c` (có resume). Server chậm và từng ngắt giữa chừng, khoảng 1–2 giờ | File 1.31 GB, kiểm tra `gzip -t` |
| D0.2 | `ml/d0_survey.py`: đọc stream → `ml/data/meta.parquet` (chỉ giữ cột cần). Thống kê: % có ảnh `MAIN`, % có giá, phân bố `rating_number`, phân bố danh mục cấp 2–3, độ dài tiêu đề | Bảng số |
| D0.3 | Kiểm tra link sống: lấy ngẫu nhiên 1.000 link ảnh `MAIN` (seed cố định), gửi tối đa 8 request song song, đếm % trả 200 | % link sống |
| D0.4 | Lọc ảnh phụ: gán nhãn tay khoảng 200 ảnh phụ (ảnh chụp thật hay infographic/sơ đồ). Thử CLIP zero-shot ("a photo of a product" vs "an infographic with text") trên laptop CPU, chọn ngưỡng theo nhãn tay | Quy tắc lọc + precision/recall đo trên 200 nhãn |
| D0.5 | Chốt catalog: có `MAIN` sống, có tiêu đề, sắp theo `rating_number`, lấy **200 nghìn** (500 nghìn nếu VM x2) | `catalog.parquet` (cột `id` = id trong index) |
| D0.6 | E1: quy tắc rút gọn tiêu đề (bỏ thương hiệu `store`, bỏ mã model là token có cả chữ và số, giữ khoảng 8 từ đầu). Khoảng 2.000 sản phẩm | `e1.parquet` |
| D0.7 | E2: khoảng 2.000 sản phẩm có ảnh phụ qua bộ lọc D0.4. Ảnh truy vấn không đưa vào index | `e2.parquet` |
| D0.8 | Chia theo `parent_asin`: test = E1 ∪ E2; val khoảng 2.000 (để chọn `a`); còn lại là train. Ghi seed và sha256 của từng file, **đóng băng** | `splits.json` |
| D0.9 | Viết `docs/D0.md` (đủ số liệu); bỏ hết các chỗ "*(chốt ở D0)*" trong `ML-PROBLEM.md` mục 4; tải parquet lên Drive | Hoàn tất D0 |

### D1: baseline CLIP v0 ☁️ (≤ 5 CU)

1. Runtime **CPU**: tải ảnh (`MAIN` + ảnh phụ đã lọc) → resize 224 px → shard WebDataset trên Drive (khoảng 3 GB). Ghi lại % tải lỗi.
2. Runtime **GPU**: embed ảnh và tiêu đề của catalog bằng CLIP v0 → index faiss SQ8.
3. Đo Recall@1, Recall@10, MRR trên E1/E2. Baseline BM25 (SQLite FTS5) cho E1.
4. Chọn `a_photo` / `a_text` trên val (lưới 0..1 bước 0.05).
5. Xuất ONNX int8 (cả hai encoder) + `index_sq8.faiss` + `catalog.db` + `metrics.json` + `card.md` → `models/v0/` trên Drive.
6. Trả lời **Q1**. Nếu VM x2: đo thêm ViT-B/16.

### D2: app v1 trên VM 🖥️💻 (**chờ RAM**)

- API FastAPI:
  - `POST /api/search` (chữ | ảnh | `similar_id`);
  - `POST /api/click`, `POST /api/feedback`;
  - `GET /metrics`.
  
  onnxruntime 2 luồng, một process. Lọc xong còn dưới 20 kết quả thì tìm lại với top-2000.
- FE Next.js static export, dựng theo `docs/design/findit-mockup.html`. Build trên laptop, `scp` lên VM.
- Nginx: thêm route cho FindIt (xem câu hỏi mở 4), Prometheus scrape API.
- Đo độ trễ p95 và RAM đỉnh theo cách của `bench.py`. Trả lời **Q4** (int8 so với fp32 trên E1/E2).

### D3: fine-tune → v1 ☁️ (10–20 CU)
Chạy InfoNCE trên cặp (ảnh, tiêu đề) của tập train, rồi xét theo điều kiện deploy. Đạt thì đổi symlink, có thử rollback. Ghi `card.md`. Trả lời **Q2**.

### D4: vận hành + E3 🖥️
- systemd timer 02:00: tính chỉ số online, backup SQLite, xóa ảnh quá 30 ngày, xuất feedback lên Drive.
- Cảnh báo RAM và lỗi.
- Chụp khoảng 100 ảnh thật, chấm tay Success@5. Trả lời **Q3**.

### D5: người dùng thật (cần S11)
HTTPS, mã mời hoặc Basic Auth, `limit_req`, ô tick cho phép dùng ảnh, nút feedback.

### D6 (mở rộng): tìm bằng ảnh + chữ cùng lúc
Cộng vector ảnh và vector chữ (có trọng số), chuẩn hóa lại. Cần tập đánh giá riêng E4.

## 5. Câu hỏi mở

1. Admin: balloon và tài nguyên mới (đang xử lý). Khi xong: đo lại `free -m`, `nproc`, cập nhật mục 8 của `ML-PROBLEM.md`, chốt catalog 200 nghìn hay 500 nghìn.
2. Admin: forward cổng 443 (cho S11/D5).
3. Colab: mức CU/giờ thật và hạn dùng của 200 CU.
4. **Route Nginx cho FindIt:** Open WebUI đang chiếm `/`. Chọn subpath `/findit/` (Next `basePath`) hay một tên miền hoặc cổng riêng → chốt ở D2.
5. Drive còn trống bao nhiêu? (Cần ≥ 5 GB cho cache ảnh + model.)

## 6. Cách làm việc (cho session mới)

- Trả lời bằng tiếng Việt. Văn phong kỹ thuật đơn giản, ít toán, không LaTeX.
- Đưa lệnh sẵn để dán, **ghi rõ chạy ở đâu** (💻 laptop / 🖥️ VM / ☁️ Colab).
- **Không chạy lệnh ghi vào git** (commit, push…); chỉ đề xuất lệnh và thông điệp commit.
- Lệnh `sudo` hoặc thay đổi bảo mật trên VM: **người dùng tự chạy**. Claude chỉ đọc, `scp`, và chạy thử tạm trong `/tmp` (dọn sau khi xong).
- SSH VM: `ssh -p 1109 phattl@eonsr.ddns.net` (key `~/.ssh/id_ed25519`).
- **Không in API key** của vLLM (`~/.config/llm-serving/env`).
- Số đo ghi kèm: commit, seed, phiên bản catalog, phiên bản model, máy chạy, số CU.

**Câu mở đầu gợi ý cho session mới:**
> Đọc `docs/D-PLAN.md` và `ML-PROBLEM.md`, rồi bắt đầu D0.1–D0.3.
