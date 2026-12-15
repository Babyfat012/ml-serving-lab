# Bài toán Track D: ml-serving-lab, tìm sản phẩm điện tử bằng ảnh chụp hoặc mô tả

> **Đây là nguồn tham chiếu (source of truth) cho Track D.** Mọi bước trong lộ trình đều bám vào file này. Muốn đổi định nghĩa, metric hay ràng buộc nào: sửa file này trước, ghi vào **Nhật ký thay đổi**, rồi mới làm.
>
> Trạng thái: **bản 2 (2026-12-15)**. Các ô ghi *(chốt ở Dx)* là chỗ cố tình để trống, phải đo xong mới điền.
>
> Sơ đồ kiến trúc: [`docs/diagrams/architecture.png`](docs/diagrams/architecture.png)

## 1. Mục tiêu và tiêu chí chọn đề tài

Đề tài phải thỏa 4 tiêu chí:

| Tiêu chí | Cách đáp ứng |
|---|---|
| **Tận dụng VM chạy liên tục** | Web app + API tìm kiếm chạy 24/7 trên VM, **không phụ thuộc laptop**. Job hằng đêm tính chỉ số và backup |
| **Tận dụng GPU Colab** | Embed toàn bộ catalog. Fine-tune CLIP bằng học tương phản trên cặp (ảnh, tiêu đề) |
| **App thật, có FE và UX, người dùng thật** | Web chạy tốt trên điện thoại: chụp ảnh hoặc gõ mô tả → danh sách sản phẩm giống nhất. Người dùng: bạn, đồng nghiệp; mở rộng sau S11 |
| **Dữ liệu lớn, đa dạng, chuẩn từ đầu** | Amazon Reviews 2023, nhóm Electronics: 1.6 triệu sản phẩm, có ảnh, tiêu đề, danh mục. Không cần gán nhãn tay để bắt đầu |

**Mức tham vọng:** vừa phải.
- Một model (CLIP ViT-B/32), một chỗ ML rõ ràng (truy hồi theo vector), không có cascade.
- Track LLM (S0–S11) chạy độc lập, không bắt buộc cho ml-serving-lab.
- **App dùng được trước khi train:** CLIP gốc chưa fine-tune đã tìm được. Fine-tune chỉ là bước cải thiện.

## 2. Phát biểu bài toán

**Tình huống dùng thật:**
- Thấy một món đồ điện tử ngoài đời (tai nghe, chuột, sạc, loa, ốp…) → **chụp ảnh** → xem món đó là gì, giá khoảng bao nhiêu, có món nào tương tự.
- Biết mình cần gì nhưng không biết tên → **gõ mô tả** ("tai nghe chụp tai chống ồn có mic") → danh sách sản phẩm phù hợp.
- Thấy một kết quả gần đúng → bấm **"Tìm món tương tự"** để tìm tiếp từ sản phẩm đó.

**Đầu vào** (một trong ba):
- ảnh (chụp bằng camera hoặc chọn từ máy);
- câu mô tả bằng chữ (tiếng Anh, vì catalog là tiếng Anh);
- mã một sản phẩm trong catalog.

**Đầu ra:** top-K sản phẩm (K = 20), mỗi sản phẩm gồm ảnh chính, tiêu đề, danh mục, giá (nếu có), điểm và số đánh giá, link `amazon.com/dp/<parent_asin>`.

**Cách tìm:**
- Truy vấn được CLIP biến thành vector 512 chiều.
- Đem so cosine với vector của mọi sản phẩm trong catalog.
- Lấy top-K, rồi áp bộ lọc (danh mục, có giá, số sao).

Cách trộn điểm ảnh và điểm chữ của sản phẩm *(hệ số `a` chốt ở bước baseline)*. Cách tính chi tiết: [`docs/search.md`](docs/search.md).

**Câu hỏi cần trả lời bằng số đo:**
- **Q1:** CLIP gốc tìm tốt tới đâu trên catalog Amazon? (mốc)
- **Q2:** Fine-tune trên Colab tăng được bao nhiêu, và tốn bao nhiêu CU?
- **Q3:** Ảnh người dùng chụp bằng điện thoại kém hơn ảnh studio của Amazon bao nhiêu? (khoảng cách giữa dữ liệu train và dữ liệu thật)
- **Q4:** Lượng tử hóa int8 trên VM làm mất bao nhiêu chất lượng tìm kiếm?

## 3. Ứng dụng và UX

**Stack FE: Next.js (App Router) + TypeScript + Tailwind, build ở chế độ static export** (`output: 'export'`).
- Build trên laptop ra thư mục `out/` (HTML/JS/CSS tĩnh), `scp` lên VM, Nginx phục vụ trực tiếp.
- **Không chạy Node server (SSR) trên VM**: app không cần SEO hay render phía server, mọi dữ liệu đến từ API ml-serving-lab. Một Next.js server sẽ tốn thêm khoảng 100–200 MB RAM trên VM vốn đã chật (mục 8).
- Lợi ích so với HTML + JS thuần: component, TypeScript, routing, dễ làm UX tốt (skeleton, trạng thái lỗi, responsive).
- Icon và font đóng gói cùng app (`lucide-react`, `next/font`), không tải từ CDN lúc chạy.
- **Thu nhỏ ảnh ngay trên điện thoại trước khi gửi** (cạnh dài ≤ 512 px, JPEG): khoảng 50 KB thay vì 3–12 MB ảnh gốc. Thiếu bước này thì riêng thời gian upload qua 4G đã vượt mục tiêu 2 s. API vẫn tự resize lại, không tin ảnh từ client.

**Thiết kế gốc:** [`docs/design/mockup.html`](docs/design/mockup.html). Bản phác thảo bằng Google Stitch, đã sửa theo đặc tả này. Bảng màu, font và khoảng cách trong `tailwind.config` của mockup chép thẳng sang app. Xem trạng thái: thêm `?state=loading` hoặc `?state=error` vào URL.

Những chỗ đã sửa so với bản Stitch:

| Chỗ | Đã sửa thành | Lý do |
|---|---|---|
| Nhãn "96% match" | Chỉ còn nhãn "Top match" ở kết quả đầu | Điểm cosine không phải phần trăm (giữa ảnh và chữ thường chỉ 0.2–0.35) |
| Truy vấn ảnh + chữ cùng lúc | Bản đầu: **mỗi lần một loại**. Chọn ảnh thì xóa chữ, gõ chữ thì bỏ ảnh | Chưa có tập đánh giá cho kiểu ghép. Để mở rộng sau (mục 11, bước tìm ảnh + chữ) |
| "Embedded locally" | "Processed on our server · photo not stored by default" | CLIP chạy trên VM, không chạy trong trình duyệt |
| Thẻ không bấm được | Tiêu đề là link tới `amazon.com/dp/<parent_asin>`, ghi nhận click | Cần để đo CTR |
| Ô chọn ảnh | Thêm `capture="environment"` | Điện thoại mở thẳng camera sau |
| Hộp thoại ảnh | Thêm ô tick "cho phép giữ ảnh", mặc định không tick | Quy tắc quyền riêng tư bên dưới |
| Giá | Món không có giá hiện "Price unavailable". Lọc "Any" vẫn giữ, lọc theo khoảng giá thì loại | Nhiều sản phẩm thiếu giá |
| Trạng thái | Thêm khung xương lúc đang tìm và thông báo lỗi có nút thử lại | Mockup chỉ có trạng thái rỗng |

**Giao diện, ưu tiên điện thoại:**

| Màn hình | Nội dung |
|---|---|
| **Trang chủ** | Nút lớn **📷 Chụp ảnh** (`<input type="file" accept="image/*" capture>`), ô **gõ mô tả**, vài ví dụ gợi ý |
| **Kết quả** | Ô truy vấn hiện tại (ảnh thu nhỏ hoặc chữ). Lưới thẻ sản phẩm: ảnh, tiêu đề 2 dòng, giá, ★. Bộ lọc: danh mục, khoảng giá, ★ ≥ 4 / 4.5. Ô độ trễ (ms) |
| **Thẻ sản phẩm** | Bấm vào thì mở trang Amazon (đếm click). Có nút **"Tìm món tương tự"**, nút **👍 Đúng món này / 👎 Không liên quan** |
| **Trạng thái** | Đang tìm: khung xương (skeleton). Không có kết quả tốt: gợi ý chụp lại gần hơn, đủ sáng. Lỗi: thông báo rõ ràng, không treo |

**Mục tiêu UX:**
- Từ lúc bấm chụp tới lúc thấy kết quả **≤ 2 s** trên 4G *(chốt ở bước dựng app bằng số đo)*.
- Dùng được bằng một tay.
- Không cần đăng nhập ở giai đoạn đầu.

**Truy cập:**
- Trước S11: chỉ qua `ssh -L`.
- Sau S11: HTTPS + Nginx Basic Auth hoặc mã mời, để giới hạn người dùng và tránh bị lạm dụng.

**Quyền riêng tư:**
- Ảnh người dùng **không được lưu mặc định**: chỉ lưu vector và log.
- Chỉ lưu ảnh (thu nhỏ 224 px) khi người dùng **tự tick "Cho phép dùng ảnh để cải thiện"**. Giữ 30 ngày rồi xóa.

## 4. Dữ liệu

**Nguồn:** Amazon Reviews 2023 (McAuley Lab, UCSD). Trích dẫn: Hou et al., arXiv:2403.03952 (2024).
- **License không ghi rõ** (chỉ "Copyright © 2024, McAuley Lab") → chỉ dùng học tập và nghiên cứu cá nhân.
- **Không phát tán lại** dữ liệu hay vector.
- App **hiển thị ảnh bằng link gốc** của Amazon, không lưu ảnh.

**Đã xác nhận** (trang chính thức + Hugging Face):
- Electronics: 1.6 triệu sản phẩm, file `meta_Electronics.jsonl.gz` 1.31 GB.
- Trường dữ liệu: `title`, `categories`, `images` (cỡ `thumb` / `large` / `hi_res`, kèm `variant`: `MAIN`, `PT01`…), `price`, `average_rating`, `rating_number`, `store`, `parent_asin`.

**Nhìn thử 20.000 sản phẩm đầu file (2026-12-15; chưa phải mẫu ngẫu nhiên):**
- `categories` không rỗng: **92.9%**.
- Có ảnh `MAIN` + ít nhất 1 ảnh phụ: **84.1%**.
- `price` rỗng: 3/5 mẫu xem tay.
- **Ảnh phụ thường là ảnh chú thích, sơ đồ kích thước, có chữ**, không giống ảnh người dùng tự chụp. Ảnh `MAIN` đôi khi là ảnh ghép.

**Đo trên toàn bộ file (2026-12-15, chi tiết ở [`docs/data-prep.md`](docs/data-prep.md)):**
- 1 610 012 sản phẩm. Có MAIN + tiêu đề 99.9%. Có giá **32.7%**. Có danh mục 92.0%.
- Link ảnh MAIN còn sống: **1 000/1 000** (mẫu ngẫu nhiên, seed 0).
- Ảnh phụ: **45%** là infographic (200 ảnh gán nhãn tay).

**Catalog** (đã chốt):
- **200 000** sản phẩm có ảnh `MAIN` và tiêu đề, sắp theo `rating_number` giảm dần (sản phẩm cuối có 148 đánh giá). 51.4% có giá. `id` = vị trí trong index. 500 nghìn nếu VM được nâng x2 (`build_eval_sets.py --size 500000`).
- Giới hạn bởi RAM VM: mỗi sản phẩm có **2 vector** (ảnh + tiêu đề). Lưu bằng **faiss int8 (SQ8)**: 200 nghìn × 1024 byte ≈ **196 MiB**. (Đo 2026-12-15: numpy fp32 tốn 782 MiB, quá RAM; numpy fp16 mất 339 ms/truy vấn, quá chậm.)
- Ưu tiên sản phẩm có nhiều đánh giá (là hàng người ta thật sự mua).

**Ba tập đánh giá, đóng băng sau bước chuẩn bị dữ liệu** (trừ E3 làm ở bước vận hành):

| Tập | Truy vấn | Đáp án | Đo cái gì |
|---|---|---|---|
| **E1: chữ → sản phẩm** | Tiêu đề rút gọn của sản phẩm (bỏ thương hiệu và mã model) (bỏ `store`, bỏ token vừa có chữ vừa có số, giữ 8 từ đầu, bỏ từ nối ở cuối; 2 000 câu) | Đúng sản phẩm đó | Tìm bằng mô tả |
| **E2: ảnh → sản phẩm** | Một ảnh phụ **đã lọc**, bỏ ảnh sơ đồ/nhiều chữ (linear probe trên vector CLIP, ngưỡng 0.998; 2 000 ảnh, kiểm tay 200 ảnh còn 2% infographic). Ảnh truy vấn không nằm trong index | Đúng sản phẩm đó | Tìm bằng ảnh, trong điều kiện ảnh đẹp |
| **E3: ảnh thật** | **~100 ảnh tự chụp** đồ điện tử thật bằng điện thoại | Người chấm tay: top-5 có món **đúng loại** không | Khoảng cách giữa ảnh studio và ảnh thật (Q3) |

**Chia cho fine-tune:**
- Chia theo **sản phẩm** (`parent_asin`), seed cố định.
- Sản phẩm thuộc E1/E2 **không bao giờ** xuất hiện trong dữ liệu train.
- Chúng vẫn nằm trong index, như ngoài thực tế.

**Lưu trữ:**
- Không lưu ảnh catalog.
- Dữ liệu, vector, model nằm trong `ml-serving/data/` (không vào git) và Google Drive (cho Colab).

## 5. Model

| Phiên bản | Mô tả | Chạy ở |
|---|---|---|
| **v0** | CLIP ViT-B/32 gốc (OpenAI), không train | Colab embed catalog; VM nhúng truy vấn |
| **v1** | Fine-tune học tương phản trên cặp (`MAIN`, tiêu đề) + (ảnh phụ đã lọc, tiêu đề) của sản phẩm train | Colab |

**Đóng gói cho VM:** xuất ONNX, lượng tử hóa int8 cả hai nhánh ảnh và chữ.
- Đã đo bản gốc int8 trên VM: **56 ms/ảnh, RAM đỉnh 284 MiB**.

**Kho model (model registry):** đơn giản, không dùng MLflow.
- Mỗi phiên bản một thư mục `models/v<n>/` gồm `model_int8.onnx`, `index_sq8.faiss`, **`catalog.db`**, `metrics.json`, `card.md` (dữ liệu, seed, CU đã dùng).
- `catalog.db`: SQLite chỉ đọc, mỗi dòng một sản phẩm (id trong index, `parent_asin`, tiêu đề, danh mục, giá, ★, link ảnh MAIN). faiss chỉ trả về id và điểm, API tra 20 dòng này để dựng thẻ kết quả. Nằm trên disk nên gần như không tốn RAM. Đi cùng index để id luôn khớp.
- **Deploy** = đổi symlink `models/current` + reload API.
- **Rollback** = đổi symlink về bản cũ.

**Điều kiện deploy bản mới:**
- **E2 Recall@10 tăng**;
- **E1 Recall@10 không giảm quá 1 điểm**;
- độ trễ và RAM trên VM vẫn đạt.

## 6. Metric

**Offline** (trên E1/E2):
- **Recall@1, Recall@10, MRR**.
- E3: **Success@5** (người chấm).

**Hệ thống** (đo bằng phương pháp `bench.py`, chốt ở bước dựng app):

| Metric | Mục tiêu ban đầu |
|---|---|
| Độ trễ API p95, truy vấn chữ | ≤ 300 ms |
| Độ trễ API p95, truy vấn ảnh (không tính upload) | ≤ 500 ms |
| RAM đỉnh của API trên VM | ≤ 600 MiB |
| Uptime | Chạy được khi laptop tắt (luôn luôn) |

**Online** (từ log SQLite, tính hằng đêm):
- số lượt tìm và người dùng mỗi ngày;
- **tỉ lệ có click** (CTR);
- % lượt tìm không ai bấm;
- tỉ lệ 👍 / 👎;
- vị trí trung bình của kết quả được bấm.

**Baseline phải vượt:** tìm từ khóa BM25 trên tiêu đề (cho truy vấn chữ). CLIP v0 phải vượt BM25 trên E1, nếu không thì phải trộn hai điểm.

## 7. Kiến trúc

Sơ đồ: [`docs/diagrams/architecture.png`](docs/diagrams/architecture.png)

| Máy | Vai trò | Chạy gì |
|---|---|---|
| **VM test-vm** (luôn bật) | Phục vụ người dùng | Nginx (S8, đã có) → **web Next.js (static export)** + **API ml-serving-lab** (FastAPI + onnxruntime + **faiss-cpu SQ8**, tra thông tin sản phẩm trong `catalog.db`). **SQLite** (log truy vấn, click, feedback). **Job hằng đêm** (systemd timer): chỉ số online, backup SQLite, xóa ảnh quá 30 ngày. **Prometheus** (S10, đã có): độ trễ, lỗi, RAM của API + cảnh báo |
| **Colab Pro** | Mọi việc cần GPU | Tải ảnh → embed catalog; fine-tune; đánh giá E1/E2; xuất ONNX int8 → `models/v<n>/` trên Google Drive |
| **Laptop** | Phát triển, khảo sát | Khảo sát dữ liệu, viết code, **build FE** (`next build`), kéo model từ Drive rồi `scp` FE + model lên VM. **Không cần bật** để app chạy |

**Dùng lại từ track S:**
- Nginx + bench-mode (S8);
- Prometheus + cách đặt cảnh báo (S10);
- phương pháp đo độ trễ của `bench.py` (S2–S4);
- bảo mật VM (S5);
- HTTPS và mở cho người dùng (S11).

**Vòng dữ liệu:**
- Log và feedback 👍/👎 kèm ảnh được người dùng cho phép → xuất định kỳ lên Drive.
- Thành truy vấn khó cho E3 và dữ liệu cho lần fine-tune sau.

## 8. Tài nguyên (đã đo 2026-12-14)

- **VM:**
  - 2 vCPU QEMU (AVX2), 26 GB disk trống.
  - RAM: được cấp 4096 MiB nhưng có **virtio_balloon**; Linux chỉ thấy 2188–2523 MB, còn trống khoảng 820 MB.
  - Ước tính ml-serving-lab dùng: model int8 284 MiB + vector catalog SQ8 ≤ 196 MiB + FastAPI khoảng 80 MB → **khoảng 560 MiB**. Vừa, nhưng sát.
  - **Đo lại 2026-12-15:** Linux chỉ còn thấy **2050 MB**, trống **687 MB** (balloon thu thêm). Open WebUI chiếm khoảng 680 MB, Prometheus ×2 khoảng 145 MB, enodia 62 MB, dockerd 54 MB. Thêm ml-serving-lab 560 MiB thì chỉ còn khoảng 100 MB, **dưới ngưỡng cảnh báo 300 MB** → hiện tại **chưa đủ chỗ** cho cả Open WebUI lẫn ml-serving-lab. Phải chốt một trong ba trước bước dựng app: admin đặt mức balloon tối thiểu, hoặc chỉ bật Open WebUI khi cần, hoặc giảm catalog/model.
- **Colab:**
  - 200 CU.
  - Ước tính: embed 200 nghìn sản phẩm khoảng 2 CU; fine-tune khoảng 10–20 CU.
  - **Trần cho Track D: 40 CU.**
  - Mức CU/giờ thật kiểm tra trong bảng Resources của Colab.
  - Tải và resize ảnh làm trên **runtime CPU** (hoặc laptop), không làm trên runtime GPU: việc này chờ mạng là chính, chạy trên GPU chỉ phí CU. GPU chỉ bật lúc embed và fine-tune.
  - Cache ảnh 224 px trên Google Drive: 200 nghìn ảnh khoảng 3 GB. Drive miễn phí có 15 GB, nên catalog lớn hơn khoảng 800 nghìn món thì không cache hết được.
- **Laptop:** 12 CPU, 14 GiB RAM, 72 GB disk trống. GPU dành cho vLLM, không dùng cho ml-serving-lab.

**Kịch bản VM x2 (4 vCPU, 8 GiB):** kiến trúc giữ nguyên, chỉ đổi tham số.

| Tham số | Hiện tại (2 vCPU, ~2 GB thấy được) | VM x2 |
|---|---|---|
| Chạy chung Open WebUI + ml-serving-lab + Prometheus | ❌ Thiếu khoảng 200 MB so với ngưỡng an toàn | ✅ Dư vài GB |
| Catalog | ≤ 200 nghìn | **500 nghìn** (index SQ8 khoảng 0.5 GB). Trần thật nằm ở Colab/Drive (tải ảnh, cache), không phải ở VM |
| Model trên VM | CLIP B/32 int8 (Q4 phải trả lời) | Được chọn fp32 (đỉnh khoảng 766 MiB) nếu int8 mất chất lượng. Có thể thử model lớn hơn (ví dụ ViT-B/16) cho truy vấn, *đo ở bước baseline* |
| Nhiều người dùng cùng lúc | Khoảng 1–2 truy vấn ảnh song song | Khoảng 2–4. Một process, chạy song song bằng thread, không nhân bản model |
| Không đổi | Colab 40 CU, Drive 15 GB, đường mạng, dữ liệu, license | |

Điều kiện: **thêm 4 GiB chỉ có ích khi balloon không thu lại**. Đề nghị admin cấp RAM cố định, hoặc đặt mức tối thiểu, có giá trị hơn tăng con số danh nghĩa.

## 9. Rủi ro

| Rủi ro | Xử lý |
|---|---|
| RAM VM bị balloon thu hồi thêm → OOM (**đã xảy ra:** 2.5 GB → 2.05 GB) | Hỏi admin đặt mức tối thiểu ≥ 3 GiB. Cảnh báo Prometheus khi `MemAvailable` < 300 MB. Giảm catalog hoặc tắt Open WebUI nếu cần |
| Link ảnh Amazon chết (catalog hoặc lúc hiển thị) | Bước chuẩn bị dữ liệu đo tỉ lệ. Catalog chỉ giữ sản phẩm có ảnh tải được. FE có ảnh dự phòng |
| Ảnh phụ không giống ảnh thật → E2 lạc quan giả | Lọc ảnh phụ ở bước chuẩn bị dữ liệu. E3 (ảnh tự chụp) là thước đo thật |
| Món người dùng chụp không có trong catalog (catalog cũ, 2023) | Định nghĩa thành công là "đúng loại", không phải "đúng món". UI nói rõ "sản phẩm tương tự" |
| Giá lỗi thời (thời điểm crawl) | UI ghi "giá tham khảo"; ẩn khi rỗng |
| License không rõ | Chỉ học tập, không thương mại, không phát tán dữ liệu |
| Người lạ lạm dụng sau S11 | Basic Auth hoặc mã mời, `limit_req` của Nginx |

## 10. Ngoài phạm vi

- Không crawl web, không cập nhật catalog liên tục (catalog cố định theo phiên bản).
- Không dùng vector DB server (Qdrant, Milvus…). **faiss-cpu** chạy ngay trong process API là đủ cho ≤ 200 nghìn sản phẩm: 8.3 ms/truy vấn trên laptop với 2 luồng.
- Không dùng LLM trong ml-serving-lab. (Ý tưởng sau này: tool tìm sản phẩm cho Open WebUI.)
- Không làm app native. Web chạy trên điện thoại là đủ.
- Không chạy Next.js ở chế độ server (SSR) trên VM.
- Không train từ đầu, không dùng model lớn hơn ViT-B/32 khi chưa chứng minh được là cần.

## 11. Lộ trình

| Phase | Làm gì | Xong khi |
|---|---|---|
| **Chuẩn bị dữ liệu** | Tải `meta_Electronics`. Đo: % có ảnh MAIN, % link sống (mẫu 1.000), % có giá, phân phối danh mục, ảnh phụ có chữ/sơ đồ. **Chốt catalog, cách rút gọn tiêu đề (E1), cách lọc ảnh phụ (E2); đóng băng E1/E2** | `docs/data-prep.md` đủ số; mục 4 hết *(chốt khi chuẩn bị dữ liệu)* |
| **Baseline** | Colab: embed catalog bằng CLIP v0, đo E1/E2 + baseline BM25. Chốt cách trộn điểm ảnh/chữ. Trả lời **Q1** | Bảng Recall@K; `models/v0/` trên Drive; số CU |
| **Dựng app** | **App trên VM:** API + FE + SQLite + metric Prometheus, sau Nginx. Đo độ trễ và RAM, trả lời **Q4** | Bạn dùng được trên điện thoại qua `ssh -L`; đạt mục tiêu ở mục 6 |
| **Fine-tune** | Colab: fine-tune → v1, so với v0 theo điều kiện deploy. Deploy hoặc giữ nguyên, có ghi lý do. Trả lời **Q2** | `models/v1/card.md` + quyết định; rollback thử được |
| **Vận hành** | Vận hành: job hằng đêm, backup, cảnh báo RAM/lỗi. Chụp E3 (~100 ảnh), chấm tay. Trả lời **Q3** | Success@5 trên E3; đồ thị chỉ số online |
| **Mở cho người dùng** | Người dùng thật (cần S11): HTTPS, mã mời, tick cho phép dùng ảnh, nút feedback. Xuất dữ liệu cho lần fine-tune sau | Có người ngoài bạn dùng; có dữ liệu feedback đầu tiên |
| **Tìm ảnh + chữ** *(mở rộng, làm nếu kịp)* | **Tìm bằng ảnh + chữ cùng lúc**, ví dụ ảnh tai nghe + "matte black". Cách thử đơn giản nhất: cộng vector ảnh và vector chữ của truy vấn (có trọng số), chuẩn hóa lại, rồi tìm như thường. Cần tập đánh giá riêng (E4): ảnh một sản phẩm + mô tả một biến thể khác của nó | Recall@10 trên E4 cao hơn hẳn khi chỉ dùng ảnh hoặc chỉ dùng chữ |

## 12. Quy tắc

- **E1/E2 đóng băng sau bước chuẩn bị dữ liệu.** Chọn model và tham số trên tập val (tách riêng từ sản phẩm train). E1/E2/E3 chỉ dùng để báo cáo.
- Mỗi phase có `docs/D<n>.md` với mục **Kết quả**, giống track S.
- Số đo ghi kèm: commit, seed, phiên bản catalog, phiên bản model, máy chạy, số CU.
- Mọi thứ của Track D nằm trong `ml-serving/`: `scripts/` (khảo sát, chuẩn bị dữ liệu), sau này thêm `notebooks/` (Colab), `api/`, `web/`. Dữ liệu trong `ml-serving/data/`, không vào git.
- Claude viết code, đo đạc, vẽ biểu đồ. Bạn đọc hiểu, chạy, quyết định ở các điểm *(chốt ở Dx)*.

## 13. Câu hỏi mở

- [ ] Admin: mức balloon tối thiểu của test-vm? Có đặt cố định 4 GiB được không?
- [ ] Admin: forward cổng 443 cho S11 (cần cho bước mở cho người dùng).
- [ ] Colab: mức CU/giờ thật và hạn dùng của 200 CU.
- [ ] Route Nginx cho ml-serving-lab: Open WebUI đang chiếm `/` → subpath `/ml-serving-lab/` (Next `basePath`) hay tên miền/cổng riêng? Chốt ở bước dựng app.
- [ ] Google Drive còn trống ≥ 5 GB (cache ảnh + model)?

## 14. Nhật ký thay đổi

- 2026-12-15: Bỏ tên riêng "FindIt", app gọi là **ml-serving-lab** (trùng tên repo). Đổi tên file `findit-architecture.*` → `architecture.*`, `findit-mockup.html` → `mockup.html`; subpath Nginx dự kiến `/ml-serving-lab/`.
- 2026-12-15: Chốt dữ liệu: catalog 200 000 sản phẩm theo số đánh giá; E1 rút gọn tiêu đề; E2 lọc ảnh phụ bằng linear probe (AUC 0.955 so với zero-shot 0.861), ngưỡng 0.998; chia train 194 000 / val 2 000 / test 4 000. Thêm số đo toàn bộ file vào mục 4.
- 2026-12-15: Bỏ mã bước (D0…D6, D0.1…) trong mọi doc của Track D, gọi bằng tên bước: chuẩn bị dữ liệu, baseline, dựng app, fine-tune, vận hành, mở cho người dùng, tìm ảnh + chữ.
- 2026-12-15: Sắp xếp lại repo: file này đổi tên từ `ML-PROBLEM.md` thành `ml-serving/SPEC.md`. Mọi thứ của Track D chuyển vào `ml-serving/` (`PLAN.md`, `scripts/`, `data/`, `docs/`); `ml/README.md` thành `docs/search.md`. Nội dung đặc tả không đổi.
- 2026-12-15: Rà soát tài nguyên: VM chỉ còn thấy 2050 MB, trống 687 MB, không đủ chạy chung Open WebUI + ml-serving-lab. Thêm kịch bản VM x2. Thu nhỏ ảnh trên điện thoại trước khi upload. Tải ảnh trên runtime CPU. Lọc xong thiếu kết quả thì tìm lại với top-2000.
- 2026-12-15: Thêm thiết kế gốc `docs/design/mockup.html` (Google Stitch, đã sửa: bỏ "% match", mỗi lần một loại truy vấn, link Amazon, mở camera, ô tick cho phép giữ ảnh, sản phẩm thiếu giá, trạng thái đang tải/lỗi). Thêm `catalog.db` vào `models/v<n>/`. Thêm bước mở rộng: tìm bằng ảnh + chữ cùng lúc. Ô "Amazon image CDN" trong sơ đồ đổi thành "Product image URLs": dataset chỉ có link ảnh.
- 2026-12-15: Sửa ước tính RAM: mỗi sản phẩm có 2 vector, không phải 1. Đo thì thấy numpy fp32 tốn 782 MiB, numpy fp16 chậm 339 ms → chuyển sang **faiss SQ8** (196 MiB, 8.3 ms). Ghép 2 vector thành 1 vector 1024 chiều để trộn điểm chính xác bằng một index (xem `docs/search.md`).
- 2026-12-15: FE đổi từ HTML + JS thuần sang **Next.js static export** (UX tốt hơn, không tốn RAM VM). Prometheus chỉ lo số đo vận hành (độ trễ, lỗi, RAM, cảnh báo); chỉ số online (CTR, tỉ lệ like) tính từ SQLite, không đẩy vào Prometheus. Sơ đồ bỏ ô Track S (không liên quan ml-serving-lab).
- 2026-12-15: **Bản 2.** Đổi đề tài từ "phân loại danh mục cascade CLIP → LLM" sang **ml-serving-lab, tìm sản phẩm bằng ảnh/mô tả**, theo 4 tiêu chí: VM chạy liên tục, GPU Colab, app thật có FE/UX, dữ liệu như cũ. Bỏ cascade và quét τ (tham vọng quá, không tạo giá trị cho người dùng). Sau khi xem 5 mẫu: thêm bước lọc ảnh phụ và tập E3 ảnh tự chụp.
- 2026-12-14: Bản 1, phân loại danh mục cascade (đã thay).
