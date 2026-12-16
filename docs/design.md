# ShopSense AI: thiết kế và lộ trình

**Đây là nguồn chuẩn duy nhất của repo**: bài toán, kiến trúc, cách đo, các quyết định và lộ trình. [README](../README.md) là trang giới thiệu bằng tiếng Anh cho người ngoài và phải khớp với file này. Các tài liệu khác trong `docs/` chỉ giải thích chi tiết từng phần. Muốn đổi điều gì: sửa file này trước, ghi vào [Nhật ký thay đổi](#20-nhật-ký-thay-đổi), rồi mới làm.

> **Trạng thái (2026-12-16):** thiết kế đang chờ duyệt; đang ở bước **chuẩn hóa repo** (xem [Lộ trình](#12-lộ-trình)). Những chỗ ghi **(chốt sau khi đo)** là cố tình để trống, phải có số đo mới điền được.

## Mục lục

1. [ShopSense AI là gì](#1-shopsense-ai-là-gì)
2. [Mục tiêu](#2-mục-tiêu)
3. [Người dùng và bài toán](#3-người-dùng-và-bài-toán)
4. [Kiến trúc hệ thống](#4-kiến-trúc-hệ-thống)
5. [Dữ liệu](#5-dữ-liệu)
6. [Phần ML](#6-phần-ml)
7. [Phần LLM](#7-phần-llm)
8. [Quản lý model và deploy](#8-quản-lý-model-và-deploy)
9. [Serving và tài nguyên VM](#9-serving-và-tài-nguyên-vm)
10. [Giám sát và vòng dữ liệu](#10-giám-sát-và-vòng-dữ-liệu)
11. [Đã làm được](#11-đã-làm-được)
12. [Lộ trình](#12-lộ-trình)
13. [Câu hỏi mở](#13-câu-hỏi-mở)
14. [Ngoài phạm vi](#14-ngoài-phạm-vi)
15. [Quyết định đã đổi so với trước](#15-quyết-định-đã-đổi-so-với-trước)
16. [Cấu trúc repo](#16-cấu-trúc-repo)
17. [Bản đồ tài liệu](#17-bản-đồ-tài-liệu)
18. [Chạy thử](#18-chạy-thử)
19. [Quy ước](#19-quy-ước)
20. [Nhật ký thay đổi](#20-nhật-ký-thay-đổi)

## 1. ShopSense AI là gì

Một web app giúp người mua **tìm và chọn hàng** trên một sàn thương mại điện tử, kể cả khi họ chưa biết chính xác mình cần gì.

| Cách dùng | Ví dụ | Phần nào làm |
|---|---|---|
| 📷 **Chụp ảnh** | Chụp cái bình giữ nhiệt của bạn → các món giống nhất, kèm giá và số sao | ML: CLIP tìm bằng ảnh |
| 🔎 **Gõ tìm** (tiếng Việt hoặc tiếng Anh) | "tai nghe chống ồn giá rẻ" → LLM viết lại thành "cheap noise cancelling headphones" → tìm | LLM viết lại câu, ML tìm và xếp hạng |
| ➕ **Gợi ý** | Xem một máy ảnh → "người xem món này cũng quan tâm: ống kính, thẻ nhớ, túi máy ảnh" | ML: hệ gợi ý |
| 📝 **Tóm tắt review** | Trang sản phẩm có 52 000 review → *"Ưu: chống ồn tốt, pin 30 giờ. Nhược: mic kém khi ra đường."* | LLM tóm tắt, làm sẵn trên Colab |

**Mục đích học tập, phi thương mại.** Dữ liệu là dataset công khai [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/). App ghi rõ nguồn và mục đích học tập, và mỗi món có link về Amazon. Nếu bị yêu cầu gỡ thì gỡ.

## 2. Mục tiêu

1. **Một sản phẩm thật, mở công khai**, chạy 24/7 trên VM sẵn có (2 vCPU, 8 GB RAM). Mục đích là tận dụng hết con VM đang rảnh này. Càng nhiều người dùng càng tốt.
2. **Có cả ML lẫn LLM**, mỗi phần là một bài toán thật và có số đo. Repo thể hiện ba mảng:
   - **ML Engineer:** làm ra model từ dữ liệu (fine-tune CLIP, reranker, recommender), đánh giá chặt, deploy theo số đo.
   - **AI Engineer:** ráp LLM có sẵn thành tính năng (viết lại câu tìm, tóm tắt review).
   - **MLOps / serving:** phục vụ model trên phần cứng nhỏ, giám sát, deploy và quay lại bản cũ.
3. **Hiểu được kiến thức đằng sau từng phần.** Mỗi phần có tài liệu giải thích cho người mới, bắt đầu bằng ví dụ cụ thể.

**Thời gian:** mốc mềm 2 tuần. Không chạy theo mốc: xong sớm hay muộn đều được.

## 3. Người dùng và bài toán

**Người dùng chủ yếu là người Việt, gõ tiếng Việt.** Catalog thì toàn tiếng Anh, và CLIP chỉ hiểu tiếng Anh. Vì vậy câu tìm phải được viết lại trước khi tìm.

**Người mua thường không biết chính xác mình cần gì.** Họ gõ chung chung ("loa nghe nhạc ngoài trời"), hiếm khi gõ đúng tên món. Thiết kế đi theo nhận xét này:
- Đề chấm chính cho tìm bằng chữ là **câu chung chung**, không phải tên món ([mục 6.1](#61-tìm-kiếm-clip--qdrant)).
- Có **gợi ý** để người dùng đi tiếp từ món đang xem.
- Có **tóm tắt review** để giúp họ chọn giữa các món.

## 4. Kiến trúc hệ thống

### Hai máy, mỗi máy một vai trò

| Máy | Cấu hình | Bật | Vai trò |
|---|---|---|---|
| 🖥️ **VM** | 2 vCPU (admin báo 4, máy mới thấy 2), 8 GB RAM, 25 GB SSD trống, không GPU | **24/7** | **Phục vụ người dùng.** Chạy script tải và lọc dữ liệu khi chưa có người dùng |
| ☁️ **Colab** | GPU mạnh, tốn CU | Khi bạn mở, tự tắt sau vài giờ | Mọi việc cần GPU: train, tính vector CLIP cho cả cửa hàng, tóm tắt review bằng vLLM |
| Google Drive | 5 TB | | Chứa file lớn giữa các máy: dữ liệu đã lọc, vector, model |

💻 **Laptop** chỉ là máy bạn viết code và chép file (D2, D3, M4). Hệ thống đang chạy **không phụ thuộc vào laptop**: tắt laptop thì mọi tính năng vẫn chạy.

### Sơ đồ

[![Kiến trúc ShopSense AI: VM ở giữa (Nginx, API, llama.cpp, Qdrant, SQLite, MLflow, Prometheus, Grafana, Deployer), bên trái là pipeline train 6 bước trên Colab, Drive và job tóm tắt review trên Colab; mũi tên tô màu theo luồng và đánh số thứ tự](diagrams/architecture.png)](diagrams/architecture.png)

**Cách đọc:**
- Mỗi hộp là một service. Chữ trong sơ đồ bằng tiếng Anh để dùng chung cho README.
- Màu mũi tên cho biết luồng: (S) tìm kiếm, (R) gợi ý, (D) chuẩn bị dữ liệu, (M) train và model, (P) đưa lên `production` và quay lại bản cũ, (B) tóm tắt review, (O) giám sát, (F) vòng dữ liệu.
- Số đi kèm là thứ tự trong luồng. Ví dụ một lượt tìm đi qua S1 → S2 → S3 → S4.
- Mũi tên chỉ chiều đi của **request hoặc file**. Câu trả lời đi ngược lại đúng đường đó, không vẽ riêng.
- Mũi tên nét chấm là **quyết định của người**, không chở dữ liệu. Chỉ có một: bạn đổi alias `production` (P1).
- Khung Colab trên vẽ **pipeline train 6 bước** ([mục 8](#8-quản-lý-model-và-deploy)). Khung Colab dưới là job **tóm tắt review** ([mục 7](#7-phần-llm)).
- Web không có ô riêng: Next.js được build sẵn thành file tĩnh, Nginx gửi thẳng cho trình duyệt.

Sửa sơ đồ: mở [`diagrams/architecture.excalidraw`](diagrams/architecture.excalidraw) trên [excalidraw.com](https://excalidraw.com), sửa xong thì xuất lại `architecture.png`.

### Một lượt tìm bằng chữ

```
Người dùng gõ "tai nghe chống ồn giá rẻ"
  → POST /search
  1. llama.cpp viết lại câu      → "cheap noise cancelling headphones" (quá 1 giây thì dùng câu gốc)
  2. CLIP (chữ) trên onnxruntime → 1 vector
  3. Qdrant lấy 500 món gần nhất, lọc giá và danh mục ngay trong lúc tìm
  4. reranker xếp lại 500 món    → giữ 20
  ← 20 sản phẩm: ảnh, tên, giá, số sao, link Amazon
```

- **Tìm bằng ảnh:** bỏ bước 1. Bước 2 dùng CLIP phần ảnh. Ảnh được thu nhỏ (cạnh dài ≤ 512 px) ngay trên điện thoại trước khi gửi.
- **Vector của mọi sản phẩm được tính sẵn trên Colab.** VM chỉ tính vector cho câu tìm hoặc ảnh của người dùng.

### Chia việc giữa các máy

| Việc | Ở đâu |
|---|---|
| Tải và lọc dữ liệu ([mục 5](#5-dữ-liệu)) | 🖥️ VM, script chạy **một lần** trong `tmux`, đọc thẳng từ mạng (D1). Bạn chép kết quả về laptop (D2) rồi tự tải lên Drive (D3) |
| Tính vector CLIP cho cả cửa hàng | ☁️ Colab GPU |
| Train: fine-tune CLIP, reranker, recommender | ☁️ Colab |
| Tóm tắt review | ☁️ Colab (vLLM), chạy một lần, làm lại khi đổi catalog |
| Phục vụ người dùng | 🖥️ VM |

## 5. Dữ liệu

**Nguồn:** Amazon Reviews 2023. Dữ liệu **không vào git và không phát tán lại**, kể cả vector.

### Phạm vi: 23 nhóm hàng vật lý

Dataset có 33 nhóm. Bỏ 10 nhóm không phải hàng vật lý, vì tìm bằng ảnh với chúng không có ý nghĩa: Books, Kindle Store, Movies & TV, CDs & Vinyl, Digital Music, Magazine Subscriptions, Gift Cards, Subscription Boxes, Software, Unknown.

### Chọn món cho cửa hàng

| Bước | Làm gì |
|---|---|
| 1 | Đọc thông tin sản phẩm của 23 nhóm (khoảng 18 GB nén), **đọc thẳng từ mạng, không lưu file gốc** |
| 2 | Bỏ món thiếu tên hoặc thiếu ảnh chính |
| 3 | Trong mỗi nhóm, xếp theo **số lượt đánh giá** (`rating_number`) rồi lấy từ trên xuống. **Mỗi nhóm có hạn mức** để nhóm lớn (Home & Kitchen, Clothing) không chiếm hết chỗ |
| 4 | Tổng số món = **mức VM chứa được** ([mục 9](#9-serving-và-tài-nguyên-vm)), dự đoán 3–4 triệu **(chốt sau khi đo)** |

**Vì sao xếp theo số đánh giá:** món ít đánh giá thì số sao không đáng tin, model gợi ý không học được gì từ chúng, và phần lớn hàng được mua nằm ở nhóm đầu (trong Electronics, 12.5% số món nhiều đánh giá nhất chiếm 89% tổng số đánh giá).

**Điểm yếu đã biết:** hàng **mới lên sàn** cũng ít đánh giá nên bị bỏ (bài toán "khởi đầu lạnh", cold start). Repo chấp nhận điểm yếu này.

**Lưu ý:** dataset ghi **lượt đánh giá**, không phải lượt mua. Repo coi một lượt đánh giá là dấu hiệu đã mua.

### Các phần dữ liệu khác

| Dữ liệu | Dùng cho | Giữ lại gì |
|---|---|---|
| Review (khoảng 53 GB nén cho 23 nhóm) | Tóm tắt review | Chỉ review của khoảng 50 nghìn món nhiều review nhất, tối đa 50 review mỗi món, ưu tiên review được bấm "hữu ích" nhiều |
| Lịch sử mua (bộ benchmark `5core/last_out_w_his`) | Train và chấm `recommender` | Giữ nguyên file của 23 nhóm |
| Ảnh sản phẩm | Tính vector CLIP | Không lưu. Dataset chỉ có link ảnh: Colab tải về, tính vector rồi bỏ. App hiển thị ảnh bằng link gốc |

### Chia tập

- Chia **theo sản phẩm**: train / val / test, cố định bằng seed.
- Danh sách mã sản phẩm của mỗi tập được **đóng băng bằng sha256**. Món trong val và test không bao giờ được dùng để train.

## 6. Phần ML

Mọi model đều đi theo cùng một nguyên tắc: **xếp các cách làm thành bậc, từ đơn giản đến phức tạp, chấm trên cùng đề và cùng thước đo. Bậc sau phải thắng bậc trước thì mới dùng.**

### 6.1 Tìm kiếm: CLIP + Qdrant

**Cách tìm:** mỗi sản phẩm có một vector ghép từ vector ảnh và vector tên. Câu tìm (chữ hoặc ảnh) được CLIP biến thành vector rồi đem so. Hai hệ số `a_photo` (khi tìm bằng ảnh) và `a_text` (khi tìm bằng chữ) quyết định ảnh và tên nặng nhẹ bao nhiêu, chọn trên tập val. Chi tiết: [Cách tìm kiếm hoạt động](search.md).

| Bậc | Cách làm |
|---|---|
| 0 | **BM25**: tìm theo từ khóa trong tên. Mốc mà CLIP phải vượt |
| 1 | **CLIP gốc** ViT-B/32 (đo thêm ViT-B/16 để biết model lớn hơn có đáng không) |
| 2 | **CLIP fine-tune** trên Colab, bằng cặp (ảnh, tên) của tập train |

**Đề chấm** (phải làm lại cho cửa hàng 23 nhóm, rồi đóng băng):

| Đề | Câu hỏi | Thế nào là đúng | Số đo |
|---|---|---|---|
| **Đề chữ chung chung** (đề chữ chính) | Tên loại hàng, ví dụ "Portable Bluetooth Speakers", lấy từ danh mục lá có ít nhất 50 món, bỏ các tên quá chung như "Accessories" | Mọi món cùng loại | Precision@10 |
| **Đề ảnh phụ** (đề ảnh chính) | Một ảnh phụ của sản phẩm (ảnh chụp thật, đã lọc bỏ ảnh bảng thông số, ảnh chữ) | Đúng món đó | Recall@10 |
| **Đề tên món** (phụ) | Tên sản phẩm rút gọn | Đúng món đó | Recall@10, MRR |
| **Đề ảnh tự chụp** | Khoảng 100 ảnh chụp bằng điện thoại | Chấm tay | Recall@10 |

**Ý nghĩa các số đo:**
- **Precision@10:** trong 10 món đầu có bao nhiêu món đúng. Ví dụ 8/10 món là loa bluetooth thì được 0.8.
- **Recall@10:** món cần tìm có nằm trong 10 món đầu không.
- **MRR:** món đúng đứng càng cao thì điểm càng cao (hạng 1 được 1, hạng 2 được 0.5…).
- Mọi số đo kèm **khoảng tin cậy bootstrap**.

**Hạn chế đã biết:** một món có thể thuộc nhiều loại, nên đề chữ chung chung chấm hơi thấp hơn thực tế. Chất lượng thật đo bằng đề ảnh tự chụp và click của người dùng.

### 6.2 Xếp hạng lại: `reranker`

Qdrant lấy ra 500 món. Reranker xếp lại 500 món đó bằng nhiều tín hiệu: độ giống, số sao, số đánh giá, giá, danh mục…

| Bậc | Model |
|---|---|
| 0 | Không xếp lại: giữ thứ tự của Qdrant |
| 1 | Hồi quy tuyến tính / logistic |
| 2 | GBDT: benchmark cả LightGBM, XGBoost, CatBoost |
| 3 | MLP trên vector CLIP và các đặc trưng |
| 4 | LLM chấm điểm từng món |

- **Chấm bằng:** NDCG@10 trên cùng một đề.
- **Giới hạn:** xếp 500 món dưới 50 ms trên CPU của VM. Chọn model có NDCG@10 cao nhất trong số những model đạt giới hạn này.
- **Nhãn để train:** ban đầu lấy từ đề chữ chung chung (cùng loại thì liên quan). Sau khi mở công khai thì lấy từ click và 👍/👎. Cách tạo nhãn chi tiết **(chốt khi làm)**.

### 6.3 Gợi ý: `recommender`

Người dùng xem vài món → gợi ý món họ có thể muốn tiếp.

| Bậc | Model | Ý tưởng | Ở đâu |
|---|---|---|---|
| 0 | Bán chạy nhất | Ai cũng nhận 10 món phổ biến nhất | 💻 |
| 1 | Hay mua cùng nhau | Đếm trong lịch sử: người mua X thì hay mua Y | 💻 |
| 2 | Giống về nội dung | Dùng vector CLIP: gợi ý món trông giống, tên giống. Chạy được với món chưa ai mua | 💻 |
| 3 | SASRec | Transformer nhỏ học từ **thứ tự** mua: máy ảnh → ống kính → chân máy | ☁️ Colab |

- **Đề chấm:** 10 nghìn người ngẫu nhiên (seed cố định). Cho model xem lịch sử, đoán món mua tiếp theo. Thi thử trên file valid, thi thật trên file test.
- **Số đo:** Recall@10 và NDCG@10 (món đúng ở hạng 1 được 1 điểm, hạng 2 được 0.63, hạng 10 được 0.29).
- **Hạn chế:** trong app, "lịch sử" là các món **bấm xem** trong phiên, không phải các món đã mua. Số chấm offline chỉ là ước lượng; con số thật đo bằng tỉ lệ click.

## 7. Phần LLM

| Việc | Ví dụ | Kiểu serving | Chạy ở đâu |
|---|---|---|---|
| **Viết lại câu tìm** (`query-rewriter`) | "tai nghe chống ồn chạy bộ dưới 50 đô" → câu tiếng Anh + bộ lọc giá ≤ 50. **Chỉ chạy khi `lang = vi`** | Trực tuyến, câu ra ngắn, cần nhanh | 🖥️ VM, llama.cpp server, luôn chạy |
| **Tóm tắt review** | 50 review tiêu biểu → "Ưu… Nhược…", ghi vào Qdrant cùng thông tin sản phẩm | **Theo lô**, chạy một lần. Cần xử lý được nhiều nhất mỗi giờ, không cần nhanh từng câu | ☁️ Colab, vLLM |

**Chọn ngôn ngữ:** ô tìm kiếm có nút **VI / EN**. Mặc định lấy theo ngôn ngữ của trình duyệt, request gửi kèm `lang`. Với `lang = vi`, API nhờ llama.cpp viết lại câu (S3). Với `lang = en`, API bỏ qua bước này, đưa thẳng câu cho CLIP. Chọn bằng nút thay vì tự đoán, vì câu gõ không dấu rất khó đoán là tiếng gì.

**Luồng tóm tắt review:** Colab đọc file review từ Drive (B1) → vLLM tóm tắt → ghi kết quả lên Drive (B2) → bạn chép về laptop rồi `scp` vào `inbox/` trên VM (B3) → Deployer ghi vào payload của món tương ứng trong Qdrant (B4).

**Vì sao chạy trên Colab mà không trên VM** (ước lượng thô, sẽ đo): khoảng 50 nghìn món × 50 review ≈ 4 000 token mỗi món ≈ 200 triệu token đầu vào. llama.cpp trên 2 vCPU đọc được vài chục token/giây, tức mất hàng tháng và chiếm CPU của tìm kiếm. vLLM trên GPU của Colab mất cỡ vài giờ.

**Không làm hỏi đáp** ([mục 14](#14-ngoài-phạm-vi)): một câu trả lời khoảng 300 token sẽ chiếm cả 2 vCPU khoảng 30 giây, làm chậm tìm kiếm của mọi người khác; model nhỏ chạy được trên CPU lại gọi công cụ kém. Muốn có hỏi đáp thì phải có thêm một máy GPU chạy 24/7.

**Chọn model:**
- Trên VM: model nhỏ 0.5B–1.5B, nén 4-bit. **Độ trễ p95 ≤ 1 giây. Quá thời gian thì dùng nguyên câu gốc**, để tìm kiếm không bao giờ bị kẹt vì LLM.
- Trên Colab: model khoảng 1.5B–4B cho tóm tắt review. Chọn theo chất lượng tóm tắt và số token/giờ.
- **Benchmark trước khi chọn:**
  - Khoảng 100 câu tìm tiếng Việt, mỗi câu có sẵn đáp án viết lại.
  - Khoảng 50 món, chấm tay chất lượng tóm tắt.
  - Chọn model tốt nhất trong số những model đạt giới hạn độ trễ.
- Model hiện tại (Qwen2.5-0.5B) yếu ở tiếng Việt, nên gần như chắc chắn phải đổi. Đo tốc độ model mới bằng [`bench.py`](../llm/bench/bench.py) như đã làm ([mục 11](#11-đã-làm-được)).

## 8. Quản lý model và deploy

**MLflow** giữ lịch sử train, kho model, và **mọi số đo để so sánh model** (số offline từ Colab), và nhãn mới từ app. Mọi việc train làm trên Colab rồi ghi thẳng vào MLflow trên VM.

| Tên trong MLflow | Là gì |
|---|---|
| `clip-encoder` | CLIP (phần ảnh và phần chữ), dạng ONNX |
| `reranker` | Model xếp hạng lại, dạng ONNX |
| `recommender` | Model gợi ý |
| `query-rewriter` | LLM viết lại câu tìm, dạng GGUF |

- Mỗi tên có hai **alias**:
  - `production`: bản đang phục vụ người dùng. **API chỉ nạp bản này.**
  - `experiment`: bản vừa qua cổng kiểm tra trên Colab, chờ bạn duyệt.
- Mỗi phiên bản ghi kèm: ngày, mô tả ("CLIP fine-tune trên 3 triệu cặp"), số đo, commit git, số CU đã dùng. Số thứ tự MLflow tự đánh (1, 2, 3…) chỉ dùng nội bộ.
- **MLflow chạy trên VM** (Docker + SQLite), mở qua Nginx với HTTPS và mật khẩu. File ONNX lưu trên VM. Bộ vector (vài GB) **không** đi qua MLflow (xem "Nạp vector" bên dưới). **Trong lúc chờ mở cổng 443**, Colab tạm ghi vào một thư mục MLflow trên Drive.

### Model lấy từ đâu

| Lúc nào | Lấy từ đâu |
|---|---|
| **Lần đầu** | CLIP gốc `openai/clip-vit-base-patch32` từ **Hugging Face** (M1), xuất ra ONNX, đăng ký làm `clip-encoder` bản đầu. Bản này lên `production` nếu thắng BM25 |
| **Train lại** | **Luôn bắt đầu lại từ CLIP gốc trên Hugging Face**, train trên tập train cộng nhãn mới. Không train tiếp từ bản `production`: mỗi lần train làm lại được từ đầu, lỗi không dồn qua các lần. Bản `production` chỉ là **mốc so sánh** |
| **Tính vector cả cửa hàng** | Ngay trong phiên Colab vừa train, bằng đúng model vừa qua cổng kiểm tra (bước 5 bên dưới) |
| **LLM** (`query-rewriter`, model tóm tắt review) | Tải từ Hugging Face |

### Pipeline train trên Colab

Khung Colab trên sơ đồ. Notebook chạy từ đầu đến cuối bằng một lần "Run all".

| Bước | Làm gì |
|---|---|
| 1. Tải | Dữ liệu từ Drive (D4), model gốc từ Hugging Face (M1), nhãn mới từ MLflow (F4) |
| 2. Train | Fine-tune CLIP, hoặc train reranker / recommender |
| 3. Chấm | Chấm **cả bản mới lẫn bản `production`** trên đề đã đóng băng: Recall@10, NDCG@10, Precision@10 |
| 4. Cổng kiểm tra | Lấy mẫu lại đề 1 000 lần (bootstrap). Bản mới hơn `production` trong **≥ 95%** số lần thì đi tiếp. Không thì chỉ ghi lần chạy vào MLflow rồi dừng, không đăng ký model |
| 5. Xuất và tính vector | Xuất ONNX. Riêng CLIP: tính vector cho cả cửa hàng ngay trong phiên này |
| 6. Lưu và đăng ký | Vector lên Drive (M2). Lần chạy, số đo, file ONNX vào MLflow, đăng ký với alias `experiment` (M3) |

**Chưa tự động được:** Colab miễn phí không đặt lịch chạy được, nên bạn vẫn phải tự mở notebook và bấm chạy.

### Deployer: tự nạp, tự deploy, tự quay lại

**Deployer** là một script Python trên VM, systemd chạy **5 phút một lần**. Việc của bạn chỉ còn hai thứ: **chép file** (vì VM không truy cập được Drive) và **bấm đổi alias** trong MLflow. Phần còn lại Deployer tự làm.

| Khi nào | Deployer làm gì |
|---|---|
| Có file mới trong thư mục `inbox/` trên VM | **Bộ vector** (M4 → M5): nạp vào **một collection mới** của Qdrant, nằm cạnh collection `production`; kiểm tra số món và thử vài câu tìm; ghi vào MLflow rằng phiên bản đó đã có vector. **Tóm tắt review** (B3 → B4): ghi vào payload của các món tương ứng trong Qdrant |
| Alias `production` trong MLflow vừa đổi (P1 → P2) | 1. Chuyển alias của Qdrant sang collection mới (P3). 2. Khởi động lại API (P4); API tự tải file ONNX `production` từ MLflow lúc khởi động (P5). 3. Chạy thử vài câu tìm biết trước kết quả |
| 15 phút sau khi deploy | Hỏi Prometheus (P6). Tỉ lệ lỗi hoặc độ trễ p95 vượt giới hạn thì **tự quay lại bản cũ**: trỏ alias về phiên bản trước, chuyển Qdrant về collection cũ, khởi động lại API, rồi báo qua Grafana |
| Mỗi đêm | Đọc SQLite (F2), xuất **nhãn mới** từ click và 👍/👎, ghi vào MLflow dưới dạng dataset (F3). Lần train sau, Colab lấy nhãn từ đó (F4) |

**Vì sao chép tay qua `inbox/`:** VM không truy cập được Drive. Bộ vector nặng vài GB nên cũng không đi qua MLflow, tránh lưu hai lần trên ổ 25 GB. Bạn tải vector (M4) và tóm tắt review (B3) từ Drive về laptop rồi `scp` vào `inbox/`.

### Điều kiện để lên `production`

Chốt tạm, sẽ bổ sung chi tiết:
1. **Thắng ở cổng kiểm tra** (bước 4 của pipeline) và không phải do may.
2. **Độ trễ p95 và RAM trên VM** nằm trong giới hạn của model đó. Xem trên Grafana sau khi nạp.
3. **Bạn duyệt**: xem số offline trong MLflow, rồi tự tay đổi alias `production` (P1). Claude không tự deploy.

**Không làm A/B online lúc này.** A/B cần hai bản cùng phục vụ người thật, nghĩa là API phải nạp cả `experiment`. Ít người dùng thì A/B cũng khó đủ ý nghĩa thống kê. Vì vậy API chỉ nạp `production`; an toàn dựa vào cổng kiểm tra offline và việc Deployer tự quay lại bản cũ. Xem lại sau khi mở công khai ([mục 12](#12-lộ-trình), bước 13).

**Riêng bộ vector trong Qdrant:** model CLIP mới thì phải tính lại toàn bộ vector. Bộ mới được nạp **bên cạnh** bộ cũ (M5), rồi chỉ chuyển alias khi deploy. **Bộ cũ được giữ lại** để quay lại. Vì vậy VM phải chứa được 2 bộ vector cùng lúc ([mục 9](#9-serving-và-tài-nguyên-vm)).

## 9. Serving và tài nguyên VM

| Thành phần | Dùng | Vì sao |
|---|---|---|
| API | **FastAPI + onnxruntime** | Nhẹ (khoảng 80 MB), đủ cho 1 máy. Mọi model ML (CLIP, reranker dù là GBDT hay MLP) đều xuất ra ONNX, nên chỉ cần một động cơ |
| Tìm vector | **Qdrant** | Bản nén trong RAM, bản đầy đủ trên SSD; HNSW tìm vài mili giây trên hàng triệu món; lọc ngay trong lúc tìm; alias để đổi bộ vector |
| LLM trên VM | **llama.cpp server** | Chạy LLM trên CPU, model GGUF nén 4-bit |
| LLM theo lô | **vLLM** trên Colab | Đã dùng và đã đo kỹ (TTFT, TPOT, throughput); tối ưu cho xử lý nhiều request cùng lúc |
| Web | **Next.js static export**, Nginx phục vụ thẳng | Không chạy Node server trên VM, tiết kiệm RAM. Thiết kế gốc: [mockup](mockup.html) |

**API tự làm những gì:**
- Nạp model **một lần khi khởi động**: hỏi MLflow alias `production` trỏ phiên bản nào rồi tải file ONNX về. Không nạp lại theo từng request.
- Nhận `lang` trong request: `vi` thì gọi llama.cpp viết lại câu trước, `en` thì bỏ qua.
- Ghi mỗi câu tìm, click, 👍/👎 vào SQLite.
- `/healthz` để kiểm tra server còn sống.
- `/metrics` cho Prometheus: số request, độ trễ p95, số lỗi (thư viện `prometheus_client`).
- Deploy do Deployer làm ([mục 8](#8-quản-lý-model-và-deploy)): khởi động lại API, gián đoạn vài giây.

**Cố tình không làm:**
- **Gom lô (batching):** ít người dùng thì mỗi lô chỉ có 1 câu. Đo thấy CPU quá tải thì mới thêm.
- **Nhiều bản sao, tự co giãn:** chỉ có 2 CPU, không có gì để co giãn.

**Không dùng Ray Serve, Kubeflow / KServe, Triton.** Các công cụ này giải bài toán **nhiều máy**, trong khi repo chỉ có 1 VM.
- Ray Serve rỗng đã tốn khoảng 1.1 GB RAM và 29 tiến trình (đã đo).
- Kubeflow cần một cụm Kubernetes, được khuyến nghị khoảng 16 GB RAM và 8 CPU.
- Image Docker của Triton hơn 10 GB.

Xem lại khi có nhiều máy.

### Giới hạn tài nguyên VM

| Thứ cần lưu | Mỗi món | Nằm ở |
|---|---|---|
| Vector đầy đủ (1024 số, 16-bit) | khoảng 2 KB | SSD |
| Vector nén + "bản đồ" HNSW | khoảng 300 byte | RAM |
| Thông tin hiển thị (tên, giá, link ảnh) | khoảng 300 byte | SSD, dùng chung cho mọi bộ vector |

**Số món trong cửa hàng chốt bằng đo đạc:**
1. Dựng thử 100 nghìn món trên VM.
2. Đo thực tế mỗi món tốn bao nhiêu ổ đĩa và RAM.
3. Tính số món tối đa sao cho **chứa được 2 bộ vector cùng lúc và còn dư 30%**.

Dự đoán 3–4 triệu. Admin cấp thêm ổ đĩa thì con số tăng theo.

**CPU là giới hạn của số người dùng cùng lúc**, không phải của số món: nhờ HNSW, tìm trong 1 triệu hay 5 triệu món chỉ chênh vài mili giây.

**Mục tiêu độ trễ** (đề xuất, chốt sau khi đo trên VM):

| Thao tác | Ước đoán | Mục tiêu p95 |
|---|---|---|
| Tìm bằng chữ (gồm viết lại câu) | Viết lại 0.5–2 s, CLIP chữ 10–30 ms, Qdrant và reranker vài ms | ≤ 1.5 s |
| Tìm bằng ảnh (không tính thời gian upload) | CLIP ảnh 100–200 ms | ≤ 0.5 s |
| Gợi ý | Tra bảng hoặc chạy model nhỏ | ≤ 0.2 s |

## 10. Giám sát và vòng dữ liệu

- **Prometheus** (đã có trên VM): mỗi 15 giây lấy số đo của API, llama.cpp, Qdrant: độ trễ, lỗi, RAM (O1, O2).
- **Grafana** (mới, khoảng 150 MB RAM): dashboard và báo động, để không phải tự viết query. Đọc hai nguồn:
  - Prometheus (O3): độ trễ, lỗi, RAM;
  - SQLite (O4): tỉ lệ click, tỉ lệ 👍.

  Vượt giới hạn thì báo cho bạn (O5).
- **Log** (dòng chữ, khác với số đo) chưa đưa vào Grafana: xem bằng `docker logs`. Thêm Loki khi thật sự cần tìm trong log.
- **SQLite** trên VM: **chỉ làm sổ ghi sự kiện**: câu tìm, click, 👍/👎 (F1). Đây là nguồn duy nhất cho tỉ lệ click và nhãn mới. Chọn SQLite vì nó chỉ là một file, không chạy server, gần như không tốn RAM, và truy vấn được bằng SQL. Tóm tắt review nằm trong **payload** của Qdrant (phần thông tin JSON đi kèm mỗi vector), nên tìm ra món nào là có luôn tóm tắt của món đó. Ảnh người dùng chỉ được giữ khi họ tick cho phép, xóa sau 30 ngày.
- **Vòng học:** click và 👍/👎 → Deployer xuất nhãn mới vào MLflow mỗi đêm (F2, F3) → lần train sau trên Colab dùng nhãn này (F4) → `experiment` → bạn duyệt → `production`.

## 11. Đã làm được

Chỉ liệt kê những gì sản phẩm dùng lại. Số đo cũ của LLM (đo trên Qwen2.5-0.5B, model sẽ bị thay) nằm trong từng tài liệu, không đưa ra đây.

### Hạ tầng VM và LLM

- **Laptop:** môi trường `uv` + Python 3.12, vLLM. [Môi trường laptop](laptop-setup.md) · [vLLM](vllm-setup.md).
- **Cách đo hiệu năng LLM:** `bench.py` đo TTFT, TPOT, throughput; đã đối chiếu với `vllm bench serve`. Dùng lại để chọn model cho phần LLM. [Đo một request](bench-single-request.md) · [Đo nhiều request](bench-concurrency.md) · [Kiểm chứng phép đo](bench-validation-slo.md) · [Đo qua VM](bench-through-vm.md).
- **Bảo mật VM:** SSH chỉ dùng key, `ufw`, `fail2ban`, tự cập nhật bảo mật. [Bảo mật VM](vm-security.md).
- **Reverse tunnel** (không còn trong hệ thống, giữ lại làm tài liệu): laptop chủ động mở tunnel tới VM, nên không phải mở cổng vào laptop. Key của tunnel bị giới hạn, vLLM có API key. Tunnel chết thì systemd dựng lại. [Reverse tunnel](reverse-tunnel.md).
- **Nginx:** proxy có streaming; `bench-mode.sh on` chặn người dùng bằng trang bảo trì nhưng vẫn để `bench.py` đo được. [Nginx và bench-mode](nginx-bench-mode.md).
- **Prometheus:** đọc `/metrics` của vLLM qua tunnel. [Prometheus](prometheus.md).
- **Open WebUI:** ô chat tạm thời; sản phẩm không có hỏi đáp nên sẽ tắt. [Open WebUI](open-webui.md).

### Dữ liệu (bản Electronics, sẽ làm lại cho 23 nhóm)

- **1.6 triệu sản phẩm** Electronics đã khảo sát: link ảnh chính sống 100% (mẫu 1 000), chỉ 32.7% có giá, 45% ảnh phụ là ảnh chữ hoặc bảng thông số.
- **Catalog 200 nghìn** món theo số đánh giá. Đề tên món và đề ảnh phụ mỗi đề 2 000 câu. Chia tập train 194 000 / val 2 000 / test 4 000, đóng băng bằng sha256.
- **Lọc ảnh phụ** bằng linear probe trên vector CLIP: AUC **0.955**, so với 0.861 của zero-shot. Kiểm tay 200 ảnh còn sót 2%. Cách lọc này dùng lại cho cửa hàng 23 nhóm.
- **CLIP B/32 int8 trên VM:** **56 ms/ảnh**, RAM đỉnh **284 MiB**.
- Chi tiết: [Chuẩn bị dữ liệu](data-prep.md). Notebook khám phá dữ liệu chạy trên Colab: [`eda.ipynb`](../training/eda.ipynb).

## 12. Lộ trình

Ký hiệu: ☑ xong · ☐ chưa làm. Nơi chạy: 💻 laptop · 🖥️ VM · ☁️ Colab. Thứ tự **chốt tạm**: có thể đổi khi có số đo.

**Đã xong**

- ☑ Laptop: môi trường, vLLM, `bench.py`, kiểm chứng phép đo, chốt mục tiêu độ trễ.
- ☑ VM: bảo mật, reverse tunnel, Open WebUI, Nginx, đo qua VM, Prometheus.
- ☑ Dữ liệu bản Electronics: khảo sát, catalog 200 nghìn, đề chấm, chia tập, notebook khám phá dữ liệu.
- ☑ Thiết kế ShopSense AI (file này, chờ duyệt).
- ☑ Chuyển file theo [cấu trúc mới](#16-cấu-trúc-repo), đổi tên tài liệu theo nội dung.

**Tiếp theo**

| # | Việc | Ở đâu | Xong khi |
|---|---|---|---|
| 1 | **Chuẩn hóa repo**: duyệt file này và README; commit việc chuyển file | 💻 | Bạn duyệt và commit |
| 2 | **Tải và lọc dữ liệu 23 nhóm** | 🖥️ | Có bảng sản phẩm đã lọc và review cho phần tóm tắt; chép lên Drive |
| 3 | **Đo chỗ chứa**: dựng Qdrant với 100 nghìn món | 🖥️ | Chốt số món trong cửa hàng ([mục 9](#9-serving-và-tài-nguyên-vm)) |
| 4 | **Đề chấm và chia tập** cho cửa hàng mới | 💻 | 4 đề tìm kiếm và tập chia đã đóng băng bằng sha256 |
| 5 | **Baseline tìm kiếm**: BM25, CLIP B/32 và B/16, chọn `a_photo` / `a_text`; tính vector cả cửa hàng | ☁️ | Bảng điểm có khoảng tin cậy; `clip-encoder` đầu tiên trong MLflow (tạm trên Drive) |
| 6 | **Dựng app**: Qdrant, API, web tĩnh, Prometheus, Grafana, Deployer; tìm bằng ảnh và chữ tiếng Anh | 🖥️ 💻 | Tìm được trên điện thoại qua `ssh -L`; đạt mục tiêu độ trễ |
| 7 | **`query-rewriter`**: benchmark model nhỏ, chạy bằng llama.cpp | 💻 🖥️ | Gõ tiếng Việt tìm được; p95 ≤ 1 s; có đường lui khi quá giờ |
| 8 | **`recommender`** bậc 0 → 3 | 💻 ☁️ | Bảng Recall@10 / NDCG@10; model thắng được đưa lên app |
| 9 | **`reranker`** bậc 0 → 4 | ☁️ 🖥️ | Bảng NDCG@10 và độ trễ; model thắng được đưa lên app |
| 10 | **Fine-tune CLIP** | ☁️ | Đạt điều kiện deploy ([mục 8](#8-quản-lý-model-và-deploy)) hoặc ghi rõ vì sao không |
| 11 | **Tóm tắt review**: chọn model, chạy theo lô bằng vLLM | ☁️ 🖥️ | Có tóm tắt cho khoảng 50 nghìn món trong Qdrant; số đo token/giờ |
| 12 | **Mở công khai**: HTTPS, giới hạn tốc độ, MLflow server trên VM | 🖥️ | Người lạ vào được qua HTTPS |
| 13 | **Đề ảnh tự chụp**, chỉ số online; quyết định có làm A/B không | 💻 🖥️ | Có số chấm trên ảnh thật và tỉ lệ click trên Grafana |

**Trước khi mở công khai, kiểm tra:**
- Từ mạng ngoài (ví dụ điện thoại dùng 4G), `curl http://eonsr.ddns.net` tới được VM. Nếu nhà mạng chặn cổng 80 thì certbot không xin được chứng chỉ, phải xác minh qua cổng 443 hoặc DNS.
- Admin xác nhận cổng 443 của IP này dành riêng cho VM.
- Biết ai giữ tài khoản No-IP và ai gia hạn hostname (bản miễn phí phải xác nhận định kỳ). Không chắc thì chuyển sang DuckDNS; Nginx chỉ phải đổi tên miền.

## 13. Câu hỏi mở

- [ ] Admin: VM vẫn chỉ thấy **2 vCPU**, không phải 4 như đã báo.
- [ ] Admin: mở cổng 443 để người dùng vào được qua HTTPS, và để Colab gửi được tới MLflow.
- [ ] Open WebUI (khoảng 680 MB RAM): đề xuất tắt hẳn, vì không còn hỏi đáp và laptop không còn mở tunnel.
- [ ] Cách tạo nhãn train cho reranker trước khi có click thật.
- [ ] Chi tiết điều kiện deploy cho từng model (giới hạn độ trễ, RAM).
- [ ] Hạn mức của mỗi nhóm hàng khi chọn món.
- [ ] Tên repo: đổi `ml-serving-lab` thành `shopsense-ai` trên GitHub (bạn tự làm).

## 14. Ngoài phạm vi

- Tự viết engine LLM (attention, KV cache, batching): đã bỏ.
- **Hỏi đáp** (chat có gọi công cụ): VM 2 vCPU không chạy nổi mà không làm chậm tìm kiếm. Xem lại khi có máy GPU chạy 24/7.
- Tài khoản người dùng, giỏ hàng, thanh toán.
- Hàng không phải vật lý (sách, phim, nhạc số…).
- Nhiều máy, Kubernetes.
- Đưa hết 30–48 triệu sản phẩm lên VM.

## 15. Quyết định đã đổi so với trước

| Trước | Giờ | Vì sao |
|---|---|---|
| Hai dự án rời trong một repo: LLM serving và tìm sản phẩm | **Một sản phẩm**, LLM và ML phục vụ chung người dùng | Phần LLM trước đây có hạ tầng nhưng không có bài toán người dùng |
| Chỉ nhóm Electronics, catalog 200 nghìn món | **23 nhóm hàng vật lý**, 3–4 triệu món | Sàn thương mại điện tử có nhiều loại hàng |
| faiss, toàn bộ index trong RAM | **Qdrant** | Catalog lên hàng triệu món: cần bản đầy đủ nằm trên SSD, HNSW, lọc trong lúc tìm, alias |
| Kho model tự làm: thư mục `models/v<n>/` và symlink | **MLflow**, alias `production` / `experiment` | Công cụ chuẩn trong ngành, có sẵn alias và lịch sử train |
| Tên phiên bản v0, v1 | `production` / `experiment` | Tên nói đúng vai trò |
| Đề chính cho tìm bằng chữ là tên món | **Đề chữ chung chung** | Người mua thường gõ chung chung |
| Chỉ tìm kiếm | Tìm kiếm + **xếp hạng lại** + **gợi ý** | Sát với cách sàn thật hoạt động, và có model được train thật |
| Fine-tune CLIP: "làm nếu còn CU" | Làm | Là phần train deep learning trên GPU |
| Lộ trình LLM có phần tự viết engine | Bỏ | Tập trung vào sản phẩm |
| Laptop chạy vLLM qua reverse tunnel: tóm tắt review ban đêm, hỏi đáp ban ngày | **Bỏ laptop khỏi hệ thống.** Tóm tắt review chạy trên Colab; bỏ hỏi đáp | Mục đích là tận dụng VM; gắn laptop vào làm hệ thống phụ thuộc một máy không bật 24/7 |
| Open WebUI làm giao diện chat | Bỏ (không còn hỏi đáp) | Ô chat chung chung không gắn với bài toán ([câu hỏi mở](#13-câu-hỏi-mở)) |
| Ba file kế hoạch và đặc tả riêng (`SPEC.md`, hai `PLAN.md`) | **File này là nguồn duy nhất**; README tiếng Anh chỉ để giới thiệu | Các file cũ ghi lệch nhau, không có mục tiêu chung |
| Repo chia theo lịch sử (`llm-serving/`, `ml-serving/`), tài liệu tên `S0.md`…`S10.md` | Chia theo phần của hệ thống, tên file theo nội dung | Người mới nhìn cây thư mục là hiểu hệ thống |
| Tài liệu ghi VM 2 GB RAM, Drive 15 GB | VM 8 GB RAM, Drive 5 TB | Tài nguyên đã được nâng |

## 16. Cấu trúc repo

Sắp xếp **theo phần của hệ thống**. Thư mục chỉ được tạo khi có file cần tới.

| Đường dẫn | Nội dung |
|---|---|
| `README.md` | Trang giới thiệu bằng tiếng Anh |
| `docs/design.md` | File này: nguồn chuẩn duy nhất |
| `docs/` | Giải thích từng phần, tên file theo nội dung |
| `docs/diagrams/` | Sơ đồ kiến trúc: file `.excalidraw` để sửa, file `.png` để xem |
| `data/` | Script tải, khảo sát và lọc dữ liệu, gán nhãn ảnh, tạo đề chấm |
| `data/files/` | Dữ liệu Amazon, **không vào git** |
| `training/` | Notebook Colab: khám phá dữ liệu; sau này fine-tune CLIP, reranker, recommender |
| `llm/` | `bench/` (`bench.py`, `plot.py`) và `results/` (số đo thô); sau này cấu hình vLLM, llama.cpp, prompt |
| `serving/` | API FastAPI + onnxruntime (chưa có) |
| `deploy/` | Cấu hình VM: Nginx, `bench-mode.sh`, `maintenance.html`, docker-compose (Open WebUI + Prometheus), cảnh báo |

## 17. Bản đồ tài liệu

| Muốn biết | Đọc |
|---|---|
| Toàn bộ hệ thống, đang ở bước nào | File này |
| Giới thiệu ngắn cho người ngoài | [README](../README.md) |
| Cách tìm kiếm hoạt động: vector, trộn điểm ảnh và tên, số đo | [Cách tìm kiếm](search.md) |
| Dữ liệu đã được chuẩn bị thế nào | [Chuẩn bị dữ liệu](data-prep.md) |
| Dựng môi trường laptop, chạy vLLM | [Môi trường laptop](laptop-setup.md) · [vLLM](vllm-setup.md) |
| Đo hiệu năng LLM cho đúng | [Một request](bench-single-request.md) · [Nhiều request](bench-concurrency.md) · [Kiểm chứng và mục tiêu độ trễ](bench-validation-slo.md) · [Đo qua VM](bench-through-vm.md) |
| Dựng và bảo vệ VM | [Bảo mật](vm-security.md) · [Reverse tunnel](reverse-tunnel.md) · [Open WebUI](open-webui.md) · [Nginx](nginx-bench-mode.md) · [Prometheus](prometheus.md) |
| Giao diện dự kiến | [Mockup](mockup.html) |

## 18. Chạy thử

Cần Python 3.12, [`uv`](https://docs.astral.sh/uv/) và GPU NVIDIA có CUDA. 💻 Chạy trên laptop:

```bash
uv sync --frozen
uv run vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000

# terminal khác
uv run python llm/bench/bench.py --prompt-tokens 1024 --concurrency 1,8,32   # ghi vào llm/results/
uv run python llm/bench/plot.py                                              # vẽ plot.png
```

Phần VM làm theo thứ tự: [bảo mật](vm-security.md) → [tunnel](reverse-tunnel.md) → [Open WebUI](open-webui.md) → [Nginx](nginx-bench-mode.md) → [đo qua VM](bench-through-vm.md) → [Prometheus](prometheus.md).

## 19. Quy ước

- Tài liệu trong `docs/`: tiếng Việt, văn phong kỹ thuật đơn giản, không LaTeX. Giải thích bằng ví dụ cụ thể trước. README: tiếng Anh.
- **Không dùng mã bước** (kiểu D01, S4, E1, H-2, v0/v1) trong tài liệu, tên file hay trao đổi. Gọi bằng tên việc.
- **"Review"** là ý kiến của khách mua. **"Chấm điểm"** hoặc **"đo"** là kiểm tra chất lượng model.
- Lệnh đưa sẵn để dán, ghi rõ máy chạy: 💻 laptop, 🖥️ VM, ☁️ Colab.
- Mỗi số đo ghi kèm: commit, seed, phiên bản dữ liệu, phiên bản model, máy chạy, số CU đã dùng.
- **Đo khi máy sạch:** không dùng swap, đo 3 lần lấy trung vị, ghi phiên bản phần mềm. Khi đo có kiểm soát thì bật `bench-mode` để người dùng thật không chen vào.
- Dữ liệu Amazon không vào git. Không commit notebook còn kết quả chạy (output chứa dữ liệu).
- Git: người dùng tự chạy mọi lệnh ghi vào git. Đổi tên file bằng `mv`. Lệnh `sudo` trên VM do người dùng tự chạy.
- Ghi chú riêng cho Claude nằm ở `CLAUDE.local.md`, không vào git.

## 20. Nhật ký thay đổi

- 2026-12-16: **Bỏ laptop khỏi hệ thống** để tập trung tận dụng VM. Tóm tắt review chuyển sang Colab (vLLM), đi qua Drive → `inbox/` như bộ vector (B1–B4). **Bỏ hỏi đáp** (luồng Q) và reverse tunnel. Sơ đồ vẽ lại.
- 2026-12-16: API chỉ nạp `production`, chưa làm A/B online. Thêm **Deployer** (systemd, 5 phút một lần) tự nạp vector và tóm tắt review từ `inbox/`, tự deploy khi alias đổi, tự quay lại bản cũ khi lỗi; mỗi đêm xuất nhãn mới vào MLflow (VM không truy cập Drive). Thêm **Grafana**. Viết lại câu tìm chỉ khi `lang = vi` (nút VI / EN). Bỏ ô Next.js khỏi sơ đồ; mũi tên một đầu.
- 2026-12-16: Sơ đồ: vẽ pipeline train 6 bước trên Colab, có cổng kiểm tra bootstrap trước khi đăng ký. Bỏ bước tải lại model từ MLflow về Colab: tính vector ngay trong phiên train. Bạn là người chép dữ liệu đã lọc lên Drive. API nạp model lúc khởi động. Tách luồng tìm kiếm (S), gợi ý (R), hỏi đáp (Q). Tóm tắt review chuyển từ SQLite sang Qdrant; SQLite chỉ còn làm sổ ghi sự kiện.
- 2026-12-16: Thêm cơ chế đưa model lên `production` qua A/B (mục 8): so offline → A/B 90/10 theo phiên → báo cáo A/B hằng đêm vào MLflow → bạn duyệt. Train lại luôn bắt đầu từ CLIP gốc trên Hugging Face; tính vector bằng bản `experiment` lấy từ MLflow. Sơ đồ vẽ lại bằng tiếng Anh, thêm Hugging Face, job hằng đêm và luồng (P).
- 2026-12-16: Vẽ lại sơ đồ kiến trúc bằng Excalidraw (`docs/diagrams/architecture.excalidraw` + `.png`). Mũi tên tô màu theo luồng và đánh số thứ tự, thay sơ đồ Mermaid ở mục 4. README vẫn dùng Mermaid tiếng Anh.
- 2026-12-16: File này thành **nguồn chuẩn duy nhất**, gồm cả lộ trình. Gộp `ml-serving/SPEC.md`, `ml-serving/PLAN.md`, `llm-serving/PLAN.md` rồi xóa. README viết lại bằng tiếng Anh, chỉ để giới thiệu. Chuyển file theo phần của hệ thống, đổi tên tài liệu `S0.md`…`S10.md` theo nội dung, thay mã đề E1/E2/E3 bằng tên đề. Sơ đồ kiến trúc bằng Mermaid, xóa sơ đồ PNG cũ. Bỏ `CLAUDE.md` khỏi git. Bỏ cách chia "Track S / Track D / Track Học".
- 2026-12-16: Bản thiết kế ShopSense AI, gộp các quyết định từ buổi chuẩn hóa repo (một sản phẩm cho cả ML và LLM; 23 nhóm hàng; Qdrant; MLflow; reranker; recommender; FastAPI + onnxruntime).
- Trước 2026-12-16: lịch sử của serving LLM và chuẩn bị dữ liệu nằm trong git log và trong các file kế hoạch cũ.
