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
| 📝 **Tóm tắt review** | Trang sản phẩm có 52 000 review → *"Ưu: chống ồn tốt, pin 30 giờ. Nhược: mic kém khi ra đường."* | LLM tóm tắt, làm sẵn ban đêm |
| 💬 **Hỏi đáp** | "Mình cần tai nghe chạy bộ dưới 50 đô" → hỏi lại vài câu → gọi công cụ tìm → so sánh 3 món kèm lý do | LLM điều khiển, ML là công cụ |

**Mục đích học tập, phi thương mại.** Dữ liệu là dataset công khai [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/). App ghi rõ nguồn và mục đích học tập, và mỗi món có link về Amazon. Nếu bị yêu cầu gỡ thì gỡ.

## 2. Mục tiêu

1. **Một sản phẩm thật, mở công khai**, chạy 24/7 trên VM sẵn có. Càng nhiều người dùng càng tốt.
2. **Có cả ML lẫn LLM**, mỗi phần là một bài toán thật và có số đo. Repo thể hiện ba mảng:
   - **ML Engineer:** làm ra model từ dữ liệu (fine-tune CLIP, reranker, recommender), đánh giá chặt, deploy theo số đo.
   - **AI Engineer:** ráp LLM có sẵn thành tính năng (viết lại câu tìm, tóm tắt review, hỏi đáp có gọi công cụ).
   - **MLOps / serving:** phục vụ model trên phần cứng nhỏ, giám sát, deploy và quay lại bản cũ.
3. **Hiểu được kiến thức đằng sau từng phần.** Mỗi phần có tài liệu giải thích cho người mới, bắt đầu bằng ví dụ cụ thể.

**Thời gian:** mốc mềm 2 tuần. Không chạy theo mốc: xong sớm hay muộn đều được.

## 3. Người dùng và bài toán

**Người dùng chủ yếu là người Việt, gõ tiếng Việt.** Catalog thì toàn tiếng Anh, và CLIP chỉ hiểu tiếng Anh. Vì vậy câu tìm phải được viết lại trước khi tìm.

**Người mua thường không biết chính xác mình cần gì.** Họ gõ chung chung ("loa nghe nhạc ngoài trời"), hiếm khi gõ đúng tên món. Thiết kế đi theo nhận xét này:
- Đề chấm chính cho tìm bằng chữ là **câu chung chung**, không phải tên món ([mục 6.1](#61-tìm-kiếm-clip--qdrant)).
- Có **gợi ý** để người dùng đi tiếp từ món đang xem.
- Có **tóm tắt review** và **hỏi đáp** để giúp họ chọn giữa các món.

## 4. Kiến trúc hệ thống

### Ba máy, mỗi máy một vai trò

| Máy | Cấu hình | Bật | Vai trò |
|---|---|---|---|
| 🖥️ **VM** | 2 vCPU (admin báo 4, máy mới thấy 2), 8 GB RAM, 25 GB SSD trống, không GPU | **24/7** | **Phục vụ người dùng.** Chạy script tải và lọc dữ liệu khi chưa có người dùng |
| 💻 **Laptop** | RTX 3050 4 GB, 12 CPU, 14 GB RAM, 66 GB trống | Khi bạn bật | Viết code. Chạy LLM bằng vLLM: tóm tắt review ban đêm, hỏi đáp ban ngày |
| ☁️ **Colab** | GPU mạnh, tốn CU | Khi bạn mở, tự tắt sau vài giờ | Mọi việc train. Tính vector CLIP cho cả cửa hàng |
| Google Drive | 5 TB | | Chứa file lớn giữa các máy: dữ liệu đã lọc, vector, model |

**Nguyên tắc:** tìm kiếm và gợi ý **không bao giờ phụ thuộc vào laptop**. Laptop tắt thì chỉ phần hỏi đáp tạm nghỉ; tóm tắt review đã làm sẵn nên vẫn hiện được.

### Sơ đồ

[![Kiến trúc ShopSense AI: VM ở giữa (Nginx, web tĩnh, API, llama.cpp, Qdrant, SQLite, MLflow, Prometheus, job hằng đêm), pipeline train 6 bước trên Colab và Drive bên trái, laptop chạy vLLM bên phải; mũi tên tô màu theo luồng và đánh số thứ tự](diagrams/architecture.png)](diagrams/architecture.png)

**Cách đọc:**
- Mỗi hộp là một service.
- Màu mũi tên cho biết luồng: (S) tìm kiếm, (R) gợi ý, (Q) hỏi đáp, (D) chuẩn bị dữ liệu, (M) train và model, (P) A/B test và đưa lên `production`, (B) tóm tắt review, (O) giám sát, (F) vòng dữ liệu.
- Số đi kèm là thứ tự trong luồng. Ví dụ một lượt tìm đi qua S1 → S2 → S3 → S4.
- Mũi tên hai đầu là một request và câu trả lời của nó.
- Khung Colab vẽ **pipeline train 6 bước**: tải → train → chấm → cổng kiểm tra → xuất ONNX và tính vector → lưu và đăng ký ([mục 8](#8-quản-lý-model-và-deploy)).
- Mũi tên nét chấm là **quyết định của người**, không chở dữ liệu. Ví dụ bạn đổi alias `production` (P4).
- Chữ trong sơ đồ bằng tiếng Anh để dùng chung cho README.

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
| Tóm tắt review | 💻 Laptop (vLLM), ban đêm |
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
| **Viết lại câu tìm** (`query-rewriter`) | "tai nghe chống ồn chạy bộ dưới 50 đô" → câu tiếng Anh + bộ lọc giá ≤ 50 | Trực tuyến, câu ra ngắn, cần nhanh | 🖥️ VM, llama.cpp server, luôn chạy |
| **Tóm tắt review** | 50 review tiêu biểu → "Ưu… Nhược…", ghi vào Qdrant cùng thông tin sản phẩm | **Theo lô**, ban đêm. Cần xử lý được nhiều nhất mỗi giờ, không cần nhanh từng câu | 💻 Laptop, vLLM |
| **Hỏi đáp** | Hỏi lại nhu cầu → gọi công cụ tìm và đọc tóm tắt review → so sánh 3 món | Trực tuyến, nhiều lượt, gọi công cụ, trả lời dạng stream | 💻 Laptop, vLLM, qua tunnel |

**Thứ tự làm:** viết lại câu tìm → tóm tắt review → hỏi đáp. Hỏi đáp làm sau cùng vì nó dùng tìm kiếm và tóm tắt review làm nguyên liệu, nhờ vậy trả lời dựa trên dữ liệu thật thay vì tự bịa.

**Chọn model:**
- Trên VM: model nhỏ 0.5B–1.5B, nén 4-bit. **Độ trễ p95 ≤ 1 giây. Quá thời gian thì dùng nguyên câu gốc**, để tìm kiếm không bao giờ bị kẹt vì LLM.
- Trên laptop: GPU 4 GB chỉ chứa được **một** model, nên tóm tắt review và hỏi đáp **dùng chung một model** (khoảng 1.5B–4B, nén 4-bit). Ban đêm tóm tắt, ban ngày hỏi đáp.
- **Benchmark trước khi chọn:**
  - Khoảng 100 câu tìm tiếng Việt, mỗi câu có sẵn đáp án viết lại.
  - Khoảng 50 tình huống hỏi đáp, chấm xem model có gọi đúng công cụ không.
  - Chọn model tốt nhất trong số những model đạt giới hạn độ trễ.
- Model hiện tại (Qwen2.5-0.5B) yếu ở tiếng Việt và gọi công cụ, nên gần như chắc chắn phải đổi. Đo tốc độ model mới bằng [`bench.py`](../llm/bench/bench.py) như đã làm ([mục 11](#11-đã-làm-được)).

**Laptop tắt hoặc mất tunnel:** nút hỏi đáp báo "đang tạm nghỉ". Mọi tính năng khác vẫn chạy.

## 8. Quản lý model và deploy

**MLflow** giữ lịch sử train, kho model, và **mọi số đo để so sánh model**: số offline từ Colab và báo cáo A/B từ app. Mọi việc train làm trên Colab rồi ghi thẳng vào MLflow trên VM.

| Tên trong MLflow | Là gì |
|---|---|
| `clip-encoder` | CLIP (phần ảnh và phần chữ), dạng ONNX |
| `reranker` | Model xếp hạng lại, dạng ONNX |
| `recommender` | Model gợi ý |
| `query-rewriter` | LLM viết lại câu tìm, dạng GGUF |

- Mỗi tên có hai **alias**: `production` (đang phục vụ người dùng) và `experiment` (đang thử).
- Mỗi phiên bản ghi kèm: ngày, mô tả ("CLIP fine-tune trên 3 triệu cặp"), số đo, commit git, số CU đã dùng. Số thứ tự MLflow tự đánh (1, 2, 3…) chỉ dùng nội bộ.
- **MLflow chạy trên VM** (Docker + SQLite), mở qua Nginx với HTTPS và mật khẩu. File model nhỏ lưu trên VM. File lớn (vector của hàng triệu món) để trên Drive, MLflow chỉ ghi đường dẫn. **Trong lúc chờ mở cổng 443**, Colab tạm ghi vào một thư mục MLflow trên Drive.

### Model lấy từ đâu

| Lúc nào | Lấy từ đâu |
|---|---|
| **Lần đầu** | CLIP gốc `openai/clip-vit-base-patch32` từ **Hugging Face** (M1), xuất ra ONNX, đăng ký làm `clip-encoder` bản đầu. Bản này lên `production` nếu thắng BM25 |
| **Train lại** | **Luôn bắt đầu lại từ CLIP gốc trên Hugging Face**, train trên tập train cộng nhãn mới. Không train tiếp từ bản `production`: mỗi lần train làm lại được từ đầu, lỗi không dồn qua các lần. Bản `production` chỉ là **mốc so sánh** |
| **Tính vector cả cửa hàng** | Ngay trong phiên Colab vừa train, bằng đúng model vừa qua cổng kiểm tra. Vector được lưu lên Drive (M2), MLflow ghi đường dẫn tới bộ vector cùng phiên bản model (M3) |
| **LLM** (`query-rewriter`, model trên laptop) | Tải file đã nén từ Hugging Face |

### Từ `experiment` lên `production`

**Pipeline train trên Colab** (khung Colab trên sơ đồ):

| Bước | Làm gì |
|---|---|
| 1. Tải | Dữ liệu train từ Drive (D4), model gốc từ Hugging Face (M1) |
| 2. Train | Fine-tune CLIP, hoặc train reranker / recommender |
| 3. Chấm | Chấm **cả bản mới lẫn bản `production`** trên đề đã đóng băng: Recall@10, NDCG@10, Precision@10 |
| 4. Cổng kiểm tra | Lấy mẫu lại đề 1 000 lần (bootstrap). Bản mới hơn `production` trong **≥ 95%** số lần thì đi tiếp. Không thì chỉ ghi lại lần chạy vào MLflow rồi dừng, không đăng ký model |
| 5. Xuất và tính vector | Xuất ONNX. Riêng CLIP: tính vector cho cả cửa hàng ngay trong phiên này |
| 6. Lưu và đăng ký | Vector lên Drive (M2). Lần chạy, số đo, file ONNX vào MLflow, đăng ký với alias `experiment` (M3) |

Sau đó, bạn chạy script trên VM để nạp bộ vector từ Drive vào **một collection mới** của Qdrant, nằm cạnh collection `production` (M4).

**Từ `experiment` lên `production`**, số trong ngoặc khớp với sơ đồ:

| Bước | Ở đâu | Làm gì | Ra gì |
|---|---|---|---|
| 1. So offline (M3) | ☁️ Colab | Bước 3–4 của pipeline trên | Số đo và khoảng tin cậy trong MLflow. **Thua thì dừng** |
| 2. A/B trên app (P1) | 🖥️ VM | API nạp **cả hai** bản **một lần lúc khởi động** (M5), không nạp lại theo từng request. Mỗi phiên được chia nhóm cố định theo `hash(session_id)`: **90% `production`, 10% `experiment`**. Người dùng không đổi nhóm giữa chừng. Mỗi câu tìm và click ghi kèm phiên bản nào đã phục vụ | Log trong SQLite |
| 3. Báo cáo A/B (P2, P3) | 🖥️ VM, job hằng đêm | Tính tỉ lệ click, tỉ lệ 👍, độ trễ của từng nhóm, kèm khoảng tin cậy | Báo cáo ghi vào MLflow, cạnh số offline |
| 4. Duyệt (P4) | Bạn | Xem MLflow (offline + A/B) và Prometheus (độ trễ, RAM). Đạt thì **tự tay** đổi alias `production`. Claude không tự deploy | Khởi động lại API để nạp bản mới (M5); Qdrant đổi alias sang collection mới |

**Điều kiện để lên `production`** (chốt tạm, sẽ bổ sung chi tiết):
1. **Bước 1 thắng** và không phải do may: 95% số lần lấy mẫu lại, bản mới vẫn hơn.
2. **Độ trễ p95 và RAM trên VM** nằm trong giới hạn của model đó.
3. **Bước 3 không tệ hơn**: tỉ lệ click và tỉ lệ 👍 của nhóm `experiment` không thấp hơn nhóm `production` (khoảng tin cậy của hiệu số không nằm hẳn dưới 0).

**Model nào A/B được trên app:**

| Model | A/B trên app? | Vì sao |
|---|---|---|
| `reranker`, `recommender` | ✅ | Model nhỏ, chạy hai bản cùng lúc không tốn bao nhiêu |
| `clip-encoder` | ✅ | Qdrant vốn đã được tính chỗ cho 2 bộ vector. Nhóm `experiment` dùng CLIP mới và bộ vector mới |
| `query-rewriter` | ❌ chỉ so offline | Hai LLM cùng chạy trên CPU 2 lõi thì quá nặng |

**Hạn chế:** ít người dùng thì A/B khó đủ ý nghĩa thống kê. Vì vậy bước 1 là **điều kiện chính**. Bước 3 chỉ để chặn trường hợp bản mới tệ hơn trên người dùng thật, và chỉ chạy sau khi **mở công khai**. Trước đó, bỏ qua bước 2 và 3.

**Quay lại bản cũ:** trỏ `production` về phiên bản trước, khi Prometheus cho thấy tỉ lệ lỗi hoặc độ trễ vượt giới hạn (O3).

**Riêng bộ vector trong Qdrant:** model CLIP mới thì phải tính lại toàn bộ vector. Bộ mới được nạp **bên cạnh** bộ cũ (M4), dùng cho nhóm `experiment`. Khi lên `production` thì đổi alias của Qdrant sang. **Bộ cũ được giữ lại** để quay lại. Vì vậy VM phải chứa được 2 bộ vector cùng lúc ([mục 9](#9-serving-và-tài-nguyên-vm)).

## 9. Serving và tài nguyên VM

| Thành phần | Dùng | Vì sao |
|---|---|---|
| API | **FastAPI + onnxruntime** | Nhẹ (khoảng 80 MB), đủ cho 1 máy. Mọi model ML (CLIP, reranker dù là GBDT hay MLP) đều xuất ra ONNX, nên chỉ cần một động cơ |
| Tìm vector | **Qdrant** | Bản nén trong RAM, bản đầy đủ trên SSD; HNSW tìm vài mili giây trên hàng triệu món; lọc ngay trong lúc tìm; alias để đổi bộ vector |
| LLM trên VM | **llama.cpp server** | Chạy LLM trên CPU, model GGUF nén 4-bit |
| LLM trên laptop | **vLLM** | Đã dùng và đã đo kỹ (TTFT, TPOT, throughput) |
| Web | **Next.js static export**, Nginx phục vụ thẳng | Không chạy Node server trên VM, tiết kiệm RAM. Thiết kế gốc: [mockup](mockup.html) |

**API tự làm những gì:**
- Nạp model một lần khi khởi động: hỏi MLflow alias `production` (và `experiment`, nếu đang A/B) trỏ phiên bản nào rồi tải về.
- Chia nhóm A/B theo `hash(session_id)`, ghi phiên bản đã phục vụ vào log ([mục 8](#8-quản-lý-model-và-deploy)).
- `/healthz` để kiểm tra server còn sống.
- `/metrics` cho Prometheus: số request, độ trễ p95, số lỗi (thư viện `prometheus_client`).
- Deploy = đổi alias rồi khởi động lại service, gián đoạn vài giây.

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
| Hỏi đáp (vLLM qua tunnel) | Đã đo với model cũ: xem [mục 11](#11-đã-làm-được) | TTFT p95 ≤ 1 s, TPOT p50 ≤ 50 ms |

## 10. Giám sát và vòng dữ liệu

- **Prometheus** (đã có trên VM): độ trễ, lỗi và RAM của API, llama.cpp, Qdrant; TTFT và TPOT của vLLM qua tunnel. Có cảnh báo khi vượt giới hạn.
- **SQLite** trên VM: **chỉ làm sổ ghi sự kiện**. Ghi câu tìm, click, 👍/👎 và phiên bản đã phục vụ (F1, P1). Đây là nguồn duy nhất cho báo cáo A/B và nhãn mới. Chọn SQLite vì nó chỉ là một file, không chạy server, gần như không tốn RAM, và job hằng đêm truy vấn được bằng SQL. Tóm tắt review **không** nằm ở đây mà nằm trong Qdrant (B2), để trả về cùng kết quả tìm trong một lần đọc. Ảnh người dùng chỉ được giữ khi họ tick cho phép, xóa sau 30 ngày.
- **Job hằng đêm** (cron trên VM) đọc SQLite:
  - tính **chỉ số online** (tỉ lệ click, tỉ lệ 👍) cho từng nhóm A/B, ghi vào MLflow (P3). Không đẩy vào Prometheus;
  - xuất **nhãn mới** từ click và 👍/👎 lên Drive (F2).
- **Vòng học:** click và 👍/👎 → nhãn mới cho reranker và recommender → train lại trên Colab → `experiment` → đạt điều kiện → `production`.

## 11. Đã làm được

Chỉ liệt kê những gì sản phẩm dùng lại. Số đo cũ của LLM (đo trên Qwen2.5-0.5B, model sẽ bị thay) nằm trong từng tài liệu, không đưa ra đây.

### Hạ tầng VM và LLM

- **Laptop:** môi trường `uv` + Python 3.12, vLLM. [Môi trường laptop](laptop-setup.md) · [vLLM](vllm-setup.md).
- **Cách đo hiệu năng LLM:** `bench.py` đo TTFT, TPOT, throughput; đã đối chiếu với `vllm bench serve`. Dùng lại để chọn model cho phần LLM. [Đo một request](bench-single-request.md) · [Đo nhiều request](bench-concurrency.md) · [Kiểm chứng phép đo](bench-validation-slo.md) · [Đo qua VM](bench-through-vm.md).
- **Bảo mật VM:** SSH chỉ dùng key, `ufw`, `fail2ban`, tự cập nhật bảo mật. [Bảo mật VM](vm-security.md).
- **Reverse tunnel:** laptop chủ động mở tunnel tới VM, nên không phải mở cổng vào laptop. Key của tunnel bị giới hạn, vLLM có API key. Tunnel chết thì systemd dựng lại. [Reverse tunnel](reverse-tunnel.md).
- **Nginx:** proxy có streaming; `bench-mode.sh on` chặn người dùng bằng trang bảo trì nhưng vẫn để `bench.py` đo được. [Nginx và bench-mode](nginx-bench-mode.md).
- **Prometheus:** đọc `/metrics` của vLLM qua tunnel. [Prometheus](prometheus.md).
- **Open WebUI:** ô chat tạm thời, sẽ được thay bằng hỏi đáp trong web của sản phẩm. [Open WebUI](open-webui.md).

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
| 6 | **Dựng app**: Qdrant, API, web tĩnh, Prometheus; tìm bằng ảnh và chữ tiếng Anh | 🖥️ 💻 | Tìm được trên điện thoại qua `ssh -L`; đạt mục tiêu độ trễ |
| 7 | **`query-rewriter`**: benchmark model nhỏ, chạy bằng llama.cpp | 💻 🖥️ | Gõ tiếng Việt tìm được; p95 ≤ 1 s; có đường lui khi quá giờ |
| 8 | **`recommender`** bậc 0 → 3 | 💻 ☁️ | Bảng Recall@10 / NDCG@10; model thắng được đưa lên app |
| 9 | **`reranker`** bậc 0 → 4 | ☁️ 🖥️ | Bảng NDCG@10 và độ trễ; model thắng được đưa lên app |
| 10 | **Fine-tune CLIP** | ☁️ | Đạt điều kiện deploy ([mục 8](#8-quản-lý-model-và-deploy)) hoặc ghi rõ vì sao không |
| 11 | **Tóm tắt review**: chọn model laptop, chạy theo lô | 💻 | Có tóm tắt cho khoảng 50 nghìn món; số đo token/giờ |
| 12 | **Hỏi đáp** có gọi công cụ | 💻 🖥️ | Đạt bộ 50 tình huống; laptop tắt thì báo "tạm nghỉ" |
| 13 | **Mở công khai**: HTTPS, giới hạn tốc độ, MLflow server trên VM | 🖥️ | Người lạ vào được qua HTTPS |
| 14 | **Đề ảnh tự chụp**, chỉ số online và **A/B** | 💻 🖥️ | Có số chấm trên ảnh thật; job hằng đêm ghi báo cáo A/B vào MLflow |

**Trước khi mở công khai, kiểm tra:**
- Từ mạng ngoài (ví dụ điện thoại dùng 4G), `curl http://eonsr.ddns.net` tới được VM. Nếu nhà mạng chặn cổng 80 thì certbot không xin được chứng chỉ, phải xác minh qua cổng 443 hoặc DNS.
- Admin xác nhận cổng 443 của IP này dành riêng cho VM.
- Biết ai giữ tài khoản No-IP và ai gia hạn hostname (bản miễn phí phải xác nhận định kỳ). Không chắc thì chuyển sang DuckDNS; Nginx chỉ phải đổi tên miền.

## 13. Câu hỏi mở

- [ ] Admin: VM vẫn chỉ thấy **2 vCPU**, không phải 4 như đã báo.
- [ ] Admin: mở cổng 443 để người dùng vào được qua HTTPS, và để Colab gửi được tới MLflow.
- [ ] Open WebUI (khoảng 680 MB RAM): tắt hẳn, hay giữ riêng cho bạn?
- [ ] Cách tạo nhãn train cho reranker trước khi có click thật.
- [ ] Chi tiết điều kiện deploy cho từng model (giới hạn độ trễ, RAM).
- [ ] Hạn mức của mỗi nhóm hàng khi chọn món.
- [ ] Tên repo: đổi `ml-serving-lab` thành `shopsense-ai` trên GitHub (bạn tự làm).

## 14. Ngoài phạm vi

- Tự viết engine LLM (attention, KV cache, batching): đã bỏ.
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
| Open WebUI làm giao diện chat | Hỏi đáp nằm ngay trong web của sản phẩm | Ô chat chung chung không gắn với bài toán ([câu hỏi mở](#13-câu-hỏi-mở)) |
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

- 2026-12-16: Sơ đồ: vẽ pipeline train 6 bước trên Colab, có cổng kiểm tra bootstrap trước khi đăng ký. Bỏ bước tải lại model từ MLflow về Colab: tính vector ngay trong phiên train. Bạn là người chép dữ liệu đã lọc lên Drive. API nạp model lúc khởi động. Tách luồng tìm kiếm (S), gợi ý (R), hỏi đáp (Q). Tóm tắt review chuyển từ SQLite sang Qdrant; SQLite chỉ còn làm sổ ghi sự kiện.
- 2026-12-16: Thêm cơ chế đưa model lên `production` qua A/B (mục 8): so offline → A/B 90/10 theo phiên → báo cáo A/B hằng đêm vào MLflow → bạn duyệt. Train lại luôn bắt đầu từ CLIP gốc trên Hugging Face; tính vector bằng bản `experiment` lấy từ MLflow. Sơ đồ vẽ lại bằng tiếng Anh, thêm Hugging Face, job hằng đêm và luồng (P).
- 2026-12-16: Vẽ lại sơ đồ kiến trúc bằng Excalidraw (`docs/diagrams/architecture.excalidraw` + `.png`). Mũi tên tô màu theo luồng và đánh số thứ tự, thay sơ đồ Mermaid ở mục 4. README vẫn dùng Mermaid tiếng Anh.
- 2026-12-16: File này thành **nguồn chuẩn duy nhất**, gồm cả lộ trình. Gộp `ml-serving/SPEC.md`, `ml-serving/PLAN.md`, `llm-serving/PLAN.md` rồi xóa. README viết lại bằng tiếng Anh, chỉ để giới thiệu. Chuyển file theo phần của hệ thống, đổi tên tài liệu `S0.md`…`S10.md` theo nội dung, thay mã đề E1/E2/E3 bằng tên đề. Sơ đồ kiến trúc bằng Mermaid, xóa sơ đồ PNG cũ. Bỏ `CLAUDE.md` khỏi git. Bỏ cách chia "Track S / Track D / Track Học".
- 2026-12-16: Bản thiết kế ShopSense AI, gộp các quyết định từ buổi chuẩn hóa repo (một sản phẩm cho cả ML và LLM; 23 nhóm hàng; Qdrant; MLflow; reranker; recommender; FastAPI + onnxruntime).
- Trước 2026-12-16: lịch sử của serving LLM và chuẩn bị dữ liệu nằm trong git log và trong các file kế hoạch cũ.
