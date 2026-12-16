# Cách tìm kiếm hoạt động: vector, trộn điểm, tuning và đánh giá

> File này giải thích **cách tìm kiếm hoạt động** ở **bản Electronics 200 nghìn món, dùng faiss**. Thiết kế hiện tại (Qdrant, 23 nhóm, alias `production` / `experiment`) nằm ở [thiết kế](design.md); khi hai file lệch nhau, thiết kế thắng.

## 1. Tìm kiếm hoạt động thế nào

**Chuẩn bị (offline, trên Colab, làm một lần cho mỗi phiên bản model):**
1. Với mỗi sản phẩm trong catalog, CLIP tạo **2 embedding** 512 chiều: một từ ảnh `MAIN`, một từ tiêu đề.
2. **L2-normalize** từng embedding (đưa về độ dài 1). Khi đó cosine similarity chỉ còn là một phép dot product.
3. Ghép 2 embedding thành **1 vector 1024 chiều** `[ảnh | tiêu đề]`, nén **int8**, lưu vào một **faiss index**.

**Mỗi truy vấn (online, trên VM):**
1. **Encode** truy vấn bằng CLIP: ảnh đi qua image encoder, chữ đi qua text encoder. Ra 1 embedding 512 chiều, L2-normalize.
2. Tạo **query vector 1024 chiều** `[a × query | (1 − a) × query]` (xem mục 2).
3. faiss trả về **top-200** sản phẩm có điểm cao nhất.
4. Áp **filter** (danh mục, khoảng giá, số sao) bằng `catalog.db`, giữ **top-20**, trả về FE. Nếu lọc xong còn dưới 20 món (bộ lọc hẹp), tìm lại với top-2000. Index quét toàn bộ catalog mỗi lần, nên lấy nhiều kết quả hơn hầu như không chậm thêm.
5. Nút "Tìm món tương tự": dùng luôn embedding ảnh của sản phẩm đó làm query, bỏ qua bước 1.

CLIP đặt ảnh và chữ vào **cùng một embedding space**: ảnh tai nghe và câu "wireless earbuds" nằm gần nhau. Nhờ vậy so được mọi chiều: ảnh với ảnh, ảnh với chữ, chữ với ảnh, chữ với chữ.

## 2. Điểm của mỗi sản phẩm

```
score = a × cosine(query, ảnh sản phẩm) + (1 − a) × cosine(query, tiêu đề sản phẩm)
```

| `a` | Ý nghĩa |
|---|---|
| `1` | Chỉ so với ảnh sản phẩm: "trông giống" (hình dáng, màu) |
| `0` | Chỉ so với tiêu đề: "là món gì" (loại sản phẩm), ít bị ảnh hưởng bởi nền và ánh sáng |
| ở giữa | Kết hợp cả hai, thường tốt nhất |

- **Hai giá trị `a` riêng:** `a_photo` cho truy vấn ảnh, `a_text` cho truy vấn chữ. Lý do là *modality gap* của CLIP: cosine giữa ảnh và chữ thường thấp hơn hẳn cosine giữa ảnh và ảnh, nên hai phần của điểm có thang đo khác nhau.
- **Vì sao ghép thành vector 1024 chiều:** dot product của `[a × query | (1 − a) × query]` với `[ảnh | tiêu đề]` cho ra **đúng** công thức trên. Chỉ cần một index, và đổi `a` lúc truy vấn được mà không phải build lại index.

## 3. Tuning `a`

- **Cách làm:** grid search `a` từ 0 tới 1, bước 0.05.
- **Đo trên tập nào:** **tập val**, tách ra từ sản phẩm train. **Không bao giờ dùng đề tên món/đề ảnh phụ** để tune, vì hai tập này đóng băng để báo cáo.
- **Chọn giá trị nào:** giá trị có Recall@10 cao nhất. Nếu hòa thì lấy MRR cao hơn. Nếu vẫn hòa thì lấy giá trị gần 0.5 hơn (an toàn hơn khi gặp dữ liệu thật).
- **Tune riêng cho từng loại truy vấn:** ra `a_photo` và `a_text`.
- **Báo cáo:** đường cong Recall@10 theo `a`, rồi kết quả trên đề tên món/đề ảnh phụ với giá trị đã chốt.
- Giá trị `a_photo`, `a_text`: *(chốt ở bước baseline)*.

## 4. Bộ nhớ và tốc độ

```
RAM của index = số sản phẩm × 1024 chiều × số byte mỗi chiều
```

Đo ngày 2026-12-15, 200 nghìn sản phẩm, laptop, 2 luồng (VM chậm hơn khoảng 2 lần):

| Cách lưu | RAM (ảnh + chữ) | Thời gian top-20 | Kết luận |
|---|---|---|---|
| numpy fp32 | 782 MiB | 14.5 ms | ❌ Vượt RAM VM |
| numpy fp16 | 391 MiB | 339 ms | ❌ Quá chậm: numpy không có BLAS cho fp16 |
| **faiss int8 (SQ8)** | **196 MiB** | **8.3 ms** | ✅ Top-1 giống hệt fp32 |

**SQ8 (scalar quantization 8-bit):** mỗi chiều được nén từ số thực 4 byte xuống 1 byte (256 mức), theo khoảng min–max của chiều đó trong catalog. Độ chính xác mất rất ít, vì với tìm kiếm chỉ cần **thứ tự** các sản phẩm đúng, không cần điểm chính xác tuyệt đối.

## 5. Metric

**Offline** (trên đề tên món/đề ảnh phụ: mỗi truy vấn biết trước sản phẩm đúng):

| Metric | Đo gì | Ví dụ |
|---|---|---|
| **Recall@10** | % truy vấn có sản phẩm đúng nằm trong top-10. **Metric chính** | 70% = 7/10 lần người dùng thấy đúng món ngay trang đầu |
| **Recall@1** | % truy vấn có sản phẩm đúng ở vị trí số 1 | |
| **MRR** (Mean Reciprocal Rank) | Trung bình của 1/vị trí: đúng ở vị trí 1 được 1 điểm, vị trí 2 được 0.5, vị trí 10 được 0.1 | Thưởng thêm khi món đúng nằm càng cao |

**Đề ảnh tự chụp** (ảnh tự chụp, người chấm): **Success@5** = % ảnh có ít nhất 1 sản phẩm **đúng loại** trong top-5.

**Online** (tính hằng đêm từ log SQLite):

| Metric | Đo gì |
|---|---|
| **CTR** | % lượt tìm có ít nhất 1 click vào sản phẩm |
| **Like rate** | like / (like + dislike) |
| **Vị trí click trung bình** | Càng nhỏ càng tốt: người dùng tìm thấy món cần ở gần đầu danh sách |

## 6. Fine-tune CLIP

- **Dữ liệu:** cặp (ảnh, tiêu đề) của **sản phẩm train**. Ảnh là ảnh `MAIN` hoặc ảnh phụ đã lọc. Sản phẩm thuộc đề tên món/đề ảnh phụ không bao giờ có trong dữ liệu train.
- **Loss: contrastive (InfoNCE đối xứng)**, giống cách CLIP được train gốc.
  - Trong mỗi batch B cặp, ảnh phải "nhận ra" đúng tiêu đề của mình giữa B tiêu đề, và tiêu đề cũng phải nhận ra đúng ảnh của mình.
  - B−1 tiêu đề còn lại đóng vai **negative**.
  - Batch càng lớn thì càng nhiều negative, model học phân biệt tốt hơn, nhưng tốn VRAM hơn.
- **Temperature:** một tham số học được, điều chỉnh độ "gắt" khi so điểm.
- **Hyperparameter** (batch size, learning rate, số epoch): *(chốt ở bước fine-tune, theo VRAM của GPU Colab)*.
- **Sau khi train:** encode lại toàn bộ catalog bằng model mới, build index mới, đánh giá lại trên đề tên món/đề ảnh phụ.

## 7. Điều kiện deploy model mới

Model mới chỉ được deploy khi **đạt cả 4 điều kiện**:

| Điều kiện | Ngưỡng |
|---|---|
| Recall@10 trên **Đề ảnh phụ** (tìm bằng ảnh) | **Tăng**, và tăng thật (xem bên dưới) |
| Recall@10 trên **Đề tên món** (tìm bằng chữ) | Không giảm quá **1 điểm %** |
| Latency p95 trên VM | Vẫn đạt SLO *(chốt ở bước dựng app)* |
| RAM peak của API | ≤ 600 MiB |

**"Tăng thật" nghĩa là gì:** đề tên món/đề ảnh phụ chỉ có vài nghìn truy vấn, nên chênh lệch nhỏ có thể chỉ là ngẫu nhiên. Dùng **bootstrap**:
1. Lấy mẫu lại truy vấn 1.000 lần.
2. Mỗi lần tính chênh lệch Recall@10 giữa model mới và model cũ.
3. Nếu **95% số lần chênh lệch đều dương** thì mới coi là tăng thật.

Deploy = đổi symlink `models/current`. Rollback = đổi symlink về bản cũ.

## 8. Đề tên món, đề ảnh phụ và fine-tune, giải thích bằng ví dụ

Hình dung app là **một người bán hàng** đứng trong kho 200 nghìn món (catalog). Khách đưa ảnh hoặc nói một câu, người bán phải lấy ra đúng món. Người bán đó là CLIP.

**Đề tên món, đề ảnh phụ = bài kiểm tra người bán.** Chưa có khách thật, nên tự soạn câu hỏi **đã biết trước đáp án**:

| Đề | Câu hỏi | Đáp án | Ví dụ |
|---|---|---|---|
| **Đề tên món** (2 000 câu) | Tiêu đề sản phẩm bỏ tên hãng, bỏ mã model, giữ 8 từ đầu | Chính sản phẩm đó | "E OSS Lens for E-Mount Cameras Silver" → ống kính Sony E 55-210mm |
| **Đề ảnh phụ** (2 000 ảnh) | Một **ảnh phụ** của sản phẩm (đã lọc bỏ infographic). Trong kho chỉ có ảnh MAIN, nên đây là ảnh người bán chưa từng thấy | Chính sản phẩm đó | Kho có ảnh tai nghe chụp thẳng nền trắng, khách đưa ảnh cùng tai nghe chụp nghiêng |

**Chấm:** người bán đưa ra 10 món. Đáp án nằm trong đó thì câu được tính đúng. Tỉ lệ câu đúng = Recall@10.
Đề **đóng băng** để mọi thay đổi (đổi `a`, đổi model, fine-tune) được chấm trên cùng một bộ đề, so trước và sau được.

**Fine-tune = dạy thêm cho người bán.** CLIP gốc học từ khoảng 400 triệu cặp (ảnh, chú thích) trên internet. Nó phân biệt được tai nghe với chuột, nhưng không giỏi phân biệt hàng na ná nhau (cáp USB-C sang Lightning với USB-C sang USB-C, ốp iPhone 13 với 14).
Fine-tune: lấy từng nhóm 256 cặp (ảnh, tiêu đề) của sản phẩm **train**, bắt CLIP ghép đúng ảnh với tiêu đề, sai thì chỉnh model. Ra một bản CLIP fine-tune để so với CLIP gốc.
Không cho học sản phẩm thuộc đề tên món/đề ảnh phụ, giống không cho học sinh xem trước đề thi.

| Bước | Làm gì | Ra |
|---|---|---|
| Baseline | bản CLIP gốc làm bài đề tên món/đề ảnh phụ trên kho 200 nghìn món | Điểm mốc |
| Fine-tune | Dạy thêm → bản fine-tune, làm lại đúng bài đó | Điểm mới |
| So sánh | Bản fine-tune hơn bản gốc thật (không do may rủi) thì deploy | Quyết định |

**Hạn chế (người dùng nêu, 2026-12-16):** đề tên món là kiểu "tìm đúng món đã biết tên". Thực tế người mua thường **không biết mình mua gì**, chỉ gõ chung chung ("tai nghe chống ồn"), khi đó có hàng trăm món đúng chứ không phải một. Đề tên món chấm kiểu truy vấn này không đúng: app trả 10 tai nghe chống ồn tốt nhưng không có món X thì vẫn bị tính sai. Đề ảnh phụ (chụp ảnh món đã thấy ngoài đời) thì vẫn sát thực tế hơn. Đã xử lý: đề chữ chính giờ là đề chữ chung chung ([thiết kế](design.md)).
