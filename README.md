# BAMBOO-1 — Mô hình AI đa ngôn ngữ tự viết bằng Rust, không dùng mạng nơ-ron

BAMBOO-1 là một mô hình ngôn ngữ nhỏ gọn viết 100% bằng Rust, **không dùng Python, không dùng
thư viện ngoài nào** (`[dependencies]` trống), và **không dùng transformer, attention, mạng nơ-ron
hay lan truyền ngược**. Từ v0.4.0 trở về trước nó chạy hoàn toàn ngoại tuyến; **v0.5.0 thêm phần
trả lời thay thế** (nhờ một dịch vụ AI đám mây tương thích OpenAI trả lời tiếp khi kho tri thức không
đủ tự tin); **v0.6.0** mở rộng thành **hai model chọn được ngay trong khung chat** — **BAMBOO-1**
(miễn phí) và **BAMBOO-2** (bản test thông minh hơn, khuyến nghị dùng) — kèm **gửi kèm ảnh để BAMBOO
xem và đọc chi tiết nội dung ảnh** (cả BAMBOO-1 lẫn BAMBOO-2; tự chuyển sang danh sách model xem ảnh
có model dự phòng), **tìm kiếm web**, **kỹ năng** (`skills/`) và **MCP** (`mcp.json`). Mỗi bản cài
gửi kèm **mã thiết bị ẩn danh** (chuỗi ngẫu nhiên, không lấy thông tin phần cứng), tôn trọng
`Retry-After` khi bị giới hạn tần suất và có thể dùng **cấu hình dự phòng** (`BAMBOO_BACKUP_*`).
Cả hai model đều được huấn luyện từ AI; BAMBOO-2 là bản fork của BAMBOO-1 nhưng thông minh hơn, trả
lời tự nhiên hơn. Mọi thông tin về dịch vụ/nhà cung cấp đám mây đều **không hiển thị** ở giao diện,
API hay dòng trạng thái. Đặt `BAMBOO_AI=0` để quay lại hành vi ngoại tuyến 100% như v0.4.0. Bản cũ v0.4.0 được giữ nguyên tại `bamboo-v0.4.0.exe` (chạy độc lập, không cần cài gì
thêm). Nó tự xây một kiến trúc riêng:

- **Bộ nhớ liên tưởng nhị phân (HDC — hyperdimensional computing)**: mỗi từ là một siêu vector
  2048 bit sinh từ hàm băm; câu được mã hoá bằng phép cộng đại số các vector từ đơn (unigram)
  và vector "buộc" (bind) của từ ghép (bigram: XOR + xoay vòng 13 bit). Độ giống nhau đo bằng
  khoảng cách Hamming.
- **Chỉ mục từ khoá BM25 (Okapi)**: tìm theo từ đã bỏ dấu; từ nào sai dấu bị phạt nhẹ (hệ số 0,7).
- **Trộn điểm**: `điểm = 0,62 × BM25_chuẩn_hoá + 0,38 × HDC`, cộng thưởng khi mục cùng ngôn ngữ
  với câu hỏi (+0,06) và khi câu hỏi trùng nguyên văn một câu hỏi mẫu (+0,30). Cổng tin cậy hai mức
  (độ phủ ≥ 0,64 và điểm ≥ 0,36; hoặc độ phủ ≥ 0,41 và điểm ≥ 0,53). Không đủ tin cậy thì
  mô hình **từ chối trả lời** ("Tôi chưa biết câu này…" / "I don't know this one yet…" /
  "这个我还不知道…") thay vì bịa.
- **Sửa lỗi gõ**: Levenshtein có chặn trên khoảng cách đối với từ vựng trong chỉ mục; nếu từ không
  có trong chỉ mục thì tra từ điển vốn từ 3 ngôn ngữ (231.832 từ) để gợi ý từ gần nhất.
- **Ba ngôn ngữ (Việt – Anh – Trung)**: `src/lang.rs` nhận diện ngôn ngữ câu hỏi (chữ Hán → Trung,
  dấu tiếng Việt → Việt, còn lại đếm từ khoá); `src/text.rs` tách chữ Hán thành unigram + bigram.
  Tầng trò chuyện, lập trình, tính toán, luật giờ/ngày, thông báo "chưa biết" đều trả lời đúng
  ngôn ngữ người dùng hỏi.

## Có gì mới trong v0.6.0 — tài khoản & 10.000 credits/ngày, lịch sử chat + ngữ cảnh thật, admin panel, reasoning Low→Max, ô chọn model, xem ảnh, mã thiết bị ẩn danh, web search, kỹ năng, MCP

1. **Ô chọn model nằm ngay trong khung chat** (kiểu Antigravity): góc dưới bên trái ô nhập là nút
   pill **"BAMBOO-1 · Miễn phí ▾"** (đổi theo model đang chọn); bấm vào mở bảng chọn **hướng lên
   trên**, liệt kê **BAMBOO-1** (nhãn "Miễn phí") và **BAMBOO-2** (nhãn "Test · Khuyến nghị") kèm mô
   tả từng model, dấu tích ở model đang chọn và dòng ghi chú: *cả hai model đều được huấn luyện từ
   AI; BAMBOO-2 là bản fork của BAMBOO-1 nhưng thông minh hơn, trả lời tự nhiên hơn — chúng tôi khuyên
   dùng BAMBOO-2*. Đổi model thì tiêu đề, lời giới thiệu, tên trên logo và tiêu đề tab đổi theo; lựa
   chọn nhớ trong trình duyệt (`localStorage`, khóa `bamboo.model.v1`); mặc định lấy từ
   `GET /api/models` (`default: "bamboo-1"`). Điều khiển bằng bàn phím: `↑`/`↓` mở và di chuyển,
   `Home`/`End`, `Enter`/`Space` chọn, `Esc` đóng, `Tab` hoặc bấm ra ngoài thì đóng. Mỗi câu hỏi gửi
   kèm `"model": "bamboo-1" | "bamboo-2"` trong `POST /api/ask`. Ô chọn cũ ở thanh bên đã bỏ.
   Kho tri thức có thêm 3 mục `bamboo-01..03` (cùng cập nhật `self-01`, `self-03`, lời chào của
   `chat.rs`) để chính BAMBOO trả lời được các câu "bamboo-2 là gì", "nên dùng model nào"…
2. **Gửi kèm ảnh → tự động chuyển tới model xem ảnh.** Trong khung chat có nút **kẹp giấy** (cạnh nút
   chọn model); ngoài ra có thể **dán ảnh** từ bộ nhớ tạm (Ctrl+V) hoặc **kéo thả** ảnh vào khung chat.
   Tối đa **3 ảnh** mỗi câu hỏi (PNG, JPEG, WEBP, GIF — tệp tới 25 MB); ảnh được giữ nét để model đọc
   rõ chữ nhỏ: ảnh có cạnh dài > 1600 px hoặc nặng > 2,2 MB được trình duyệt thu nhỏ bằng canvas về
   JPEG ≤ 1600 px (chất lượng 0,90; nếu vẫn > 3 MB thì 1280 px / 0,84 rồi 1024 px / 0,78); ảnh nhỏ
   hơn (ví dụ ảnh chụp màn hình 1280×860) được gửi nguyên bản. Dải xem trước hiện ảnh thu nhỏ kèm nút
   xóa và ghi chú *"Ảnh sẽ được BAMBOO xem và đọc chi tiết — tự chuyển sang model xem ảnh (kể cả khi
   đang chọn BAMBOO-1), bạn không cần đổi model."* Tin nhắn người dùng hiển
   thị ảnh thu nhỏ (bấm để mở ảnh đầy đủ); khi chờ, bong bóng máy hiện **"Đang xem ảnh…"**; gửi được
   ảnh mà không cần gõ chữ. Lịch sử chat chỉ lưu ảnh thu nhỏ 240 px (JPEG 0,62) để không tràn
   `localStorage`; nếu vẫn đầy thì tự bỏ ảnh ở tin cũ. Nút **Thử lại** gửi lại cả ảnh.
   - **API:** `POST /api/ask` nhận thêm `"images": [{"mime": "image/png", "data": "<Base64>"}, …]` hoặc
     chuỗi data URL `"data:image/png;base64,…"` (cả hai dạng); tối đa 3 ảnh, mỗi ảnh ≤ 3 MB sau khi
     giải mã. Ảnh sai định dạng / quá lớn / Base64 hỏng → HTTP 400 kèm lỗi tiếng Việt rõ ràng
     (`MAX_BODY_BYTES` = 14 MB). Ảnh hợp lệ được chuẩn hoá Base64 lại bằng `src/b64.rs` (mới, thuần
     std: `encode` / `decode`, 2 test).
   - **CLI:** `bamboo --ask "Mô tả ảnh này" --image duong-dan.png` (viết tắt `-i`, lặp lại được tối đa
     3 lần; nhận `.png .jpg .jpeg .webp .gif`, mỗi tệp ≤ 3 MB).
   - **Bộ máy:** `Engine::ask_with_images(text, &[Image])` — hễ có ảnh là **bỏ qua kho tri thức, tìm
     kiếm web, kỹ năng và MCP**, gọi thẳng danh sách model xem ảnh `llm_vision: Vec<llm::Config>` với
     lời nhắn hệ thống (kèm `llm::image_note`: quan sát kỹ vật thể/bố cục/màu sắc, **chép chính xác
     chữ, số, nhãn, mã lỗi, bảng/biểu đồ**, giải thích ảnh chụp màn hình, nêu loại biểu đồ/trục/số
     liệu/xu hướng, xem lần lượt từng ảnh nếu có nhiều ảnh, và **được phép trả lời chi tiết 150–350 từ
     — ưu tiên hơn giới hạn ~120 từ thông thường**; câu hỏi trống thì dùng `llm::default_image_question`
     mô tả chi tiết) và `Msg::UserImages`. Chuẩn OpenAI (https): `content` dạng mảng
     `[{"type":"text",…},{"type":"image_url","image_url":{"url":"data:<mime>;base64,…","detail":"high"}}]`
     (`detail: "high"` để model đọc kỹ chữ nhỏ); Ollama (loopback): `content` văn bản + `"images":
     ["<base64>", …]`. `max_tokens` = 900 (đủ chỗ cho ảnh nhiều chữ), `curl max-time` = 90 giây.
     Kết quả trả về `Kind::Llm`, `doc_id: null`; web API vẫn im lặng (`kind: "gen"`, `label: "trả lời"`,
     `detail: ""`), còn CLI ghi `gửi kèm ảnh · BAMBOO-1 3514 ms (xem ảnh)` — luôn là tên model BAMBOO
     đang chọn (BAMBOO-1 hoặc BAMBOO-2) kèm nhãn `(xem ảnh)`, không có tên riêng nào khác.
   - **Nhiều model xem ảnh, tự chuyển khi lỗi:** `llm::vision_configs()` trả danh sách thử lần lượt —
     mặc định 3 model (khai báo trong `src/llm.rs`): model đa năng nhanh (https) là chính, rồi 2 model
     thị giác miễn phí khác làm dự phòng; đổi bằng `BAMBOO_VISION_MODELS=<model-chính>,<model-dự-phòng>,…`
     hoặc `BAMBOO_VISION_MODEL` (một model). Mỗi model có ô tạm nghỉ riêng (`vision_fail_until[i]`); model
     trước bị 429/503/quá tải/lỗi thì thử ngay model kế tiếp và tạm nghỉ đúng `Retry-After` (mặc định
     60 giây cho 429, 30 giây cho 503, 20 giây cho lỗi khác) — lần hỏi sau đi thẳng model còn dùng
     được. Thành công nhờ model dự phòng thì chi tiết ghi thêm `· dự phòng`. Tất cả đều đang tạm nghỉ
     hoặc lỗi → BAMBOO trả lời trung thực: *"Tôi chưa xem được ảnh lúc này. Bạn thử lại sau ít phút
     nhé."* (kèm bản English/中文). `BAMBOO_AI=0` và `--eval` tắt luôn phần xem ảnh.
   - **Cấu hình:** `BAMBOO_VISION_URL` (mặc định dùng chung `BAMBOO_LLM_URL`), `BAMBOO_VISION_MODEL` /
     `BAMBOO_VISION_MODELS`, `BAMBOO_VISION_KEY` (mặc định đọc khoá của dịch vụ đám mây →
     `BAMBOO_LLM_KEY`), `BAMBOO_VISION_STYLE`; loopback mặc định `llava`.
   - **Đã thử thật ngày 28/12/2026** (không cần khoá): ảnh chụp màn hình giả lập 1280×860 có bảng 5 mặt
     hàng, biểu đồ cột 6 tháng, thông báo lỗi `PAY-GW-502-07`, bảng trạng thái và dòng lệnh `curl` —
     model trả lời tiếng Việt đọc **đúng toàn bộ tên hàng, số lượng, đơn giá, thành tiền, tổng
     1.524.000 ₫, 6 giá trị biểu đồ, nguyên văn thông báo lỗi và mã lỗi** trong ~11 giây (lần khác 53
     giây khi dịch vụ bận); ảnh chụp chú chó con trên sàn gỗ mô tả đúng màu lông, tư thế, ánh sáng,
     vân gỗ trong ~3,3 giây. Các model miễn phí khác cùng lúc đó: model thị giác miễn phí thứ nhất →
     HTTP 429 (hết hạn mức phía nhà cung cấp), model thị giác miễn phí thứ hai → HTTP 503 (dịch vụ
     kiểm duyệt tạm lỗi), model định tuyến tự động khác → 504 hoặc 36 giây không có nội dung, một model
     omni → quá 90 giây, model văn bản miễn phí → HTTP 400 (chỉ nhận văn bản), các model tự động cao
     cấp hơn → HTTP 401 (cần khoá trả phí) — nên chúng chỉ là dự phòng, còn model đa năng nhanh là
     model chính.
3. **Không hiển thị bất cứ gì liên quan tới dịch vụ/nhà cung cấp đám mây.** `GET /api/models` chỉ còn
   `id`, `name`, `tag`, `desc`, `recommended` (đã bỏ trường chỉ tên dịch vụ); giao diện, HTML/JS và
   API không chứa tên dịch vụ, tên model nền hay nhà cung cấp nào (có test khẳng định). Dòng chi tiết công khai
   chỉ nêu tên model BAMBOO đang chọn (`BAMBOO-1`, `BAMBOO-2`), nhãn `(xem ảnh)`, `· dự phòng` và
   nhãn `tự động`; `--ai` và `/thongke` hiện `đám mây (https) · model tự động`; dòng trace chỉ ghi
   `[llm] model xem ảnh trả lời (tự động · 3514 ms)` / `[mcp] tự động yêu cầu …`. Tên model nền và
   địa chỉ dịch vụ chỉ nằm trong
   mã nguồn/biến môi trường, không xuất hiện trên màn hình người dùng.
4. **Hai hồ sơ model, cùng một giao thức OpenAI.** `llm::Profile::{Bamboo1, Bamboo2}`:

   | Hồ sơ | Vai trò | Model mặc định (không có khoá) | Biến môi trường riêng |
   |---|---|---|---|
   | BAMBOO-1 | miễn phí | model văn bản miễn phí mặc định | `BAMBOO_LLM_URL`, `BAMBOO_LLM_MODEL`, `BAMBOO_LLM_KEY`, `BAMBOO_LLM_STYLE` |
   | BAMBOO-2 | test, thông minh hơn, khuyến nghị | model đa năng nhanh mặc định; có khoá → model cân bằng | `BAMBOO2_URL`, `BAMBOO2_MODEL`, `BAMBOO2_KEY`, `BAMBOO2_STYLE` |

   `BAMBOO2_URL` không đặt thì dùng chung `BAMBOO_LLM_URL`; khoá đọc lần lượt `BAMBOO2_KEY` → biến
   khoá dự phòng của dịch vụ đám mây (xem `src/llm.rs`) → `BAMBOO_LLM_KEY`. Model nền nào đã chọn
   cũng **không lộ ra giao diện** (xem mục 3). Hồ sơ nào lỗi thì tạm nghỉ 20 giây riêng, không ảnh
   hưởng hồ sơ kia; BAMBOO-2 tắt thì không âm thầm gọi BAMBOO-1. `--model bamboo-1|bamboo-2` (hoặc
   `BAMBOO_MODEL`) chọn model mặc định cho CLI lẫn `--web`; trong REPL đổi bằng `/model`.
5. **Lai lịch model nằm trong lời nhắn hệ thống.** `llm::system_prompt` (3 ngôn ngữ) nói rõ với
   model nền: nó đang trả lời với danh nghĩa BAMBOO-1 hay BAMBOO-2; **cả hai được huấn luyện từ AI**;
   **BAMBOO-2 là fork của BAMBOO-1 nhưng thông minh hơn, trả lời tự nhiên hơn**; không nhắc tới model
   nền, nhà cung cấp hay việc chuyển tiếp.
6. **Tìm kiếm web thật khi cần** (`src/websearch.rs`). Chỉ khi rơi vào phần trả lời thay thế và câu
   hỏi đủ nội dung (≥ 2 từ, ≥ 8 ký tự chữ/số), BAMBOO tìm DuckDuckGo (bản HTML, không cần khoá),
   bóc tiêu đề/trích đoạn, tải đọc tối đa 1 trang đầu rồi tóm tắt, và đưa tối đa 4 kết quả vào ngữ
   cảnh cho model. Bật/tắt bằng `BAMBOO_SEARCH=0`. Dòng trace ghi `web=N nguồn`. Không tìm web khi
   câu hỏi có ảnh.
7. **Kỹ năng dạng tệp Markdown** (`src/skills.rs`, thư mục `skills/`, đổi bằng `BAMBOO_SKILLS_DIR`).
   Mỗi tệp có frontmatter `name`, `description`, `triggers` (cách nhau dấu phẩy) và phần hướng dẫn.
   Câu hỏi khớp trigger (so khớp trọn cụm, không phân biệt dấu) thì hướng dẫn của kỹ năng được chèn
   vào lời nhắn hệ thống (`kỹ năng=<tên>` trong trace). Kèm sẵn 5 kỹ năng: `tom-tat`, `giai-thich-code`,
   `viet-email`, `dich-thuat`, `ke-hoach`. Xem danh sách: `bamboo --skills` hoặc `/ky-nang`.
8. **MCP client qua stdio** (`src/mcp.rs`, cấu hình `mcp.json` hoặc `BAMBOO_MCP_CONFIG`). Đọc
   `{"servers":[{"name","command","args"}]}`, khởi động tiến trình con, bắt tay JSON-RPC 2.0
   (`initialize` → `notifications/initialized` → `tools/list`), gom công cụ thành tên
   `<server>__<tool>` (chữ thường, ≤ 64 ký tự) và gửi cho model dưới dạng `tools` chuẩn OpenAI. Model
   yêu cầu gọi công cụ thì BAMBOO thực thi `tools/call`, trả kết quả (≤ 3.000 ký tự) lại cho model,
   tối đa 4 lượt (lượt cuối không gửi công cụ để buộc trả lời bằng văn bản). `mcp.json` mẫu trỏ tới
   chính BAMBOO chạy như MCP server demo: `bamboo --mcp-demo` với 3 công cụ `gio_hien_tai`,
   `tinh_toan`, `dem_tu`. Mỗi yêu cầu chờ tối đa 20 giây (đọc stdout qua luồng riêng +
   `recv_timeout`), server treo không làm kẹt BAMBOO. Trace ghi `[mcp] tự động yêu cầu N công cụ: …`
   và `mcp=N công cụ`.
9. **Vẫn 0 crate ngoài.** Toàn bộ JSON (phân tích + ghi), Base64, HTTP JSON-RPC, quản lý tiến trình
   con đều viết bằng thư viện chuẩn; `src/json.rs` là bộ phân tích/ghi JSON mới (độ sâu tối đa 64, xử
   lý surrogate pair, từ chối dữ liệu hỏng).
10. **Gửi yêu cầu bằng IP của chính máy người dùng + mã thiết bị ẩn danh.** BAMBOO chạy ngay trên máy
    người dùng nên mọi yêu cầu đi trực tiếp từ máy đó tới dịch vụ (không qua máy chủ trung gian) — IP
    chính là IP của người dùng. Kèm theo, mỗi bản cài có **mã thiết bị ẩn danh** (32 ký tự hex ngẫu
    nhiên, sinh một lần, lưu ở `%LOCALAPPDATA%/BAMBOO/device_id.txt`, `~/.bamboo/device_id.txt` hoặc
    tệp tạm; **không lấy thông tin phần cứng, không định danh cá nhân**) gửi trong tiêu đề
    `X-Device-Id` và trường `user` (chuẩn OpenAI) của mọi yêu cầu https — để dịch vụ, nếu có hỗ trợ,
    phân bổ hạn mức theo thiết bị thay vì chỉ theo IP. Tắt bằng `BAMBOO_DEVICE_ID=0`; đổi tệp lưu bằng
    `BAMBOO_DEVICE_ID_FILE`; đặt mã riêng bằng `BAMBOO_DEVICE_ID=<mã 4–64 ký tự chữ/số/.-_>`. Loopback
    (Ollama) không gửi mã. `--ai` in dòng *Mã thiết bị ẩn danh: bật — mã ẩn danh abcd…wxyz*.
11. **Tôn trọng giới hạn tần suất (`Retry-After`) và cấu hình dự phòng.** Khi dịch vụ trả HTTP 429
    (giới hạn tần suất) hoặc 503 (quá tải), BAMBOO đọc tiêu đề `Retry-After` (số giây) và tạm nghỉ
    đúng bằng thời gian đó — mặc định 60 giây cho 429, 30 giây cho 503 nếu không có tiêu đề, chặn
    trong khoảng 10–900 giây; lỗi khác nghỉ 20 giây. Nếu đặt `BAMBOO_BACKUP_URL` (+
    `BAMBOO_BACKUP_MODEL`, `BAMBOO_BACKUP_KEY`, `BAMBOO_BACKUP_STYLE` — ví dụ Ollama cục bộ hoặc một
    khoá riêng), câu hỏi chữ đang gặp hồ sơ chính bị giới hạn/lỗi sẽ **tự thử cấu hình dự phòng** ngay
   (chi tiết có `· dự phòng`); ảnh không gửi sang bản dự phòng. `--ai` in thêm dòng *Dự phòng (khi bị
   giới hạn)*.
12. **Kho tri thức chỉ trả lời khi đúng câu hỏi — câu lạc đề chuyển cho model đang chọn (BAMBOO-2).**
    Trước đây câu "vũ trụ có bao nhiêu sao" hay "vũ trụ là j" bị kho tri thức trả lời nhầm bằng mục
    *"vũ trụ bao nhiêu tuổi"* (`sci-15`, nhãn `tri thức`) chỉ vì trùng hai từ "vũ trụ" — không phải
    model khác trả lời, mà là kho nội bộ của BAMBOO khớp nhầm mục. `Engine::cand_matches_question`
    (`src/engine.rs`) nay lọc từng ứng viên trước khi chấm điểm:
    - nhận diện **loại câu hỏi** (`QKind`: định nghĩa / vì sao / khi nào / ở đâu / ai / thế nào / số
      lượng / lựa chọn / có-không) bằng `question_kind`; câu **định nghĩa** ("X là gì") và câu **đếm
      số lượng** ("X có bao nhiêu Y") chỉ khớp mục cùng loại — câu định nghĩa không bao giờ nhận mục
      "bao nhiêu tuổi" và ngược lại;
    - câu đếm số lượng: danh từ đứng ngay sau cụm hỏi (`quant_head_token`: "… bao nhiêu **sao**",
      "how many **stars**") phải có trong câu hỏi mẫu; tự bỏ qua từ chỉ số lượng/đơn vị đo ("mấy
      **nghìn cây số**", "bao nhiêu **km**", "cách đây bao nhiêu **năm**") để không lọc nhầm câu hợp lệ;
    - câu định nghĩa: chủ thể câu hỏi mẫu không được rộng hơn chủ thể người dùng hỏi ("vũ trụ là gì"
      không khớp "hố đen vũ trụ là gì" hay "vũ trụ nghĩa mặt chữ là gì");
    - câu hỏi mẫu khớp phải đạt ≥ 3/4 số từ khoá chung của câu hỏi mẫu khớp nhất nói chung; mục có
      nhiều câu hỏi mẫu chỉ cần **một** câu thoả tất cả điều kiện.
    Không còn ứng viên nào khớp → câu hỏi đi thẳng sang model người dùng đang chọn (BAMBOO-2/BAMBOO-1,
    `kind: "gen"`, nhãn "trả lời"); `BAMBOO_AI=0` thì trả lời trung thực "Tôi chưa biết câu này". Câu
    đúng vẫn do kho trả lời tức thì (ví dụ "thủ đô của Việt Nam là gì" → `geo-01`, ~0,05 giây; "vũ
    trụ bao nhiêu tuổi" → `sci-15`). `--explain` in thêm loại câu hỏi và đánh dấu `[bị lọc: …]` cho
    từng ứng viên. Kết quả `--eval`: **74/80 = 92,5%** câu tri thức, **20/20 = 100%** câu ngoài phạm vi
    (không bịa), **36/36 = 100%** câu kỹ năng. Đồng thời dọn 5 mục rác do tự học web sinh ra trong
    `bamboo_memory.tsv` (menu/tiêu đề tin tức: `hoc-001`, `hoc-006`…`hoc-009`) — chúng từng được dùng
    để trả lời "vũ trụ là gì" bằng văn bản điều hướng của trang báo.
13. **Model đang chọn trả lời trực tiếp, kho tri thức chỉ dự phòng.** Mặc định `kb_first = false`:
    sau các tầng luật/chào/toán/code, câu hỏi đi thẳng sang BAMBOO-1 hoặc BAMBOO-2 (không còn bị
    kho nội bộ chặn và trả lời cứng nhắc). Kho tri thức hơn 4.000 mục vẫn tự động nhận vai trò dự
    phòng khi model tắt / đang tạm nghỉ / gọi lỗi, hoặc khi bật **"Ưu tiên kho tri thức nội bộ"**
    trong bảng chọn model (lưu trong trình duyệt, gửi `"kb": true`) / đặt `BAMBOO_KB_FIRST=1` máy chủ.
    `--explain` luôn bật kho để chẩn đoán truy hồi; `--eval` tắt model để đo riêng kho.
14. **Tài khoản, đăng nhập, 10.000 credits/ngày và lịch sử chat riêng (`src/accounts.rs`).** Mọi
    tài khoản đăng ký được miễn phí **10.000 credits/ngày** (đặt lại nửa đêm giờ địa phương, mặc định
    UTC+7, đổi bằng `BAMBOO_TZ_OFFSET_HOURS`). Mật khẩu băm PBKDF2-HMAC-SHA256 (20.000 vòng, muối
    ngẫu nhiên 32 byte) tự cài đặt bằng std, phiên đăng nhập lưu cookie `HttpOnly; SameSite=Lax` và
    tệp cục bộ; dữ liệu nằm trong `%LOCALAPPDATA%/BAMBOO` (đổi bằng `BAMBOO_DATA_DIR`).
    - **Chữ (BAMBOO-1 & BAMBOO-2) miễn phí**; trừ credit khi **gửi kèm ảnh** (`2 × số token trong
      câu trả lời của AI`) hoặc khi bật **tia sét ⚡** (`1 × số token trong câu trả lời của AI`;
      mỗi từ tiếng Việt/Anh hoặc mỗi chữ Hán = 1 token). Hết hạn mức → HTTP 402 kèm thông báo rõ
      ràng; hạn mức đặt lại ngày hôm sau.
    - **Lịch sử chat lưu theo từng tài khoản** trên máy chủ (`chats/<user>/index.json` và
      `<thread>.json`): danh sách đề xuất bên trái được thay bằng danh sách cuộc trò chuyện (mở lại,
      xoá bằng 2 lần bấm, cuộc trò chuyện mới). Mỗi lượt `/api/ask` nạp lại các lượt hỏi–đáp của đúng
      cuộc trò chuyện đang mở vào `ContextMemory` **và** gửi thành tin nhắn `user`/`assistant` thật
      cho LLM → AI nhớ ngữ cảnh thật sau khi tải lại trang, không lẫn giữa các tài khoản. Giao diện
      hiển thị số lượt/token ngữ cảnh và thanh credits còn lại.
15. **Thanh trượt 7 mức suy luận Minimal → Ultra + tia sét ⚡, có hiệu ứng (cả 2 model).** Nút pill
    trong khung chat hiện tên model + nhãn mức; bấm mở bảng với **animation mở/up-pop**, tiêu đề mức
    đổi có hiệu ứng, thanh trượt **gradient xanh dương (dưới Ultra) → tím (riêng Ultra)** với núm
    trắng, phần **sau núm trắng về màu nền theo chủ đề** (`--reasoning-empty`: trắng ở sáng, đen ở
    tối), sao lấp lánh, nút đặt lại Medium, bấm trực tiếp vào tên mức để nhảy tới, và 7 nấc
    `Minimal / Low / Medium / High / Very High / Max / Ultra` (nhớ trong trình duyệt, gửi
    `"reasoning": "minimal"|"low"|"medium"|"high"|"very-high"|"max"|"ultra"`). Mỗi cấp tăng dần
    `max_tokens` (500 → 4.096), thêm hướng dẫn độ sâu riêng bằng 3 ngôn ngữ và gửi `reasoning_effort`
    chuẩn (`low`/`medium`/`high`); nếu model từ chối tham số (400/422) tự gửi lại không có tham số.
    **Nút tia sét ⚡** (`"turbo": true`, `BAMBOO_TURBO=1`): dùng hồ sơ model nhanh nhất (~1,5×), bỏ
    tìm kiếm web/MCP để phản hồi nhanh hơn nhưng ép suy luận `Ultra`; tính **1 credit / token phản
    hồi** (hiện rõ trong toast và `turbo_credits`). Mặc định CLI: `BAMBOO_REASONING=medium`.
    Trên điện thoại (≤ 640 px): ẩn bớt nhãn dư, bảng chọn mở dạng bottom-sheet toàn chiều ngang,
    toast gọn ở dưới → không chồng chéo.
16. **Bảng quản trị tại `/admin` (nút "Quản trị" ở thanh bên).** Mật khẩu quản trị mặc định do người
    dùng đặt (`BAMBOO_ADMIN_PASSWORD` để đổi; trong source chỉ lưu băm PBKDF2, không lưu mật khẩu
    thô), phiên quản trị tách riêng cookie `bamboo_admin`. Panel liệt kê mọi tài khoản (đã dùng,
    credit tặng, còn lại, số chat), cho phép **tặng credit** (cộng vào hạn mức, giữ qua các ngày),
    **reset credit đã dùng hôm nay**, **vào bất kỳ tài khoản nào** (tạo phiên đăng nhập thật để trò
    chuyện) và **xem chat** của từng tài khoản (danh sách hội thoại + toàn bộ nội dung).

```bash
bamboo --model bamboo-2 --web                # mở web với BAMBOO-2 làm mặc định
bamboo --model bamboo-2 --ask "Giá vàng hôm nay bao nhiêu"   # → BAMBOO-2 … · web=3 nguồn · mcp=3 công cụ
bamboo --ask "Mô tả ảnh này" --image anh.png  # có ảnh → tự chuyển model xem ảnh (→ gửi kèm ảnh · BAMBOO-1 … (xem ảnh))
bamboo --ai                                  # trạng thái 2 hồ sơ + model xem ảnh (kèm số model dự phòng) + dự phòng + mã thiết bị + web + kỹ năng + MCP
bamboo --skills                              # liệt kê kỹ năng trong skills/
BAMBOO_SEARCH=0 bamboo …                     # tắt tìm kiếm web
BAMBOO2_MODEL=<ten-model> BAMBOO2_KEY=... bamboo --model bamboo-2 --web   # BAMBOO-2 có khoá / model riêng
BAMBOO_VISION_MODEL=llava BAMBOO_VISION_URL=http://127.0.0.1:11434 bamboo --web  # model xem ảnh cục bộ (Ollama)
BAMBOO_VISION_MODELS="<model-chính>,<model-dự-phòng>" bamboo --web  # danh sách model xem ảnh thử lần lượt
BAMBOO_BACKUP_URL=http://127.0.0.1:11434 BAMBOO_BACKUP_MODEL=qwen2.5:0.5b bamboo --web  # dự phòng khi bị giới hạn
BAMBOO_DEVICE_ID=0 bamboo --web              # tắt mã thiết bị ẩn danh
printf '{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n' | bamboo --mcp-demo  # thử MCP server demo
```

| Biến môi trường (mới trong v0.6.0) | Mặc định | Ý nghĩa |
|---|---|---|
| `BAMBOO_MODEL` | `bamboo-1` | model mặc định: `bamboo-1` \| `bamboo-2` |
| `BAMBOO2_URL` / `BAMBOO2_MODEL` / `BAMBOO2_KEY` / `BAMBOO2_STYLE` | dùng chung URL với BAMBOO-1; model đa năng nhanh (không khoá) / model cân bằng (có khoá) | cấu hình riêng cho BAMBOO-2 |
| `BAMBOO_VISION_URL` / `BAMBOO_VISION_MODEL` / `BAMBOO_VISION_KEY` / `BAMBOO_VISION_STYLE` | URL dùng chung với BAMBOO-1; model đa năng nhanh (https) hoặc `llava` (loopback); khoá dùng chung | model xem ảnh chính, chỉ gọi khi câu hỏi có ảnh |
| `BAMBOO_VISION_MODELS` | 3 model xem ảnh mặc định (khai báo trong `src/llm.rs`; https) | danh sách model xem ảnh cách nhau bởi dấu phẩy, thử lần lượt: chính → dự phòng (ưu tiên hơn `BAMBOO_VISION_MODEL`) |
| `BAMBOO_BACKUP_URL` / `BAMBOO_BACKUP_MODEL` / `BAMBOO_BACKUP_KEY` / `BAMBOO_BACKUP_STYLE` | tắt | cấu hình dự phòng cho câu hỏi chữ khi hồ sơ chính bị giới hạn/lỗi (bắt buộc có model nếu dùng https) |
| `BAMBOO_DEVICE_ID` | bật (mã ngẫu nhiên) | `0`/`off`/`false`/`no` → tắt mã thiết bị; hoặc đặt mã riêng 4–64 ký tự chữ/số/`-`/`_`/`.` |
| `BAMBOO_DEVICE_ID_FILE` | `%LOCALAPPDATA%/BAMBOO/device_id.txt` (Windows) · `~/.bamboo/device_id.txt` | đổi tệp lưu mã thiết bị ẩn danh |
| `BAMBOO_KB_FIRST` | tắt | `1`/`true` → ưu tiên kho tri thức nội bộ (trả lời tức thì, không gọi model); mặc định model trả lời trực tiếp, kho chỉ dự phòng |
| `BAMBOO_REASONING` | `medium` | mức suy luận mặc định: `minimal` \| `low` \| `medium` \| `high` \| `very-high` \| `max` \| `ultra` |
| `BAMBOO_TURBO` | tắt | `1` → bật tia sét ⚡ (nhanh ~1,5× + suy luận Ultra, 1 credit/token phản hồi) |
| `BAMBOO_DATA_DIR` | `%LOCALAPPDATA%/BAMBOO` (Windows) · `~/.bamboo` | thư mục lưu tài khoản, phiên đăng nhập và lịch sử chat |
| `BAMBOO_ADMIN_PASSWORD` | băm mật khẩu mặc định trong `src/accounts.rs` | đổi mật khẩu quản trị `/admin` |
| `BAMBOO_TZ_OFFSET_HOURS` | `7` (UTC+7) | múi giờ để đặt lại 10.000 credits/ngày lúc 00:00 |
| `BAMBOO_SEARCH` | bật | `0` / `off` / `false` / `no` → tắt tìm kiếm web |
| `BAMBOO_MCP_CONFIG` | `./mcp.json` nếu có | đường dẫn tệp cấu hình MCP |
| `BAMBOO_SKILLS_DIR` | `./skills` | thư mục chứa tệp kỹ năng `.md` |

**Lưu ý kỹ thuật (dành cho chủ máy):** cả hai hồ sơ văn bản và các model xem ảnh đều gọi dịch vụ đám
mây mặc định theo chuẩn OpenAI (địa chỉ và tên model khai báo trong `src/llm.rs`; đổi được bằng biến
môi trường ở bảng trên), không cần khoá cho pool miễn phí. Khi thử ngày 28/12/2026: model văn bản
miễn phí trả lời được nhưng chậm (1–15 giây, đôi khi chèn từ ngoại ngữ), model đa năng nhanh trả lời
tiếng Việt sạch và nhanh hơn (~3 giây) nên được chọn làm mặc định cho BAMBOO-2 khi không có khoá;
model cân bằng đòi khoá trả phí (HTTP 401 nếu thiếu). Với ảnh: chỉ model đa năng nhanh (mặc định)
trả lời ổn định — đọc đúng bảng biểu, số liệu, mã lỗi trong ảnh chụp màn hình
1280×860 (khoảng 11 giây; lần khác 53 giây khi dịch vụ bận) và mô tả ảnh chụp trong ~3,3 giây; các
model miễn phí khác lúc thử đều lỗi (429 hết hạn mức, 503 kiểm duyệt, 504, quá 90 giây) nên chỉ xếp
làm dự phòng. **Yêu cầu gửi đi:** từ máy người dùng (IP của máy), kèm `X-Device-Id` + `user` (mã
thiết bị ẩn danh, tắt bằng `BAMBOO_DEVICE_ID=0`); bị 429/503 thì nghỉ theo `Retry-After` rồi thử
cấu hình dự phòng nếu có. **Lưu ý riêng tư:** pool miễn phí có thể bị nhà cung cấp ghi log/huấn
luyện, tìm kiếm web gửi truy vấn tới DuckDuckGo, và ảnh gửi kèm cũng được tải lên dịch vụ đám mây —
không dùng cho dữ liệu nhạy cảm; đặt `BAMBOO_AI=0` (và `BAMBOO_SEARCH=0`) để chạy ngoại tuyến 100%,
hoặc trỏ `BAMBOO_VISION_URL` về Ollama cục bộ (`llava`). Mã thiết bị chỉ là chuỗi ngẫu nhiên, không
chứa thông tin phần cứng hay cá nhân, và không làm thay đổi IP gửi đi.

## Có gì mới trong v0.5.0 — trả lời thay thế im lặng qua dịch vụ AI đám mây (`src/llm.rs`)

1. **Chỉ gọi khi BAMBOO không đủ tự tin.** Câu trong kho tri thức, trò chuyện, code, toán, luật
   giờ/ngày vẫn do BAMBOO trả lời ngay (vài mili giây, không gọi mạng). Chỉ khi truy hồi ra
   "chưa chắc" / "chưa biết" (hoặc câu không có từ khoá nội dung) mới gọi LLM thay thế.
2. **Mặc định là dịch vụ đám mây miễn phí, không cần khoá API.** Gọi chuẩn OpenAI trên https (địa
   chỉ và model mặc định khai báo trong `src/llm.rs`; dịch vụ tự xoay vòng các model miễn phí trong
   pool). Có thể đặt khoá riêng bằng `BAMBOO_LLM_KEY`.
3. **Không thêm crate nào.** Dịch vụ `https://` được gọi bằng `curl` có sẵn của hệ điều hành
   (Windows 10+ có `curl.exe`), body ghi ra tệp tạm, khoá API truyền qua stdin dạng tệp cấu hình
   `-K -` nên không lộ trong danh sách tham số tiến trình. LLM cục bộ loopback (Ollama /
   llama.cpp) vẫn hỗ trợ qua `TcpStream` thuần khi đặt `BAMBOO_LLM_URL=http://127.0.0.1:11434`
   (hoặc `http://127.0.0.1:8080/v1`).
4. **RAG nhẹ kèm ngữ cảnh.** Gửi kèm tối đa 3 mục tri thức gần nhất (câu hỏi cắt 100 ký tự, câu
   trả lời cắt 400 ký tự) và 3 lượt hội thoại gần đây; lời nhắn hệ thống yêu cầu trả lời ngắn
   (~120 từ), đúng ngôn ngữ người dùng, không bịa, **không nhắc tới model/nhà cung cấp/việc
   chuyển tiếp**.
5. **Im lặng với người dùng cuối.** Web API trả `kind: "gen"`, `label: "trả lời"`, `detail: ""`,
   `doc_id: null` — giao diện hiện pill "trả lời" như một câu trả lời thường của BAMBOO, không
   lộ tên model, không lộ nhà cung cấp, không có nút Đúng/Sai. Chủ máy vẫn xem được trạng thái bằng
   `bamboo --ai`, `--stats`/`/thongke` và `--ask` (dòng `[AI thay thế · …]`).
6. **Chịu lỗi trung thực.** Dịch vụ lỗi / hết hạn mức / mạng đứt / model hết token suy luận →
   BAMBOO quay về đúng câu "Tôi chưa biết câu này…" của mình và tạm nghỉ gọi thay thế 20 giây
   để câu ngoài phạm vi không phải chờ mạng. `--eval` luôn tắt phần thay thế để đo đúng năng
   lực kho tri thức (kết quả giữ nguyên 74/80 · 20/20 · 36/36).

```bash
bamboo --ai                                  # xem đang bật/tắt (đám mây / loopback / tắt)
bamboo --ask "hãy kể về thuyết đa vũ trụ lượng tử kỳ dị zyzzyva"   # câu ngoài kho → dịch vụ đám mây trả lời
BAMBOO_AI=0 bamboo --ask "…"                 # tắt hẳn, hành vi y hệt v0.4.0
BAMBOO_LLM_MODEL=<ten-model> BAMBOO_LLM_KEY=... bamboo --web   # dùng khoá / model riêng nếu muốn
BAMBOO_LLM_URL=http://127.0.0.1:11434 BAMBOO_LLM_MODEL=qwen2.5:0.5b bamboo   # dùng Ollama cục bộ
```

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `BAMBOO_AI` | bật | `0` / `off` / `false` / `no` → tắt hẳn phần trả lời thay thế |
| `BAMBOO_LLM_URL` | địa chỉ https của dịch vụ đám mây mặc định (khai báo trong `src/llm.rs`) | `https://` = dịch vụ ngoài; `http://` chỉ chấp nhận loopback (127.0.0.1 / localhost / ::1) |
| `BAMBOO_LLM_MODEL` | model văn bản miễn phí mặc định (https) · `qwen2.5:0.5b` (loopback) | tên model gửi trong yêu cầu |
| `BAMBOO_LLM_KEY` | trống | khoá Bearer (cũng đọc biến khoá dự phòng của dịch vụ, xem `src/llm.rs`) |
| `BAMBOO_LLM_STYLE` | tự nhận (`openai` với https, `ollama` với loopback) | `openai` hoặc `ollama` |

**Lưu ý riêng tư (quan trọng):** pool model miễn phí của dịch vụ đám mây có thể bị nhà cung cấp ghi
log/huấn luyện — câu hỏi (và ảnh) gửi lên có thể bị lưu lại. Vì vậy chỉ nên để chế độ thay thế
bật cho câu hỏi thông thường; với dữ liệu nhạy cảm hãy chạy `BAMBOO_AI=0` (ngoại tuyến 100%) hoặc
trỏ `BAMBOO_LLM_URL` về Ollama trên máy. README này ghi rõ để chủ máy quyết định; giao diện web
không hiển thị thông tin này cho người dùng cuối theo yêu cầu.

## Có gì trong v0.4.0

### 1. Kho tri thức mở rộng: 4.277 mục / 8.618 cách hỏi

| Nhóm | Số mục | Nội dung |
|---|---|---|
| Biên soạn tay (`data/kb_vi.txt`) | 284 mục / 813 cách hỏi | tri thức phổ thông, lập trình, lịch sử, văn hoá Việt Nam |
| Sinh tự động lúc khởi động (`src/world.rs`) | 3.993 mục / 7.805 cách hỏi | từ vựng Việt–Anh–Trung, quốc gia – thủ đô, động từ bất quy tắc, nguyên tố hoá học, bảng cộng/trừ/nhân, bình phương, lập phương, luỹ thừa 2 |

- Mỗi mục sinh tự động có 2–3 biến thể câu hỏi cho từng ngôn ngữ (ví dụ `thủ đô của Pháp là gì`,
  `What is the capital of France?`, `法国的首都是哪里？`).
- Dữ liệu hạt giống nằm trong `data/world_seed.txt` (406 dòng): ~200 từ vựng, ~60 quốc gia,
  ~140 động từ bất quy tắc, 36 nguyên tố hoá học; các bảng số học được tính bằng code lúc chạy.
- Mục sinh tự động chỉ được xét khi câu hỏi có **đúng ý định** (hỏi nghĩa từ, hỏi thủ đô, hỏi quá
  khứ động từ, hỏi nguyên tố, hỏi phép tính/bình phương/luỹ thừa…) nhờ `world_intent_ok`, nên câu
  ngoài phạm vi như "thời tiết ngày mai thế nào" không bị trả lời nhầm.
- Câu hỏi sinh tự động trùng y hệt câu hỏi biên soạn tay được lược bỏ để không cạnh tranh điểm.

### 2. Từ điển vốn từ: 231.832 từ (không dùng crate ngoài)

| Ngôn ngữ | Số từ | Nguồn |
|---|---|---|
| Tiếng Việt | 71.832 | `duyet/vietnamese-wordlist` (Viet74K) |
| Tiếng Anh | 100.000 | `dwyl/english-words` (mẫu cân đối) + `first20hours/google-10000-english` |
| Tiếng Trung | 60.000 | `fxsjy/jieba` (từ có tần suất cao nhất, 1–4 chữ) |

- Nạp bằng `include_str!` nên nằm luôn trong tệp thực thi, tra cứu nhị phân O(log n), không cần mạng.
- Dùng để kiểm tra từ có tồn tại không và gợi ý sửa lỗi gõ (khoảng cách sửa 1: xoá/thay/thêm/đảo ký tự).
- Giấy phép và nguồn ghi rõ trong `data/lexicon/SOURCES.md`.

### 3. Bộ nhớ ngữ cảnh 1.000.000 token (`src/context.rs`)

- Mỗi phiên giữ lịch sử hỏi–đáp trong hàng đợi FIFO với sức chứa **1.000.000 token**; vượt ngưỡng
  thì lượt cũ nhất bị loại (có đếm số lượt đã loại). Token được đếm theo từ (tiếng Việt/Anh) hoặc
  từng chữ Hán.
- Mỗi lượt lưu câu hỏi, câu trả lời, ngôn ngữ, số token; câu quá dài được cắt bớt cho vừa sức chứa.
- Truy hồi theo chủ đề bằng từ khoá có trọng số tf/df: hỏi "lúc nãy tôi nói gì về nước Việt Nam",
  "What did I say about France?", "我之前说了什么关于法国" → mô hình nhắc lại đúng lượt hội thoại cũ.
- Đây là bộ nhớ tra cứu theo từ khoá (không phải attention); giới hạn này được ghi rõ ở mục Hạn chế.

### 4. Kỹ năng đa ngôn ngữ

- **Trò chuyện** (`src/chat.rs` cho tiếng Việt, `src/chat_multi.rs` cho Anh/Trung): chào hỏi, tạm
  biệt, cảm ơn, xin lỗi, khen, hỏi thăm, tâm trạng, kể chuyện cười, nhớ tên ("My name is Dung",
  "我叫小明"), nhắc lại câu vừa hỏi, yêu cầu nói ngắn hơn, từ chối thẳng thắn yêu cầu ngoài khả năng
  (dịch, vẽ, hát). Nhiều biến thể chọn ngẫu nhiên theo RNG SplitMix64.
- **Lập trình** (`src/code/`): 11 bài toán × 7 ngôn ngữ (Rust, Python, JavaScript, C++, C, Java, Go);
  nhận yêu cầu tiếng Việt ("viết hàm fibonacci bằng python"), tiếng Anh ("Write a fibonacci function
  in python", "write a function to check prime in javascript") và tiếng Trung ("用python写一个斐波那契
  函数", "用java写判断素数"); ghi chú và tiêu đề khối mã theo ngôn ngữ câu hỏi.
- **Tính toán** (`src/math.rs`): cộng/trừ/nhân/chia, luỹ thừa, %, căn bậc hai, bình phương, lập
  phương, giai thừa, trung bình cộng; hiểu câu chữ Anh ("what is 7 times 8", "20 divided by 4") và
  Trung ("12乘以12等于多少", "3加4等于几？"); định dạng số kiểu Việt Nam (1.234.567).
- **Luật** (`src/rules.rs`): giờ/ngày UTC+7 bằng cả 3 ngôn ngữ ("What time is it?", "现在几点？").

### 5. Tự học từ web, tự tóm tắt, tự phán đúng/sai (`src/autolearn.rs`)

Toàn bộ viết bằng Rust thuần, không thêm crate nào (việc tải trang gọi `curl` có sẵn của hệ điều hành):

1. **Tìm nguồn**: nhận URL trực tiếp, hoặc tìm trên DuckDuckGo (giao diện HTML) rồi lấy tối đa 5 liên kết thật (bỏ quảng cáo, chặn `localhost`/dải mạng nội bộ để không bị lợi dụng quét mạng).
2. **Tải và bóc nội dung**: bỏ `<script>/<style>/<svg>` và chú thích, bóc thẻ HTML giữ xuống dòng theo khối, giải mã thực thể (`&amp;`, `&#...;`); hỗ trợ cả trang JSON có trường `extract` (API tóm tắt Wikipedia).
3. **Tóm tắt trích xuất**: tách câu Việt/Anh/Trung (bỏ qua dấu chấm giữa số như `3.14`), chấm điểm câu theo tần suất từ nội dung chuẩn hoá theo độ dài, cộng ưu tiên nhẹ cho câu đầu, lấy tối đa 3 câu theo đúng thứ tự gốc.
4. **Sinh câu hỏi–đáp**: một câu theo tiêu đề trang (`"Rust (ngôn ngữ lập trình) là gì?"`, `"What is ...?"`, `"...是什么？"`) và tối đa hai câu từ các câu định nghĩa rõ ràng (`"X là ..."`, `"X is ..."`, `"X是..."`), có lọc chủ ngữ rác (đại từ, từ thời gian, liên từ…).
5. **Tự kiểm tra trước khi học** (`Engine::assess_candidate`):
   - câu trả lời < 40 ký tự hoặc < 5 từ nội dung → **loại** (quá ngắn);
   - câu hỏi/câu trả lời đã có trong kho (trùng ≥ 45% từ nội dung, hoặc câu mới bao phủ ≥ 60% ý cũ) → **bỏ qua** (đã biết);
   - cùng chủ đề nhưng câu trả lời khác hẳn (trùng < 25% và bao phủ < 55%) → **không tự ghi đè**, báo "cần bạn xác nhận";
   - còn lại → **nhận**, lưu vào `bamboo_memory.tsv` kèm URL nguồn (`bamboo_memory.sources.tsv`).
6. **Phán đúng/sai**: mỗi câu trả lời tri thức trên web có nút **Đúng / Sai** (hoặc `/dung <id>`, `/sai <id>`). Phiếu lưu ở `bamboo_memory.truth.tsv`; mục bị đánh sai (điểm < 0) bị **ẩn khỏi truy hồi**, đánh đúng lại thì hiện lại.
7. **Máy chủ web không bị treo**: bước tải mạng chạy ngoài khoá engine (`gather`), chỉ bước kiểm tra và ghi mới khoá (`apply_gathered`).

Ví dụ đã chạy thật trên máy này:

```bash
bamboo --learn "https://vi.wikipedia.org/api/rest_v1/page/summary/S%C6%A1n_%C4%90o%C3%B2ng"
# [Tự học] 1 trang có nội dung · nhận 2 mục · loại 0 mục
#   + hoc-001  Hang Sơn Đoòng là gì?  ← https://vi.wikipedia.org/...
#   + hoc-002  Hang Sơn Đoòng được coi là gì?  ← ...
bamboo --ask "Hang Sơn Đoòng là gì?"     # trả lời bằng nội dung vừa tóm tắt
bamboo --learn "Hang Sơn Đoòng" --pages 2  # tự tìm nguồn bằng DuckDuckGo rồi học
```

## Thông số (v0.6.0)

| Hạng mục | Giá trị |
|---|---|
| Tệp thực thi | `target/release/bamboo.exe` (~3,94 MB = 3.939.328 byte, LTO, strip; dữ liệu từ điển nhúng sẵn) |
| Bản cũ giữ nguyên | `bamboo-v0.4.0.exe` (~3,49 MB, đúng bản build v0.4.0, không có phần trả lời thay thế) |
| Phụ thuộc ngoài | 0 crate (tự học, tìm kiếm web và gọi dịch vụ đám mây https dùng `curl` có sẵn của hệ điều hành) |
| Hai model | **BAMBOO-1** (miễn phí) · **BAMBOO-2** (test, khuyến nghị, thông minh hơn) — chọn ngay trong khung chat; `BAMBOO_AI=0` để tắt |
| Xem ảnh | Gửi kèm ảnh (web: kẹp giấy / dán / kéo thả, tối đa 3 ảnh, giữ nét tới 1600 px; CLI: `--image`) → tự chuyển danh sách model xem ảnh (chính là model đa năng nhanh → 2 model thị giác miễn phí dự phòng; loopback `llava`), ảnh chụp màn hình nhiều chữ ~11 giây · `BAMBOO_VISION_*` |
| Tìm kiếm web | DuckDuckGo HTML (không khoá), đọc tối đa 1 trang, tối đa 4 kết quả vào ngữ cảnh · `BAMBOO_SEARCH=0` để tắt |
| Kỹ năng | 5 kỹ năng trong `skills/` (tom-tat, giai-thich-code, viet-email, dich-thuat, ke-hoach) |
| MCP | client stdio JSON-RPC 2.0 (`mcp.json`); server demo `bamboo --mcp-demo` có 3 công cụ (`gio_hien_tai`, `tinh_toan`, `dem_tu`) |
| Tri thức | 4.283 mục (287 biên soạn tay + 3.993 sinh tự động + mục tự học còn lại) · 8.641 cách hỏi |
| Từ vựng chỉ mục | 3.185 token đã bỏ dấu |
| Từ điển vốn từ | 231.832 từ (Việt 71.832 · Anh 100.000 · Trung 60.000) |
| Bộ nhớ ngữ cảnh | 1.000.000 token / phiên (FIFO) |
| Tự học từ web | tối đa 5 trang/lượt, mỗi trang ≤ 3 mục, tóm tắt ≤ 3 câu; có phiếu đúng/sai |
| Nạp mô hình | ~0,5–1,4 giây (tuỳ lần chạy/máy) |
| Độ trễ truy vấn | trung bình ~1,3–2,0 ms · p50 ~0,9–1,2 ms · p95 ~4,5–6,9 ms (bench 2.000 câu) |
| Đánh giá (`data/eval_vi.tsv`) | **74/80 = 92,5%** câu tri thức đúng top-1 · **100%** (20/20) câu ngoài phạm vi được từ chối · **100%** (36/36) câu kỹ năng trả lời được |
| Kiểm thử | **128/128** test đơn vị + tích hợp đạt (bản debug và release; gồm: lọc ứng viên lạc đề, chế độ model trả lời trực tiếp, SHA-256/HMAC/PBKDF2, đăng ký/đăng nhập, 10.000 credits/ngày, tặng credit & impersonate quản trị, lịch sử chat theo tài khoản, nạp ngữ cảnh, `reasoning_effort` Low→Max, BAMBOO-Local) |
| Kiểm chứng mã sinh ra | `scripts/verify_snippets.py`: 77/77 yêu cầu, không có lỗi; Rust/Python/JavaScript biên dịch và chạy thật |

## Giao diện web chat

```bash
./target/release/bamboo.exe --web          # mở http://127.0.0.1:8787
./target/release/bamboo.exe --web 9000     # đổi cổng
```

Trên Windows có thể bấm đúp **`start-web.bat`** (tự build release nếu chưa có, chờ máy chủ sẵn sàng rồi tự mở trình duyệt; đổi cổng: `start-web.bat 9000`).

### Đưa lên Cloudflare Workers (chế độ cloud 24/7 — không cần máy chủ)

Worker trong `worker/index.js` + `wrangler.jsonc` có **2 chế độ**:

- **Chế độ cloud (mặc định, không đặt `BACKEND_URL`)**: chạy API ngay trong Worker — 24/7, không phụ thuộc máy bạn:
  - `GET /api/models` trả **BAMBOO-1** (mặc định) và **BAMBOO-2**.
  - **BAMBOO-1 — dùng dữ liệu sẵn, không cần exe / không cần model nơ-ron, không gọi mạng**: kho tri thức của bản Rust được nhúng sẵn vào Worker (`worker/kb-data.js`: **1.831 mục / 3.735 câu hỏi** gồm kho biên soạn tay + từ vựng, quốc gia–thủ đô, động từ bất quy tắc, nguyên tố hoá học). Mỗi câu hỏi đi theo thứ tự: luật đơn giản (chào, cảm ơn, giờ, ngày) → máy tính biểu thức (`1+1`, `7 nhân 8`, `bình phương của 12`, `căn bậc hai của 144`…) → truy hồi kho (khớp chính xác câu hỏi + phủ từ khoá theo IDF, trả về `kind: "knowledge"` kèm `doc_id`/`score`) → ngoài kho thì báo "chưa biết / chưa chắc" (trung thực, **không gọi gateway**). Muốn bật lại dự phòng gateway Kilo miễn phí (`kilo-auto/free`) cho BAMBOO-1 thì đặt biến `BAMBOO1_FALLBACK=1` trong Worker.
  - **BAMBOO-2**: gọi trực tiếp gateway Kilo bằng `fetch` (model `kilo-auto/small`, không cần khoá API; có `KILO_API_KEY` thì dùng `kilo-auto/balanced`).
  - Tài khoản (PBKDF2-SHA256 qua WebCrypto), phiên đăng nhập (cookie HttpOnly), lịch sử chat, kiến thức đã dạy lưu trong **Workers KV** binding `BAMBOO_KV`.
  - Hỗ trợ chat nhiều lượt (ngữ cảnh 6 tin gần nhất), gửi ảnh (data URL), `/api/viet`, `/api/teach`, `/api/feedback`.
  - Bảng quản trị `/admin` hoạt động đầy đủ ngay trong Worker: cookie `bamboo_admin` riêng (12 giờ), liệt kê tài khoản, tặng credit / reset ngày, "vào acc" (impersonate), xem chat của mọi tài khoản. Mật khẩu quản trị mặc định giống bản Rust (`fireflystillbest`), đổi bằng biến `BAMBOO_ADMIN_PASSWORD` (hoặc `ADMIN_PASSWORD`) trong Worker.
  - `/api/learn` (tự học từ web) chưa có ở chế độ này (báo lỗi rõ ràng).
  - Cập nhật lại kho dữ liệu cho Worker khi sửa `data/kb_vi.txt` / `data/world_seed.txt`:
    ```bash
    cargo run --release -- --dump-kb kb.json
    node scripts/build-worker-kb.js kb.json
    npx wrangler@latest deploy
    ```

```powershell
npx wrangler@latest deploy          # không đặt BACKEND_URL → chế độ cloud; lần đầu cần KV:
# npx wrangler@latest kv namespace create BAMBOO_KV   (rồi thêm id vào wrangler.jsonc)
```

- **Chế độ proxy (đặt `BACKEND_URL`)**: chuyển tiếp `/api/*` tới máy chủ BAMBOO chạy trên máy/VPS (đầy đủ mọi tính năng Rust: BAMBOO-1/2, kho tri thức, tự học, quản trị…).

```powershell
# 1) Đưa máy chủ BAMBOO (đang chạy ở 127.0.0.1:8787) ra Internet, ví dụ Cloudflare Tunnel nhanh
cloudflared tunnel --url http://127.0.0.1:8787     # → https://<random>.trycloudflare.com

# 2) Khai báo backend cho Worker rồi deploy
npx wrangler@latest whoami                         # chưa đăng nhập: npx wrangler@latest login
npx wrangler@latest secret put BACKEND_URL         # dán URL ở bước 1
npx wrangler@latest deploy                         # → https://bamboo.<tài-khoản>.workers.dev

# Chạy thử local (tệp .dev.vars: BACKEND_URL=http://127.0.0.1:8787)
npx wrangler@latest dev --port 8788
```

Máy chủ HTTP viết bằng thư viện chuẩn của Rust (`src/web.rs`, không crate ngoài), chỉ nghe trên
`127.0.0.1`, phục vụ trang `web/index.html` nhúng sẵn trong tệp thực thi:

| Tuyến | Chức năng |
|---|---|
| `GET /` | Giao diện chat (tiếng Việt, sáng/tối, responsive) |
| `GET /api/stats` | Thống kê: mục tri thức, biên soạn/sinh tự động, từ điển 3 ngôn ngữ, bộ nhớ ngữ cảnh, model engine đang dùng |
| `GET /api/models` | Danh sách model cho bảng chọn trong khung chat: `bamboo-1` (Miễn phí, `recommended: false`, `reasoning_supported: true`), `bamboo-2` (Test · Khuyến nghị, `recommended: true`, `reasoning_supported: true`, mô tả "fork của BAMBOO-1 nhưng thông minh hơn; cả hai đều được huấn luyện từ AI"), kèm `default: "bamboo-1"`, `kb_first`, `daily_credits: 10000`. Không có trường nào về dịch vụ/nhà cung cấp |
| `GET /api/auth/me` · `POST /api/auth/register` · `POST /api/auth/login` · `POST /api/auth/logout` | Tài khoản cục bộ: `{"username","password"}` → cookie `bamboo_session` (`HttpOnly; SameSite=Lax`), trả thông tin hạn mức `credits_total/used/bonus/allowance/remaining`; chưa đăng nhập → 401 `auth_required: true` |
| `GET /api/chats` · `GET /api/chats/:id` · `POST /api/chats` · `DELETE /api/chats/:id` | Lịch sử trò chuyện riêng của tài khoản đang đăng nhập (danh sách, đọc nội dung, tạo mới, xoá) |
| `GET /api/admin/me` · `POST /api/admin/login` · `POST /api/admin/logout` · `GET /api/admin/accounts` · `POST /api/admin/grant` · `POST /api/admin/impersonate` · `GET /api/admin/chats?username=…` · `GET /api/admin/chat?username=…&id=…` | Bảng quản trị `/admin` (cookie `bamboo_admin` riêng): liệt kê tài khoản, tặng credit / reset ngày, vào bất kỳ tài khoản nào, xem chat của mọi tài khoản |
| `POST /api/ask` | `{"text": "...", "model": "bamboo-1"\|"bamboo-2", "kb": true\|false, "reasoning": "minimal"\|"low"\|"medium"\|"high"\|"very-high"\|"max"\|"ultra", "chat_id": "...", "turbo": true\|false, "images": [...]}` (cần đăng nhập) → câu trả lời kèm ngôn ngữ, loại, nguồn, điểm, độ phủ, thời gian, `chat_id`, `credits`, `image_credits`, `turbo_credits`, `turbo`, `credits_used/remaining`, `context_turns/tokens`. `images` tùy chọn: tối đa 3 ảnh, mỗi ảnh `{"mime","data"}` (Base64) hoặc data URL; có ảnh thì `text` được phép rỗng, **tự chuyển model xem ảnh** và trừ `2 × token phản hồi` credit; `turbo: true` (tia sét ⚡) trừ thêm `1 × token phản hồi` (hết hạn → 402). Ảnh sai / > 3 MB / > 3 ảnh → 400. `kb: false` (mặc định) = model trả lời trực tiếp; `reasoning` chỉ áp dụng cho `bamboo-1`. Câu do phần thay thế trả lời có `kind: "gen"`, `label: "trả lời"`, `detail: ""` |
| `POST /api/teach` | `{"question": "...", "answer": "..."}` → dạy mục mới, lưu vào bộ nhớ |
| `POST /api/learn` | `{"query": "URL hoặc chủ đề", "pages": "2"}` → tự học từ web, trả về danh sách mục nhận/bỏ kèm lý do |
| `POST /api/feedback` | `{"id": "prog-40", "verdict": "dung"\|"sai"}` → ghi phiếu đúng/sai; mục bị sai bị ẩn khỏi truy hồi |
| `POST /api/viet` | `{"seed": "..."}` → viết tiếp văn bản |

Tính năng giao diện: **ô chọn model BAMBOO-1 / BAMBOO-2 ngay trong khung chat** (nút pill góc dưới
bên trái, bảng chọn mở lên trên, nhãn "Miễn phí" / "Test · Khuyến nghị", mô tả từng model, ghi chú
lai lịch, đổi tiêu đề + lời giới thiệu + tên logo theo model, nhớ lựa chọn trong trình duyệt, điều
khiển được bằng bàn phím), **đính kèm ảnh** (nút kẹp giấy / dán Ctrl+V / kéo thả, tối đa 3 ảnh, giữ
nét tới 1600 px và tự thu nhỏ khi quá lớn, dải xem trước có nút xóa, ảnh thu nhỏ trong tin nhắn, "Đang xem ảnh…" khi chờ),
gợi ý câu hỏi cả 3 ngôn ngữ (có câu lập trình, toán, địa lý), hiển thị
nguồn/điểm/độ trễ từng câu trả lời, **khối mã nguồn có nhãn ngôn ngữ** (tách theo hàng rào ``` và
hiển thị bằng `textContent`, không chèn HTML thô), nhãn loại câu trả lời, nút sao chép, hộp thoại
"Dạy kiến thức", hộp thoại **"Tự học web"** (nhập URL/chủ đề, báo cáo mục nhận/bỏ ngay trong khung
chat), nút **Đúng / Sai** trên câu trả lời tri thức (có nhãn "nguồn web: …" cho mục học từ web), lưu
giao diện sáng/tối, thanh bên dạng ngăn kéo trên màn hình hẹp, bảng thống kê hiển thị số từ điển và
mức dùng bộ nhớ ngữ cảnh (`đã dùng / 1.000.000`). **Tài khoản đăng nhập/đăng ký** (hộp thoại tự hiện
khi chưa đăng nhập), **thanh credits** trong thanh bên và khung chat, **lịch sử trò chuyện riêng**
thay cho danh sách gợi ý bên trái (mở lại / xoá / tạo mới, tự nạp ngữ cảnh), **thanh trượt Reasoning
7 cấp Minimal → Ultra kiểu Codex**, và **bảng quản trị `/admin`** (quản lý tài khoản, vào acc bất
kỳ, xem chat, tặng credit).

## Ví dụ nhanh

```text
Bạn> thủ đô của Việt Nam là gì?
Bamboo> Thủ đô của Việt Nam là Hà Nội, thành phố nằm bên bờ sông Hồng ở miền Bắc.

Bạn> What is the capital of France?
Bamboo> The capital of France is Paris.

Bạn> 法国的首都是哪里？
Bamboo> 法国的首都是巴黎。

Bạn> 用python写一个斐波那契函数
Bamboo> (khối ```python kèm ghi chú độ phức tạp bằng tiếng Trung)

Bạn> 12乘以12等于多少
Bamboo> 144

Bạn> What did I say about France?
Bamboo> Earlier you asked: "What is the capital of France?" My answer was: …
```

## Cách dùng

Yêu cầu: Rust 1.80+ (đã cài sẵn trong `~/.cargo/bin`). Nếu mở terminal mới:

```bash
export PATH="$HOME/.cargo/bin:$PATH"
git clone https://github.com/nuhuh-ahh/bamboo.git
cd bamboo
cargo build --release
cargo test --release
```

Chế độ hỏi trực tiếp (REPL):

```bash
./target/release/bamboo.exe
```

| Lệnh trong REPL | Tác dụng |
|---|---|
| (gõ câu hỏi) | Hỏi đáp bằng tiếng Việt, English hoặc 中文 |
| `/model` hoặc `/model bamboo-1` · `/model bamboo-2` | Xem hoặc đổi model đang dùng |
| `/ky-nang` | Liệt kê kỹ năng trong `skills/` |
| `/hoc câu hỏi => câu trả lời` | Dạy mô hình một kiến thức mới (lưu vĩnh viễn) |
| `/hocweb <URL hoặc chủ đề>` | Tự học từ web: tải, tóm tắt, tự kiểm tra rồi lưu kèm nguồn |
| `/dung <id>` · `/sai <id>` | Ghi phiếu đúng/sai; mục bị đánh sai sẽ bị ẩn khi trả lời |
| `/viet` hoặc `/viet cụm từ đầu` | Mô hình viết tiếp văn bản tiếng Việt |
| `/thongke` | Thống kê mô hình (mục tri thức, từ điển, bộ nhớ ngữ cảnh) |
| `/nguon` | Nguồn của câu trả lời gần nhất |
| `/luu` | Lưu trạng thái học vào đĩa |
| `/help`, `/thoat` | Trợ giúp, thoát |

Dòng lệnh:

```bash
bamboo --ask "sông nào dài nhất việt nam"
bamboo --ask "What is the capital of France?"
bamboo --ask "Mô tả ảnh này" --image anh.png         # gửi kèm ảnh → tự chọn model xem ảnh
bamboo --ask "So sánh hai ảnh" -i a.png -i b.jpg     # tối đa 3 ảnh, mỗi ảnh ≤ 3 MB
bamboo --explain "vì sao trời có màu xanh"   # in điểm BM25/HDC/độ phủ để chẩn đoán
bamboo --teach "thành phố nào là thủ đô nước Pháp => Paris"
bamboo --learn "https://vi.wikipedia.org/wiki/Rust"   # tự học từ một trang
bamboo --learn "Hang Sơn Đoòng" --pages 2             # tự tìm nguồn theo chủ đề rồi học
bamboo --eval data/eval_vi.tsv                # đánh giá độ chính xác
bamboo --bench 300                            # đo tốc độ (300 câu)
bamboo --web [cổng]                           # mở giao diện chat web (mặc định 8787)
bamboo --model bamboo-1|bamboo-2               # chọn model mặc định (cũng dùng cho --web)
bamboo --ai                                   # trạng thái 2 model + tìm kiếm web + kỹ năng + MCP
bamboo --skills                               # liệt kê kỹ năng trong skills/
bamboo --mcp-demo                             # chạy BAMBOO như MCP server qua stdio
bamboo --version
```

Biến môi trường `BAMBOO_MEMORY` đổi đường dẫn tệp ghi nhớ (mặc định `bamboo_memory.tsv`).
`BAMBOO_MODEL` chọn model mặc định (`bamboo-1` | `bamboo-2`); `BAMBOO_AI=0` tắt phần trả lời thay
thế (offline 100%, hành vi y hệt v0.4.0); `BAMBOO_LLM_*` cấu hình BAMBOO-1, `BAMBOO2_*` cấu hình
BAMBOO-2; `BAMBOO_VISION_URL` / `BAMBOO_VISION_MODEL` / `BAMBOO_VISION_MODELS` / `BAMBOO_VISION_KEY` /
`BAMBOO_VISION_STYLE` cấu hình model xem ảnh (mặc định dùng chung URL/khoá với BAMBOO-1, danh sách
model chính + dự phòng); `BAMBOO_BACKUP_*` cấu hình dự phòng khi bị giới hạn/lỗi; `BAMBOO_DEVICE_ID=0`
tắt mã thiết bị ẩn danh (`BAMBOO_DEVICE_ID_FILE` đổi tệp lưu); `BAMBOO_SEARCH=0` tắt tìm kiếm web;
`BAMBOO_SKILLS_DIR` đổi thư mục kỹ năng; `BAMBOO_MCP_CONFIG` đổi tệp cấu hình MCP.

## Cấu trúc mã nguồn (~13.254 dòng Rust + ~3.255 dòng HTML/CSS/JS)

```
bamboo/
├─ Cargo.toml
├─ mcp.json            # cấu hình MCP mẫu: server demo "bamboo-demo" = chính bamboo.exe --mcp-demo
├─ skills/             # kỹ năng dạng Markdown (frontmatter name/description/triggers + hướng dẫn)
│  ├─ tom-tat.md · giai-thich-code.md · viet-email.md · dich-thuat.md · ke-hoach.md
├─ data/
│  ├─ kb_vi.txt        # 287 mục tri thức biên soạn tay (gồm bamboo-01..03 về hai model)
│  ├─ world_seed.txt   # hạt giống kho sinh tự động: từ vựng, quốc gia, động từ, nguyên tố
│  ├─ corpus_vi.txt    # 53 câu văn mẫu cho bộ sinh Markov
│  ├─ eval_vi.tsv      # 80 câu tri thức/kỹ năng + 20 câu ngoài phạm vi (tiền tố '-')
│  └─ lexicon/
│     ├─ vi.txt (71.832) · en.txt (100.000) · zh.txt (60.000)
│     └─ SOURCES.md    # nguồn và giấy phép từng danh sách từ
├─ web/
│  └─ index.html       # giao diện chat (HTML + CSS + JS thuần, nhúng vào tệp thực thi)
└─ src/
   ├─ main.rs          # CLI + REPL
   ├─ accounts.rs      # tài khoản cục bộ, PBKDF2-HMAC-SHA256, phiên cookie, 10.000 credits/ngày, quản trị, lịch sử chat theo acc
   ├─ web.rs           # máy chủ HTTP cục bộ + API JSON (chỉ dùng std)
   ├─ engine.rs        # bộ máy trả lời: trộn điểm, lọc ứng viên theo loại câu hỏi (cand_matches_question: định nghĩa / đếm số lượng / chủ thể), cổng tin cậy, dạy, viết tiếp, nhắc ngữ cảnh, tự kiểm tra & phiếu đúng/sai
   ├─ autolearn.rs     # tự học từ web: tìm nguồn, tải, bóc HTML, tóm tắt, sinh câu hỏi–đáp, kiểm tra trùng/khác
   ├─ llm.rs           # 2 hồ sơ model (BAMBOO-1/BAMBOO-2) + danh sách model xem ảnh (vision_configs: chính + dự phòng, tạm nghỉ riêng từng model), mã thiết bị ẩn danh (X-Device-Id + user), cấu hình dự phòng (backup_config), đọc Retry-After, dịch vụ đám mây (https qua curl) + loopback, ảnh (image_url detail=high / images), lời nhắn hệ thống + RAG, vòng gọi công cụ, tên model công khai (public_model)
   ├─ b64.rs           # mã hoá / giải mã Base64 thuần std (cho ảnh gửi kèm)
   ├─ json.rs          # phân tích/ghi JSON thuần std (độ sâu 64, surrogate pair, từ chối JSON hỏng)
   ├─ websearch.rs     # tìm kiếm web DuckDuckGo (HTML), bóc kết quả, đọc trang đầu, tóm tắt
   ├─ skills.rs        # nạp kỹ năng từ skills/*.md, khớp trigger không dấu, chèn hướng dẫn vào ngữ cảnh
   ├─ mcp.rs           # MCP client stdio (JSON-RPC 2.0: initialize, tools/list, tools/call) + server demo --mcp-demo
   ├─ lang.rs          # nhận diện ngôn ngữ Việt / Anh / Trung
   ├─ lexicon.rs       # từ điển 231.832 từ (include_str!, OnceLock) + gợi ý sửa lỗi gõ
   ├─ context.rs       # bộ nhớ ngữ cảnh 1.000.000 token (FIFO) + truy hồi theo chủ đề
   ├─ world.rs         # sinh kho tri thức đa ngôn ngữ lúc khởi động
   ├─ chat.rs          # hội thoại tiếng Việt
   ├─ chat_multi.rs    # hội thoại tiếng Anh và tiếng Trung
   ├─ bm25.rs          # chỉ mục BM25 + gợi ý sửa lỗi gõ
   ├─ hdc.rs           # siêu vector nhị phân 2048 bit
   ├─ ngram.rs         # sinh văn bản Markov bậc 3
   ├─ math.rs          # trình phân tích biểu thức 3 ngôn ngữ
   ├─ rules.rs         # luật giờ/ngày 3 ngôn ngữ + đồng hồ UTC+7
   ├─ kb.rs            # nạp tri thức nhúng bằng include_str!
   ├─ text.rs          # chuẩn hoá, bỏ dấu, tách từ (kể cả chữ Hán), stopwords 3 ngôn ngữ
   └─ rng.rs           # SplitMix64 + băm FNV-1a
```

## Hạn chế đã biết

- Đây là mô hình **truy hồi tri thức**, không phải mô hình sinh ngôn ngữ tổng quát: chỉ trả lời
  tốt những gì có trong kho tri thức hoặc được dạy thêm; câu ngoài phạm vi sẽ được từ chối.
- Kho sinh tự động là **bảng tra cứu** (từ vựng, thủ đô, động từ, nguyên tố, số học), không phải
  suy luận: không giải toán đố nhiều bước, không dịch câu dài — chỉ dịch ở mức từ/khái niệm có sẵn.
- Bộ nhớ ngữ cảnh 1.000.000 token là hàng đợi FIFO + truy hồi từ khoá, không phải cơ chế attention.
  Trên web, mỗi lượt gọi nạp lại tối đa 20 lượt gần nhất từ lịch sử đã lưu của đúng cuộc trò chuyện
  và gửi 6 lượt gần nhất thành tin nhắn `user`/`assistant` thật cho LLM (nên AI nhớ được hội thoại
  sau khi tải lại trang, không lẫn tài khoản); với kho nội bộ nó vẫn truy hồi theo từ khoá khi được hỏi.
- Từ điển tiếng Anh 100.000 từ là danh sách **lấy mẫu cân đối** từ `words_alpha` (không phải toàn bộ
  từ điển tiếng Anh); một số từ ít gặp có thể không được gợi ý sửa lỗi.
- 6/80 câu kiểm tra còn nhận nhầm mục gần nghĩa hoặc chưa đủ tin cậy (geo-03, geo-14, sci-11, tech-06,
  bio-04, econ-02), do trùng nhiều từ khoá; xem `--eval` để biết chi tiết.
- Bộ lọc "đúng câu hỏi" của kho tri thức (`cand_matches_question`) là **luật từ khoá** (loại câu hỏi,
  danh từ sau từ hỏi số lượng, chủ thể câu định nghĩa), không phải hiểu ngữ nghĩa sâu: câu diễn đạt
  quá khác (dùng từ đồng nghĩa không có trong câu hỏi mẫu) sẽ **không** khớp kho mà chuyển sang model
  đang chọn trả lời (chậm hơn nhưng vẫn đúng), còn câu có cùng từ khoá và cùng loại vẫn có thể khớp
  mục gần nghĩa. Tự học web vẫn có thể lưu phải văn bản menu/điều hướng của một số trang (đã dọn 5 mục
  rác `hoc-001`, `hoc-006`…`hoc-009` khỏi `bamboo_memory.tsv`); nếu gặp câu trả lời lạ, hãy xem
  `--explain` hoặc đánh dấu sai bằng `/sai <mã mục>` — mục bị đánh dấu sai sẽ bị ẩn khỏi truy hồi.
- Tự học web dùng **tóm tắt trích xuất** (chọn câu theo tần suất từ) và **kiểm tra bằng thống kê từ**
  (trùng/bao phủ), không hiểu ngữ nghĩa sâu: có thể bỏ sót mục hay khi hai nguồn diễn đạt khác nhau,
  và không phát hiện được mâu thuẫn tinh vi (ví dụ hai số liệu khác nhau nhưng cùng từ ngữ). Khi nghi
  ngờ, mô hình báo để bạn xác nhận thay vì tự ghi đè; bạn nên đối chiếu URL nguồn trước khi tin.
- Trang cần JavaScript mới hiển thị nội dung, trang chặn `curl`, hoặc DuckDuckGo giới hạn tần suất sẽ
  tải/không tìm được — khi đó báo lỗi rõ ràng; có thể truyền thẳng URL trang tĩnh/API JSON để học.
- `/viet` tạo câu dựa trên thống kê cụm từ trong kho văn mẫu nên đôi khi lặp hoặc lệch chủ đề.
- Tri thức mang tính tham khảo, có thể lỗi thời (ví dụ số đơn vị hành chính sau sáp nhập 2025).
- Hai model BAMBOO-1/BAMBOO-2 (v0.6.0) phụ thuộc Internet và pool miễn phí của dịch vụ đám mây mặc
  định: có lúc chậm 5–15 giây (model văn bản miễn phí thường "suy luận" trước khi trả lời, đôi khi
  chèn từ ngoại ngữ; model đa năng nhanh sạch hơn ~3 giây), có thể bị giới hạn tần suất (HTTP 429),
  quá tải (503) hoặc model hết token suy luận; khi đó BAMBOO tạm nghỉ theo `Retry-After` (mặc định 60
  giây cho 429, 30 giây cho 503, 20 giây cho lỗi khác, tối đa 15 phút) cho riêng hồ sơ lỗi, thử cấu
  hình dự phòng nếu có (`BAMBOO_BACKUP_*`), rồi mới quay về câu "Tôi chưa biết". Mã thiết bị ẩn danh
  chỉ giúp dịch vụ (nếu hỗ trợ) phân bổ hạn mức theo thiết bị — không bảo đảm né được giới hạn theo
  IP. Pool miễn phí có thể bị nhà cung cấp ghi log/huấn luyện — không dùng cho câu hỏi nhạy cảm; hãy
  đặt `BAMBOO_AI=0` hoặc trỏ về Ollama cục bộ. Câu do phần thay thế trả lời **không** được lưu vào
  kho tri thức và không có nút Đúng/Sai; muốn dạy BAMBOO thì dùng `/hoc` như trước.
- Model xem ảnh chỉ được gọi khi có ảnh, **không** dùng kho tri thức / tìm kiếm web / MCP, nên câu
  trả lời về ảnh là của model thị giác chứ không phải kho BAMBOO; ảnh được tải lên dịch vụ đám mây
  (hoặc Ollama cục bộ nếu trỏ `BAMBOO_VISION_URL`). Model thị giác miễn phí có thể từ chối ảnh
  (HTTP 503 "content safety screening"), chậm (ảnh nhiều chữ mất 10–50 giây) hoặc 429; BAMBOO thử
  lần lượt các model trong `BAMBOO_VISION_MODELS` (mỗi model tạm nghỉ riêng theo `Retry-After`), hết
  đường mới báo "Tôi chưa xem được ảnh lúc này". Web gửi ảnh tới 1600 px (JPEG 0,90) nên chữ nhỏ
  trong ảnh chụp màn hình đọc được; chữ cực nhỏ trong ảnh rất lớn (ví dụ ảnh chụp toàn màn hình 4K
  thu còn 1600 px) vẫn có thể mờ; GIF chỉ gửi nguyên bản nếu ≤ 3 MB. Ảnh không được gửi kèm theo câu
  hỏi tiếp theo (chỉ mô tả trước đó nằm trong ngữ cảnh hội thoại) — muốn hỏi tiếp về ảnh, hãy đính
  kèm lại ảnh. Lịch sử chat chỉ lưu ảnh thu nhỏ (240 px) — sau khi tải lại trang, bấm "Thử lại" sẽ
  gửi ảnh thu nhỏ đó.
- Tên model nền và địa chỉ dịch vụ chỉ nằm trong mã nguồn / biến môi trường; giao diện, API và dòng
  trạng thái chỉ hiện tên BAMBOO (`BAMBOO-1`, `BAMBOO-2`, nhãn `(xem ảnh)`, `· dự phòng`, nhãn "tự
  động"). Muốn đổi model chỉ cần đặt `BAMBOO2_MODEL`, `BAMBOO_LLM_MODEL`, `BAMBOO_VISION_MODEL` hoặc
  `BAMBOO_VISION_MODELS`.
- Tìm kiếm web chỉ chạy trong phần trả lời thay thế (không tìm cho câu đã có trong kho), dùng trang
  kết quả HTML của DuckDuckGo (có thể bị chặn/giới hạn tần suất), đọc tối đa 1 trang đầu và tóm tắt
  trích xuất — không phải công cụ tìm kiếm đầy đủ; truy vấn được gửi tới DuckDuckGo nên cũng cần cân
  nhắc riêng tư (`BAMBOO_SEARCH=0` để tắt).
- MCP: mỗi công cụ gửi cho model dưới dạng hàm `tools` chuẩn OpenAI — chỉ áp dụng cho transport
  `https://` (dịch vụ đám mây) và loopback chuẩn OpenAI; transport Ollama không gửi công cụ. Vòng gọi tối đa
  4 lượt, kết quả công cụ cắt còn 3.000 ký tự; server MCP chậm/hỏng có thể làm câu trả lời chậm theo
  (curl `max-time` 90 giây, đọc tiến trình con chờ tối đa 20 giây mỗi yêu cầu). Server demo
  `--mcp-demo` chỉ có 3 công cụ minh hoạ; muốn dùng server MCP thật hãy thêm vào `mcp.json` (ví dụ
  `npx -y @modelcontextprotocol/server-filesystem …`) và cài Node.js tương ứng.
- Kỹ năng chỉ là hướng dẫn chèn vào lời nhắn hệ thống cho model nền, không phải mã thực thi; khớp
  trigger theo cụm từ đã bỏ dấu nên câu diễn đạt lạ có thể không kích hoạt kỹ năng.
- Bản v0.4.0 không có trong mã nguồn dạng nhánh riêng (dự án không dùng git): bản cũ được giữ bằng
  tệp thực thi `bamboo-v0.4.0.exe`; bản v0.6.0 chạy `BAMBOO_AI=0` cho hành vi tương đương v0.4.0.

## Lộ trình tự viết model bằng Rust thuần (`crates/`)

Hướng đi "ruột Rust 100%" — tự viết từng mảnh của một LLM nhỏ (tokenizer → tensor/autograd → transformer → train → VLM), **0 crate phụ thuộc** (chỉ `std`), tách thành các crate riêng trong `crates/` để lõi BAMBOO ở gốc vẫn giữ nguyên 0 dependency.

| Crate | Trạng thái | Nội dung |
|---|---|---|
| `crates/bamboo-tok` | ✅ xong (9 test) | Tokenizer **byte-level BPE** viết tay: học merges từ văn bản, encode/decode Việt–Anh–Trung–emoji không có `<unk>`; **chuẩn hoá tiếng Việt NFD → NFC** (bảng 12 nguyên âm × 6 thanh, gộp dấu mũ/trăng/móc + dấu thanh bất kể thứ tự); token đặc biệt `<\|endoftext\|>`, `<\|pad\|>`, `<\|user\|>`, `<\|assistant\|>`; lưu/nạp dạng văn bản hex; cache theo mảnh. |
| `crates/bamboo-tensor` | ✅ xong (15 test) | **Tensor + autograd** (reverse-mode trên tape) + **GEMM AVX2+FMA** (fallback vô hướng, tự chia luồng bằng `std::thread::scope`): `add/sub/mul/div` có broadcasting, `scale/neg/exp/log/sqrt/rsqrt/tanh/sigmoid/relu/silu/gelu`, `sum_all/mean_all/sum_axis`, `reshape/transpose/permute`, `repeat_heads` (GQA), `rope` (RoPE kiểu Llama), `matmul` (batch + broadcast), `embedding`, `softmax_last/log_softmax_last/cross_entropy`, `rmsnorm/layernorm`; **AdamW**; `Tape::mark/rewind` cắt đồ thị mỗi bước; `grad_check` so gradient giải tích với sai phân hữu hạn (8 nhóm test, gồm cả attention Q·Kᵀ→softmax→·V, permute, repeat_heads, rope). |
| `crates/bamboo-gpt` | ✅ xong (5 test) | **Decoder kiểu Llama** viết tay trên `bamboo-tensor` + `bamboo-tok`: `embedding → N × [RMSNorm → GQA attention (RoPE, mặt nạ nhân quả) → +residual → RMSNorm → SwiGLU → +residual] → RMSNorm → lm_head` (tuỳ chọn buộc chung trọng số `tie_embeddings`); khởi tạo N(0, 0.02), **train** AdamW + cosine LR + warmup + gradient clipping (global norm) + `rewind` mỗi bước, sinh chữ greedy/temperature/top-k, lưu–nạp nhị phân `BAMBOO-GPT 1`; CLI `train` / `generate`. Test gồm **grad-check toàn bộ tham số model nhỏ**, kiểm tra mặt nạ nhân quả (không nhìn tương lai), học thuộc chuỗi + sinh tiếp đúng, lưu/nạp khớp logits. |
| `crates/bamboo-engine` | ✅ xong (10 test) | **Engine suy luận** thuần Rust (không tape/autograd) cho cả `BAMBOO-GPT` lẫn **HuggingFace Qwen2/Qwen2.5/Llama**: **KV cache**, **lượng tử hoá Q8/Q4** theo khối 32 (kernel **AVX2+FMA** + đa luồng `std::thread::scope`; ~1,125 / ~0,625 byte/tham số), **safetensors zero-copy** (F32/F16/BF16, JSON parser tự viết), **nạp trọng số HF** (`hf.rs`: `config.json` + `model.safetensors`, map `model.layers.*`, bias QKV kiểu Qwen2, `tie_word_embeddings`, ChatML `chatml_prompt` + `QWEN_STOP`), CLI `info` / `generate` / `bench` / `export-safetensors`. Test: KV cache khớp forward (<1e-4) & greedy khớp bản không cache, Q8/Q4 gần f32, safetensors roundtrip, + test Qwen thật (bật `BAMBOO_TEST_QWEN=1`). |
| `crates/bamboo-vlm` | ✅ xong (4 test) | **ViT nhỏ + projector** viết tay trên `bamboo-tensor`: `patchify` ảnh `[N,C,H,W] → [N,P,C·p²]`, patch-embed + pos, `depth × [LayerNorm → MHA → +residual → LayerNorm → GELU-MLP → +residual]`, mean-pool → đầu phân loại `[N, classes]` + **projector** ra `[N, proj_dim]` (token ảnh cho LLM). Test: grad-check toàn bộ tham số ViT tí hon, demo học phân loại 3 hoa văn tổng hợp (sọc ngang/dọc/bàn cờ, 12×12) đạt **100% train / 100% test** sau 140 bước (~1,8 s CPU). Muốn "xem ảnh thật" còn cần train trên dữ liệu ảnh–chữ (GPU) + nối RGB thô từ canvas web. |
| Nối vào BAMBOO | ✅ xong | **BAMBOO-Local** (`src/local.rs`): `BAMBOO_LOCAL_MODEL` = **thư mục HuggingFace** (Qwen2/Qwen2.5/Llama: `config.json` + `model.safetensors` + `vocab.json` + `merges.txt`, prompt bọc ChatML) **hoặc** tệp `BAMBOO-GPT` `.bin`; tuỳ chọn `BAMBOO_LOCAL_QUANT=f32|q8|q4` (mặc định q8), `BAMBOO_LOCAL_MAX_NEW`, `BAMBOO_LOCAL_TEMP`, `BAMBOO_LOCAL_TOP_K`, `BAMBOO_LOCAL_SYSTEM`, `BAMBOO_LOCAL_TOK` → `/api/models` có thêm model `local` ("BAMBOO-Local", không hỗ trợ thanh Suy luận), chọn trong khung chat là trả lời bằng `bamboo-engine` ngay trên máy (0 credit, không gọi cloud, không áp dụng tia sét, chưa xem được ảnh → báo rõ khi gửi ảnh); `--ai` hiện trạng thái; `start-web.bat` tự bật nếu có `%LOCALAPPDATA%\BAMBOO\models\qwen2.5-0.5b-instruct` hoặc `bamboo-local.bin`. **Đo thực với Qwen2.5-0.5B-Instruct (q8, RAM 530 MB, CPU 2 nhân):** "Thủ đô của Việt Nam là gì?" → *"Thủ đô của Việt Nam là Hà Nội."*; "What is the capital of France?" → *"The capital of France is Paris."* (4,4 s); giới thiệu bản thân → đoạn tiếng Việt mạch lạc (10,8 s); câu đầu ~20 s (gồm nạp model ~10 s). |

```bash
# chạy test từng crate (0 dependency, chỉ cần cargo)
cd crates/bamboo-tok    && cargo test --release
cd crates/bamboo-tensor && cargo test --release
cd crates/bamboo-gpt    && cargo test --release
cd crates/bamboo-engine && cargo test --release

# benchmark GEMM (đo trên Ryzen 3 3250U, 2 nhân/4 luồng, AVX2+FMA)
cd crates/bamboo-tensor && cargo run --release --bin bamboo-bench
#   512x512x512  : ~9.7 ms  → ~27.7 GFLOPS
#   1024x1024x1024: ~82.7 ms → ~26.0 GFLOPS

# học tokenizer từ corpus và kiểm tra round-trip/nén
cd crates/bamboo-tok
cargo run --release --bin bamboo-tok -- train 2048 bamboo.tok ../../data/kb_vi.txt ../../data/corpus_vi.txt
cargo run --release --bin bamboo-tok -- check bamboo.tok ../../data/corpus_vi.txt
#   → vocab=2048 merges=1788 | 5713 byte → 1371 token (4.17 byte/token) | round-trip: ĐẠT

# train một model nhỏ rồi sinh chữ (toàn bộ bằng Rust thuần, chạy trên CPU)
cd crates/bamboo-tok && cargo run --release --bin bamboo-tok -- train 512 /tmp/tok512.tok ../../data/corpus_vi.txt
cd ../bamboo-gpt
cargo run --release --bin bamboo-gpt -- train /tmp/tok512.tok /tmp/gpt_vi.bin ../../data/corpus_vi.txt \
    --steps 800 --batch 8 --seq 32 --dim 48 --layers 2 --heads 4 --kv-heads 2 --hidden 128 --lr 0.004 --sample "Hôm nay trời"
#   đo thực: 75.504 tham số · loss 6.24 → 0.26 · 204.800 token trong 45 s (~4.500 tok/s, ~2 nhân CPU)
#   → "Hôm nay trời mây, những câu đã về, nức dậy tôn ngủ ngập nước lộp đỏi như học. Trên mái ngon sẽ giúp tôi thay đổi mỗi sáng, những cây xanh"

# engine suy luận: KV cache + lượng tử hoá Q8/Q4 + safetensors
cd ../bamboo-engine
cargo run --release --bin bamboo-engine -- info /tmp/gpt_vi.bin
cargo run --release --bin bamboo-engine -- bench /tmp/gpt_vi.bin /tmp/tok512.tok "Hôm nay trời" --new 100 --quant f32
#   đo thực: f32 100 token / 9.8 ms → ~10.200 tok/s (bản không cache ~175 tok/s → nhanh ~58×)
#   RAM trọng số: f32 294,9 KB · q8 166,7 KB · q4 135,7 KB (ma trận transformer giảm ~3,6× / ~6,4×; bảng embedding giữ f32)
cargo run --release --bin bamboo-engine -- generate /tmp/gpt_vi.bin /tmp/tok512.tok "Hôm nay trời" --max 30 --temp 0.7 --top-k 30 --quant q8
cargo run --release --bin bamboo-engine -- export-safetensors /tmp/gpt_vi.bin /tmp/gpt_vi.safetensors
#   → 20 tensor, đọc lại kiểm chứng: ĐẠT

# model HuggingFace thật (Qwen2.5-0.5B-Instruct) — tải bằng curl, chạy 100% bằng engine Rust thuần
mkdir -p "$LOCALAPPDATA/BAMBOO/models/qwen2.5-0.5b-instruct" && cd "$LOCALAPPDATA/BAMBOO/models/qwen2.5-0.5b-instruct"
BASE=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main
for f in config.json vocab.json merges.txt model.safetensors; do curl -L -C - -O "$BASE/$f"; done
cd - >/dev/null
cargo run --release --bin bamboo-engine -- generate "$LOCALAPPDATA/BAMBOO/models/qwen2.5-0.5b-instruct" "" "Thủ đô của Việt Nam là gì?" --max 40 --temp 0 --quant q8
#   đo thực (Ryzen 3 3250U, 2 nhân, q8 530 MB): → "Thủ đô của Việt Nam là Hà Nội." · nạp ~9–14 s, prefill 50 token ~6–8 s, decode ~0,1–0,15 s/token

# ViT + projector: demo phân loại hoa văn tổng hợp (12×12, 3 lớp)
cd ../bamboo-vlm && cargo run --release --bin bamboo-vlm
#   đo thực: 140 bước / 1,8 s → loss 1,12 → 0,0004 · acc train 100% · acc test 100%

# bật BAMBOO-Local trong web: model nhỏ tự train trả lời ngay trong BAMBOO, không gọi cloud
cp /tmp/gpt_vi.bin "%LOCALAPPDATA%/BAMBOO/models/bamboo-local.bin"
cp /tmp/tok512.tok "%LOCALAPPDATA%/BAMBOO/models/bamboo-local.tok"
BAMBOO_LOCAL_MODEL="%LOCALAPPDATA%/BAMBOO/models/bamboo-local.bin" ./target/release/bamboo.exe --web
#   → /api/models có thêm model "local" (BAMBOO-Local); chọn trong khung chat để trả lời cục bộ (0 credit)
```

Ghi chú: `bamboo-tensor` dùng tape tuyến tính nên mỗi bước học nên gọi `let base = tape.mark(); … tape.rewind(base);` để cắt đồ thị; các phép toán nhận `&mut Tape` nên viết tuần tự (`let h = t.matmul(x, w); let h = t.add(h, b);`). Sinh chữ nhanh nên dùng `bamboo-engine` (KV cache); `bamboo-gpt::GptModel::generate_ids` chỉ là bản tham chiếu không cache.
