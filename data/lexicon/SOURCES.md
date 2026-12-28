# Nguồn từ điển (lexicon)

Các tệp trong thư mục này là danh sách từ (chỉ từ, không định nghĩa) được rút gọn và sắp xếp
lại từ các bộ dữ liệu mở. Chúng dùng để: thống kê vốn từ, gợi ý sửa lỗi gõ và kiểm tra một từ
có nằm trong vốn từ của ngôn ngữ hay không. **Danh sách từ không phải tri thức** — mô hình không
suy ra nghĩa của từ chỉ vì từ đó có trong danh sách.

| Tệp | Số từ | Nguồn | Giấy phép |
|---|---|---|---|
| `en.txt` | 100.000 | `first20hours/google-10000-english` (10.000 từ thông dụng nhất) + `dwyl/english-words` (`words_alpha.txt`, phần còn lại) | Public domain / Unlicense |
| `zh.txt` | 60.000 | `fxsjy/jieba` (`jieba/dict.txt`, 60.000 từ Hán có tần suất cao nhất, 1–4 chữ Hán) | MIT |
| `vi.txt` | 71.832 | `duyet/vietnamese-wordlist` (`Viet74K.txt`, đã lọc ký tự lạ và viết thường) | GPL-2.0 (chỉ dùng làm dữ liệu từ điển cục bộ) |

Tổng: **231.832 từ** thuộc 3 ngôn ngữ (Việt, Anh, Trung).
