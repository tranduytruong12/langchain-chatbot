# 🤖 RAG Document Chatbot

Một dự án Chatbot hỏi đáp tài liệu (Document QA) sử dụng mô hình RAG (Retrieval-Augmented Generation) được xây dựng bằng Python, LangChain và OpenAI. 

Chatbot có khả năng tải hàng loạt các tệp PDF, nhúng (embed) nội dung, lưu trữ vào cơ sở dữ liệu véc-tơ (ChromaDB) và tìm kiếm ngữ cảnh phù hợp để trả lời chính xác câu hỏi của người dùng.

---

## ✨ Tính năng nổi bật

- 📄 **Xử lý PDF hàng loạt:** Tự động nạp, đọc và bóc tách các tệp PDF từ thư mục chứa dữ liệu bằng `PyPDFLoader`.
- ✂️ **Chia nhỏ văn bản thông minh:** Sử dụng `RecursiveCharacterTextSplitter` phân chia tự động có lấp lề (overlap), đảm bảo không đứt gãy ngữ cảnh.
- 🧠 **Vector Database:** Ứng dụng `Chroma` lưu trữ các thẻ nhúng (embeddings) tạo bởi `text-embedding-3-small`.
- 🔎 **Tìm kiếm MMR:** Retriever sử dụng thuật toán MMR (Maximal Marginal Relevance) để mang về các kết quả có tính liên quan kết hợp độ đa dạng cao nhất.
- 💡 **LCEL Pipeline (LangChain Expression Language):** Chuỗi xử lý hiện đại, dễ dàng bảo trì kết hợp chuẩn xác với mô hình ngôn ngữ lớn `gpt-4o-mini`.

---

## 🛠️ Công nghệ sử dụng

- **Ngôn ngữ:** Python 3.10+
- **Core Framework:** [LangChain](https://python.langchain.com/) (bao gồm `langchain-core`, `langchain-community`, `langchain-openai`)
- **Mô hình AI:** OpenAI (`gpt-4o-mini` & `text-embedding-3-small`)
- **Vector Database:** [ChromaDB](https://www.trychroma.com/) (thông qua thư viện `langchain_chroma`)
- **Xử lý & Cắt văn bản:** `pypdf`, `langchain-text-splitters`, `tiktoken`

---

## 🚀 Hướng dẫn cài đặt

### 1. Yêu cầu hệ thống
- Máy tính đã cài đặt Python (đề xuất bản >= 3.9)
- Có tài khoản và API Key của OpenAI.

### 2. Cài đặt chi tiết
Thực hiện các bước sau trong Terminal / Command Prompt:

```bash
# Clone dự án (nếu có Git repo) hoặc di chuyển vào thư mục dự án
cd rag-chatbot

# Tạo môi trường ảo (Virtual Environment)
python -m venv .venv

# Kích hoạt môi trường ảo (Windows)
.venv\Scripts\activate
# Hoặc trên macOS/Linux: source .venv/bin/activate

# Cài đặt danh sách thư viện yêu cầu
pip install -r requirements.txt
```

### 3. Cấu hình biến môi trường (`.env`)
Tạo một tệp tin mới có tên `.env` nằm ở thư mục gốc của dự án. File này chứa các key bảo mật của bạn:
```ini
OPENAI_API_KEY="sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
```

---

## 🎯 Hướng dẫn sử dụng

### 1. Chuẩn bị tài liệu
Tạo thư mục `data` (nếu chưa có sẵn). Sao chép tất cả các file tài liệu dạng `.pdf` của bạn vào bên trong thư mục này:
```text
rag-chatbot/
└── data/
    ├── sach_huong_dan_su_dung.pdf
    └── bao_cao_tai_chinh.pdf
```

### 2. Chạy ứng dụng
Mở terminal và khởi chạy file `chatbot.py`:
```bash
python chatbot.py
```

### Quá trình thực thi bao gồm:
1. **Load data:** Tự động quyét và bóc tách toàn bộ tài liệu PDF bên trong thư mục data.
2. **Chunking & Embedding:** Chia nhỏ văn bản và tính toán vector embeddings.
3. **Save DB:** Lưu trữ dữ liệu vector vào ổ đĩa cục bộ (chỉ mục `.data/chroma`).
4. **Query:** Nhận truy vấn từ người dùng và phản hồi kết quả đính kèm đầy đủ nguồn trích dẫn.

> 💡 *Để tùy chỉnh nội dung câu hỏi, bạn có thể chỉnh sửa lại giá trị biến `query` nằm bên trong tệp `chatbot.py` (tại khung Bước 12).*

---

## 📂 Tổ chức mã nguồn

```text
rag-chatbot/
│
├── data/                  # Thư mục lưu các file PDF chứa kiến thức
│   └── chroma/            # (Tự động sinh) Cơ sở dữ liệu nội bộ của Chroma
│
├── .env                   # Khai báo biến môi trường (OPENAI_API_KEY)
├── .gitignore             # Danh sách loại trừ các file cache, db khi commit
├── chatbot.py             # Script thực thi chính của ứng dụng
└── requirements.txt       # Danh sách các thư viện mã nguồn mở Python
```

---

## ⚠️ Thông tin mở rộng dành cho Lập trình viên

- Kịch bản hiện tại ở `chatbot.py` sẽ **reset toàn bộ dữ liệu VectorDB sau mỗi lần khởi chạy** để thuận tiện cho quá trình thử nghiệm phát triển (dev-mode). Bạn có thể loại bỏ mã lệnh xóa ở `Bước 5` nếu ứng dụng đã đi vào vào quá trình sử dụng thực tế (Production), mục đích để hệ thống bỏ qua bước nhúng dữ liệu từ đầu.
- RAG Chain được format sử dụng phương pháp **LCEL (`RunnableLambda`)**. Đây là chuẩn thiết kế mạnh mẽ và linh hoạt nhất thay thế cho các methods `RetrievalQA` hay hàm kế thừa cũ trong các phiên bản trước của LangChain.
