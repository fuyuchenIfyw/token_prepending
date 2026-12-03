# Token Prepending — Đồ án NLP tại UIT

Đây là đồ án môn Xử lý ngôn ngữ tự nhiên của sinh viên Trường Đại học Công nghệ Thông tin, ĐHQG-HCM (UIT), dựa trên paper *Token Prepending: A Training-Free Approach for Eliciting Better Sentence Embeddings from LLMs* của Yuchen Fu và cộng sự (ACL 2025). [ACL Anthology](https://aclanthology.org/2025.acl-long.159/)

Trong một decoder-only LLM, causal attention cho mỗi token truy cập chính nó và các vị trí đứng trước. Token Prepending (TP) chèn token giữ chỗ `<PST>` trước văn bản nguồn. Trong một số decoder block đầu, TP thay hidden state của `<PST>` bằng embedding của token cuối prompt từ block trước. Các token trong văn bản có thể truy cập thông tin đã được tổng hợp ở vị trí `<PST>`. Phương pháp của tác giả hoạt động trong quá trình suy luận và không cần fine-tuning. [Paper, mục 4](https://aclanthology.org/2025.acl-long.159v2.pdf)

Nhóm thực hiện hai phần. **Reproduction** tái lập phép so sánh Vanilla và TP trên STS-B. **External Evaluation** mở rộng phép so sánh trên STS22-en, SemRel-eng và STS17-en, với cả embedding ở layer cuối và layer áp chót.

## Cấu trúc repository

| Thành phần | Vai trò |
| --- | --- |
| [`senllm/`](senllm/) | Triển khai backbone Llama, Qwen2 và Gemma2 với Token Prepending. |
| [`evaluate.py`](evaluate.py) | Chạy Reproduction với SentEval, gồm STS-B. |
| [`config.yaml`](config.yaml) | Khai báo cấu hình backbone, prompt và layer cho Reproduction. |
| [`scripts/eval_external.py`](scripts/eval_external.py) | Mã hóa cặp câu, tính điểm, lưu cấu hình và xử lý resume cho External Evaluation. |
| [`scripts/check_datasets.py`](scripts/check_datasets.py) | Kiểm tra schema, nhãn, phân phối điểm, độ dài câu, cặp trùng và overlap. |
| [`notebooks/run_reproduce.ipynb`](notebooks/run_reproduce.ipynb) | Notebook Kaggle/Colab cho Reproduction STS-B. |
| [`notebooks/external_evaluation.ipynb`](notebooks/external_evaluation.ipynb) | Notebook Kaggle chạy audit và ma trận External Evaluation. |
| [`results/external_evaluation/`](results/external_evaluation/) | Bốn tệp minh chứng từ lần chạy full trên Kaggle. |

## Hướng dẫn chạy

### Cài dependencies

Trên Kaggle hoặc Colab, chọn runtime GPU có sẵn PyTorch hỗ trợ CUDA. Chạy cell cài dependencies của notebook tương ứng. Cả hai notebook dùng `transformers==4.46.3`. Notebook External Evaluation ghim thêm các phiên bản phụ thuộc và giữ bản PyTorch CUDA của Kaggle.

Nếu chạy Reproduction thủ công từ môi trường Linux có PyTorch hỗ trợ CUDA, cài các gói giống notebook rồi tải dữ liệu SentEval từ thư mục gốc của repo.

```bash
python -m pip install "transformers==4.46.3" accelerate prettytable colorama pyyaml scipy scikit-learn tqdm datasets sentencepiece
(cd SentEval/data/downstream && bash download_dataset.sh)
```

### Reproduction trên STS-B

1. Mở [notebook Reproduction](notebooks/run_reproduce.ipynb), bật Internet và chọn GPU. Trên Kaggle chọn **T4 × 2**.
2. Chạy các cell thiết lập repo, cài dependencies và tải dữ liệu SentEval.
3. Chạy cell STS-B. Cell gọi `evaluate.py` ở chế độ test với Qwen2-7B FP16, Pretended CoT và seed `3407`. Vanilla lấy output layer `-1`. TP lấy output layer `-2` và dùng TP scope `[1, 6)`. Kết quả được ghi vào `results/stsb.txt`.

### External Evaluation trên Kaggle

1. Mở [notebook External Evaluation](notebooks/external_evaluation.ipynb), bật **Internet** và chọn **GPU T4 × 2**.
2. Điền cấu hình trong cell thiết lập. `REPO_REF` là SHA đầy đủ của lần thực nghiệm được báo cáo. [Commit thực nghiệm](https://github.com/lmhoang06/token_prepending/commit/ed43d9027f5250d44e874b3d9fe7c9ee644d5438)

   ```python
   REPO_REF = "ed43d9027f5250d44e874b3d9fe7c9ee644d5438"
   MODE = "smoke"
   SEED = 3407
   RESUME = True
   ```

3. Chạy các cell theo thứ tự. `MODE="smoke"` lấy 50 cặp đầu của mỗi dataset theo thứ tự đã ghim. Sau khi smoke hoàn tất, đổi sang `MODE="full"` và chạy lại để đánh giá toàn bộ 3.047 cặp.
4. `SEED` được truyền tường minh vào evaluator. `RESUME=True` tái sử dụng kết quả khi revision, mẫu dữ liệu, seed, cơ chế PST, cấu hình, code và môi trường khớp. Khi mở phiên Kaggle mới, đặt lại CSV của đúng mode vào thư mục output trước khi tiếp tục.

Thư mục output là `/kaggle/working/token_prepending_external`. Notebook ghi `external_{MODE}.csv` cho điểm và cấu hình từng lượt, `summary_{MODE}.json` cho bảng điểm và delta sau khi đủ ma trận, `evaluation_{MODE}.log` cho tiến độ và `dataset_audit.json` cho báo cáo dữ liệu. Smoke và full dùng riêng CSV, summary và log.

### Cấu hình External Evaluation

| Tham số | Giá trị |
| --- | --- |
| Model | `Qwen/Qwen2-7B` |
| Precision | FP16 |
| Seed | `3407` |
| PST initialization | Generator CPU riêng, sinh trực tiếp ở dtype của embedding |
| Prompt | Pretended CoT |
| Initial batch size | `8` |
| Max length | `512` token mỗi prompt |
| TP scope | `[1, 6)`, gồm decoder block có index từ 1 đến 5 |
| Output layer | `-1` (Final-layer Embedding) và `-2` (Intermediate-layer Embedding) |
| Metric | Spearman × 100 trên thứ hạng cosine similarity |
| Hardware | Tesla T4 × 2 |

Trong mỗi dataset, hai phương pháp dùng cùng cặp mẫu. Khi cần truncation, evaluator giữ cùng đoạn văn bản nguồn và giữ phần cuối prompt. Khi gặp CUDA OOM, evaluator chia batch ở cùng giới hạn 512 token.

## Kết quả External Evaluation

Bảng gồm 12 kết quả từ ba dataset, hai phương pháp và hai output layer. **Macro Average** lấy trung bình không trọng số của ba điểm chưa làm tròn trong mỗi cột. Bảng hiển thị hai chữ số thập phân. [CSV gốc](results/external_evaluation/external_full.csv) · [Bảng tổng hợp JSON](results/external_evaluation/summary_full.json)

| Dataset | Số cặp | Vanilla (-1) | TP (-1) | Vanilla (-2) | TP (-2) |
| --- | ---: | ---: | ---: | ---: | ---: |
| STS22-en | 197 | 44.27 | 38.14 | 46.56 | 40.82 |
| SemRel-eng | 2.600 | 78.66 | 78.77 | 79.26 | 79.69 |
| STS17-en | 250 | 80.51 | 81.00 | 82.47 | 83.02 |
| **Macro Average** | **3.047** | **67.82** | **65.97** | **69.43** | **67.85** |

### Dataset Audit

Audit ghi nhận 0 giá trị thiếu và 0 cặp trùng nội bộ trên cả ba dataset. Overlap được tính theo cặp câu sau chuẩn hóa, bỏ qua thứ tự hai câu trong cặp. Phạm vi test gồm bảy benchmark STS chính của paper. Phạm vi mở rộng tính thêm split train/dev của STS-B và SICK-R. [Dataset Audit gốc](results/external_evaluation/dataset_audit.json)

| Dataset | Overlap với split test gốc | Overlap trên toàn bộ split được audit |
| --- | ---: | ---: |
| STS22-en | 0 | 0 |
| SemRel-eng | 30 | 30 |
| STS17-en | 2 | 4 |

Lần chạy full giữ toàn bộ 3.047 cặp, kể cả các cặp overlap. Kết quả audit chỉ mô tả độ trùng trong các split đã kiểm tra. Mức độ giao với dữ liệu pretraining nằm ngoài phạm vi audit.

### Nhận xét và hạn chế

- TP cải thiện **4/6** phép so sánh tại cùng output layer, với điểm tăng ở SemRel-eng và STS17-en và giảm ở cả hai layer trên STS22-en. Macro Average của TP thấp hơn Vanilla **1,85 điểm** ở layer `-1` và **1,58 điểm** ở layer `-2`, tính từ điểm gốc.
- Intermediate-layer Embedding (`-2`) cho điểm cao hơn Final-layer Embedding (`-1`) trong cả **6** phép so sánh tương ứng giữa các layer, giữ nguyên dataset và phương pháp.
- **171/392 prompt duy nhất (43,62%)** của STS22-en cần truncation. SemRel-eng có 0/5.185 và STS17-en có 0/500 prompt duy nhất cần truncation. Độ dài văn bản và truncation là các giả thuyết có thể giải thích kết quả STS22-en. Dữ liệu hiện tại chưa xác lập quan hệ nhân quả. [Log lần chạy full](results/external_evaluation/evaluation_full.log)
- Khi chọn layer `-2`, forward vẫn chạy đủ 28 decoder block rồi lấy hidden state ở layer áp chót. Thực nghiệm đo chất lượng embedding trong một cấu hình model, một seed và một prompt. True Early-Exit, tốc độ inference và ý nghĩa thống kê nằm ngoài phạm vi đo của lần chạy này.

## Minh chứng thực nghiệm

- [`external_full.csv`](results/external_evaluation/external_full.csv) lưu 12 dòng điểm gốc cùng seed, cơ chế PST, revision và cấu hình từng lượt.
- [`summary_full.json`](results/external_evaluation/summary_full.json) lưu điểm Vanilla, TP và delta TP − Vanilla tại cùng output layer.
- [`dataset_audit.json`](results/external_evaluation/dataset_audit.json) lưu revision, schema, thống kê dữ liệu và overlap theo benchmark.
- [`evaluation_full.log`](results/external_evaluation/evaluation_full.log) lưu commit thực nghiệm, tiến độ, device map, truncation và điểm in trong lúc chạy.

## Citation và License

Trích dẫn Yuchen Fu, Zifeng Cheng, Zhiwei Jiang, Zhonghui Wang, Yafeng Yin, Zhengliang Li và Qing Gu (2025), *Token Prepending: A Training-Free Approach for Eliciting Better Sentence Embeddings from LLMs*, ACL 2025, trang 3168–3181. [Bản hội nghị](https://aclanthology.org/2025.acl-long.159/) · [Bản arXiv](https://arxiv.org/abs/2412.11556)

```bibtex
@article{fu2024token,
  title={Token Prepending: A Training-Free Approach for Eliciting Better Sentence Embeddings from LLMs},
  author={Fu, Yuchen and Cheng, Zifeng and Jiang, Zhiwei and Wang, Zhonghui and Yin, Yafeng and Li, Zhengliang and Gu, Qing},
  journal={arXiv preprint arXiv:2412.11556},
  year={2024}
}
```

Mã nguồn kế thừa từ repository của tác giả. Phần mã gốc giữ thông báo bản quyền © 2025 fuyuchenIfyw và giấy phép MIT. [Repository gốc](https://github.com/fuyuchenIfyw/token_prepending) · [MIT License](LICENSE)
