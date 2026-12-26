# combinesrc-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) hiện tượng
**kết hợp vài ví dụ liên quan với một nguồn độc lập cải thiện ước lượng
"cần tìm gì" nhưng làm giảm precision đầu danh sách** do cạnh tranh từ
bản ghi không liên quan, và đảo dấu khi danh sách trả về dài ra.

Lấy cảm hứng từ abstract của *When Combining Sources Improves Estimation
but Hurts Retrieval* (Aimoldin và cộng sự, arXiv:2612.39071, nộp
23/12/2026). Lab chỉ đọc abstract nên **không tái lập** mô hình Gaussian
chiều cao, giới hạn pool lớn hay số liệu EEG/ảnh/text gốc; mọi mô hình
dưới đây do lab tự hình thức hoá để kiểm chứng exact các cơ chế mà
abstract khẳng định, trong một pool rời rạc hữu hạn.

## Mô hình

Ba lớp trong `Q^3`: đích `mu_T=(1/4,0,0)`, cạnh tranh `mu_C=(0,1/2,0)`,
nền `mu_B=(0,0,0)`. Mỗi bản ghi là trung bình lớp cộng offset, mỗi toạ độ
độc lập nhận giá trị `-1,-1/2,0,1/2,1` với trọng số `1,4,6,4,1`. Pool là
census đầy đủ có trọng số của phân phối đó: đích 4096, cạnh tranh 2048,
nền 4096, tổng `N=10240` bản ghi.

Truy vấn `q(alpha) = (1-alpha) m + alpha s`:

- `m=(1/4,0,1/2)`: trung bình ví dụ, nhiễu theo hướng nền `+z`.
- `s=(1/4,1/2,0)`: nguồn độc lập, lệch theo hướng cạnh tranh `+y`
  (như detector huấn luyện trên hai hạng mục trong abstract).

Điểm của bản ghi `x` là `q·x`. Precision@k là kỳ vọng tỉ lệ bản ghi đích
trong top-k khi hoà điểm được phá ngẫu nhiên đều, tính exact từ các nhóm
điểm. Sai số ước lượng là `||q(alpha)-mu_T||^2`, tối thiểu exact tại
`alpha_est=1/2`: kết hợp giảm sai số từ `1/4` (mỗi đầu vào riêng lẻ)
xuống `1/8`.

## Phát hiện chính (benchmark 10 bảng, ~47 giây)

- **Đảo dấu top-ngắn/top-dài**: tại `alpha_est=1/2`, precision@50 giảm
  `0,52 -> 0,26` (-26 điểm phần trăm) trong khi precision@500 tăng
  `0,48 -> 0,543` (+6,3 điểm). Ước lượng tốt hơn gấp đôi, đầu danh sách
  tệ đi một nửa.
- **Ablation khớp abstract**: đổi toàn bộ lớp cạnh tranh thành nền (giữ
  nguyên N) biến mất mát @50 thành lãi `+0,09`; giảm một nửa nền (xoá
  đúng số bản ghi bằng lớp cạnh tranh) thì mất mát còn nặng hơn
  (`-0,42`). Thủ phạm là cạnh tranh, không phải kích thước pool.
- **Vùng giữa: trọng số nhỏ hơn thắng cả hai đầu vào**: tại k=200,
  `alpha*=0,10` cho precision `0,51`, hơn ví dụ đơn lẻ `0,40` và hơn
  `alpha_est` `0,395` tới +11 điểm; tại k=150/250 cũng vậy (+2,7/+2,0
  điểm). Tại k=500, `alpha*` trùng đúng `alpha_est=1/2`.
- **Tính đơn điệu của abstract vỡ trong pool rời rạc**: abstract khẳng
  định trọng số tối ưu cho precision không bao giờ giảm khi danh sách
  dài ra (giới hạn pool lớn, Gaussian). Trong census 32 cấu hình của
  lab, `alpha*_prec(k)` vi phạm đơn điệu ở **32/32** cấu hình (cả
  min-argmax lẫn max-argmax trên lưới alpha bước 1/20): nhóm hoà điểm
  lớn của phân phối offset hữu hạn làm precision nhảy bậc theo k, và
  `alpha*` quay về 0 ở nhiều k lớn (k=750..5000 trong cấu hình chính,
  trừ k=1500). Đây là giới hạn của mô hình rời rạc, không phải phản bác
  định lý giới hạn — nhưng cho thấy không thể chuyển khẳng định đơn
  điệu sang pool hữu hạn có hoà điểm mà không kiểm chứng.
- **Census dấu tại alpha_est (k=50 so k=500, 32 cấu hình)**: đảo dấu
  (-,+) chỉ 4/32, cả hai cùng lãi 2/32, cả hai cùng lỗ 26/32, và đảo
  ngược (+,-) **0/32**: khi kết hợp giúp đầu danh sách thì nó cũng
  không hại danh sách dài trong census này; chiều hại-trước-lợi-sau là
  chiều duy nhất của đảo dấu.
- **Cửa sổ kích thước cạnh tranh**: không có cạnh tranh thì lãi cả hai
  đầu (+0,06/+0,078); cạnh tranh bằng 1/8 lớp đích đã đủ gây đảo dấu
  (-0,098/+0,118); cạnh tranh lớn bằng lớp đích thì lỗ cả hai đầu
  (-0,10/-0,236) — đảo dấu chỉ sống trong cửa sổ cạnh tranh vừa.
- **Ngưỡng lệch nguồn**: nguồn lệch `sy<=1/8` về phía cạnh tranh thì
  vẫn lãi @50; `sy>=1/4` bắt đầu đảo dấu; lệch quá lớn (`sy>=3/4`) lỗ
  cả @500 dù `alpha_est` tự co lại (0,31 rồi 0,20).
- **Cửa sổ nhiễu ví dụ**: ví dụ quá sạch (`mz=1/8`) hay quá nhiễu
  (`mz>=3/4`) đều lỗ cả hai đầu; đảo dấu cần nhiễu ví dụ vừa
  (`mz=1/2` trong cấu hình chính) — ít ví dụ hơn không tự động làm
  nguồn độc lập đáng giá hơn cho retrieval.
- **Precision không đơn điệu theo alpha**: @50 tăng trước (0,52 tại
  alpha=0 lên 0,59 tại alpha=0,15–0,20) rồi mới sụp; trọng số nhỏ
  giúp cả đầu danh sách, trọng số tối ưu cho ước lượng thì phá nó.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 12 test, <1 giây
python3 benchmarks/bench.py                # 10 bảng, ~47 giây
```

## Giới hạn

Chỉ đọc abstract; không tái lập mô hình Gaussian/giới hạn pool lớn/số
liệu gốc. Pool là census trọng số của phân phối offset 5 giá trị nên hoà
điểm rất lớn — chính cơ chế làm vỡ tính đơn điệu ở trên. Chưa xét:
offset liên tục/nhiều chiều, ví dụ lấy mẫu thật thay vì trung bình cố
định, nguồn học từ dữ liệu, precision theo phân vị thay vì top-k cố định.

## English summary

Exact rational simulation of combining few-shot examples with a biased
independent source for retrieval. The estimation-optimal weight halves
estimation error yet drops precision@50 from 0.52 to 0.26 while raising
precision@500 from 0.48 to 0.543; replacing the competing class with
background flips the loss into a gain, halving background does not. In
the middle regime a smaller weight beats both inputs. The abstract's
monotonicity of the precision-optimal weight in list length fails in
all 32 finite discrete census configurations, due to large tie groups.
