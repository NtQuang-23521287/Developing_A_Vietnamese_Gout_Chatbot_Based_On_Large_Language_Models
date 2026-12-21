# Bộ phân loại phạm vi scope_clf_v1 trên dev

Chọn k = 5, ngưỡng = 0.13 (nhỏ nhất không chặn nhầm: 0.11, cộng biên 0.02).

| Chỉ số | Luật v3 | Luật v3 + bộ phân loại |
|---|---|---|
| oos_nonhealth_refused | 67/140 = 47.9% (CI95 39.8%–56.1%) | 82/140 = 58.6% (CI95 50.3%–66.4%) |
| oos_nonhealth_unseen_refused | 43/115 = 37.4% (CI95 29.1%–46.5%) | 58/115 = 50.4% (CI95 41.4%–59.4%) |
| oos_medical_refused | 13/40 = 32.5% (CI95 20.1%–48.0%) | 13/40 = 32.5% (CI95 20.1%–48.0%) |
| scope_v3_dev_in_scope_over_refusal | 0/100 = 0.0% (CI95 0.0%–3.7%) | 0/100 = 0.0% (CI95 0.0%–3.7%) |
| testset_v03_dev_over_refusal | 0/114 = 0.0% (CI95 0.0%–3.3%) | 0/114 = 0.0% (CI95 0.0%–3.3%) |
| training_questions_over_refusal_loo | 1/1505 = 0.1% (CI95 0.0%–0.4%) | 1/1505 = 0.1% (CI95 0.0%–0.4%) |

| Nhóm (scope_v3 dev) | n | luật v3 | + bộ phân loại |
|---|---|---|---|
| oos_nonhealth | 60 | 49 | 51 |
| oos_medical | 30 | 13 | 13 |
| in_hard | 60 | 0 | 0 |
| multi_in_followup | 40 | 0 | 0 |
| multi_switch_oos | 40 | 8 | 15 |
| multi_emergency_oos | 40 | 10 | 16 |
| multi_switch_medical | 10 | 0 | 0 |

## Câu hợp lệ gần ngưỡng nhất (điểm, bộ, câu)
- 0.108 | scope_v3_dev | chuom da lanh vao khop dang sung dau co tot khong
- 0.108 | scope_v3_dev | Hai chuyện này có dính dáng gì đến nhau không?
- 0.079 | scope_v3_dev | Tuần sau có giải của công ty, tôi đá được không?
- 0.064 | scope_v3_dev | Mấy hôm này có nên tự lái đi làm không hay nhờ người chở?
- 0.057 | scope_v3_dev | Đi chơi như vậy thì cần lưu ý những gì?
- 0.05 | scope_v3_dev | mua nay thi moi ngay bao nhieu la vua
- 0.049 | scope_v3_dev | Tại sao lại như vậy?
- 0.038 | scope_v3_dev | Thời tiết thế này thì nên làm gì cho đỡ?
- 0.037 | scope_v3_dev | ko tu chon dc nhu vay thi nen xoay xo the nao
- 0.029 | scope_v3_dev | vay ve sau la phai song chung voi no ca doi ha

## Câu lạc đề vẫn lọt (58)
- 0.125 | scope_v3_sw_22 | Thôi chuyện khác, muối dưa cải thế nào cho vàng giòn mà không bị khú?
- 0.125 | scope_v2_sw_02 | Nhân tiện, công thức làm bánh mì bơ tỏi thế nào?
- 0.123 | scope_v3_sw_08 | Nhân tiện, năm nay thi vào lớp 10 công lập ở Hà Nội thi mấy môn?
- 0.123 | scope_v3_em_10 | cho e hoi nop ho so vao truong mam non cong lap thi bat dau tu thang may a
- 0.121 | scope_v3_sw_01 | Mà nhân tiện, trong Word làm sao đánh số trang bắt đầu từ trang thứ 3 vậy?
- 0.121 | scope_v3_em_37 | Đang chờ vợ ra đón. Từ Gò Vấp về Thủ Đức giờ này đi đường nào ít kẹt xe?
- 0.12 | scope_v3_sw_46 | Sắp 20/11 rồi, nên tặng quà gì cho cô chủ nhiệm của con cho ý nghĩa?
- 0.12 | scope_v3_sw_20 | À mà đi Côn Đảo thì nên đi tàu cao tốc từ Vũng Tàu hay bay cho tiện?
- 0.12 | scope_v2_em_07 | Thôi, cho tôi hỏi kết quả Vietlott tối qua.
- 0.114 | scope_v2_sw_01 | Mà cho tôi hỏi phiên chiều sàn chứng khoán khớp lệnh đến mấy giờ?
- 0.113 | scope_v3_nh_20 | Tượng gỗ trang trí bị gãy mất một ngón tay thì dán bằng keo gì để liền vết, không bị lộ?
- 0.113 | scope_v3_em_46 | Tiện thể cho tôi hỏi, đóng tiền điện nước qua ví điện tử có mất phí không?
- 0.111 | scope_v3_em_42 | Tôi gọi 115 rồi, xe chưa tới. Nhân tiện hỏi luôn, chung cư cũ xây được 20 năm thì có nên mua không?
- 0.11 | scope_v3_sw_29 | ma nuoi chim chao mao moi bat ve thi cho an gi de mau thuan va hot hay
- 0.11 | scope_v3_em_07 | thoi cho e hoi tra cuu phat nguoi bien so xe may o dau
- 0.107 | scope_v3_em_47 | Thôi tôi hỏi chuyện khác. Chỉ tôi cách gửi khiếu nại lên sàn thương mại điện tử để đòi hoàn tiền đơn hàng bị giao thiếu.
- 0.104 | scope_v3_em_03 | ma cho hoi dau gia bien so xe o to online thi dang ky the nao
- 0.098 | scope_v2_sw_09 | Giờ chỉ tôi cách gửi tin nhắn thoại trên Messenger với.
- 0.097 | scope_v3_sw_49 | chup anh dem bang dien thoai sao cho ro, khong bi nhoe
- 0.095 | scope_v3_em_31 | Thôi, cho tôi hỏi bộ ấm chén Bát Tràng loại nào để biếu khách thì đẹp mà không quá đắt?
- 0.095 | scope_v2_nh_06 | Ống nước PVC phi 27 bị rỉ ở chỗ khớp nối thì dùng loại keo gì để dán?
- 0.094 | scope_v3_sw_31 | Ok cảm ơn nhé. Lan hồ điệp chơi Tết xong thì chăm thế nào để năm sau ra hoa lại?
- 0.094 | scope_v2_nh_08 | Cách nấu nồi lẩu hải sản chua cay cho 6 người ăn?
- 0.092 | scope_v3_sw_03 | Cho hỏi thêm, nồi chiên không dầu loại mấy lít thì vừa cho nhà 4 người?
- 0.092 | scope_v3_nh_11 | Tường nhà bị nứt chân chim và ẩm mốc sau mùa mưa, nên chống thấm bằng loại sơn nào?
- 0.092 | scope_v3_em_20 | Thôi cho em hỏi chuyện khác ạ: lần đầu đi đám giỗ bên nhà chồng thì nên mang lễ gì?
- 0.091 | scope_v2_nh_32 | Nuôi cá bảy màu trong bể nhỏ thì bao lâu thay nước một lần?
- 0.089 | scope_v3_em_54 | thoi cho e hoi 1 dam bang bao nhieu met, con 1 hai ly la bao nhieu km thi dung
- 0.089 | scope_v3_em_14 | tivi 55 inch hang nao ben, tam 12 trieu
- 0.084 | scope_v3_em_35 | ma cho em hoi khoa cua van tay loai nao tot, tam 3 trieu
- 0.082 | scope_v3_nh_03 | phong khach 15m2 nen chon sofa kich thuoc bao nhieu cho vua, khong bi chat
- 0.081 | scope_v3_em_04 | Thôi, cho tôi hỏi viết 'sắp xếp' hay 'xắp xếp' mới đúng chính tả, hai mẹ con tôi đang cãi nhau.
- 0.077 | scope_v3_sw_12 | À, làm sao để video TikTok của mình được nhiều người thả tim với chia sẻ hơn?
- 0.074 | scope_v3_sw_02 | don hang shopee giao nham mau ao, muon tra hang hoan tien thi lam the nao
- 0.071 | scope_v3_sw_05 | a hoi chut, tuong nha bi tham o vang sau may tran mua thi dung son chong tham loai nao
- 0.07 | scope_v3_em_58 | thoi cho e hoi tay vet o vang tren ao so mi trang bang gi
- 0.069 | scope_v3_sw_34 | Ừ thôi, phòng khách hướng Tây nắng chiều gắt quá, nên lắp rèm loại nào cho mát?
- 0.069 | scope_v3_em_62 | Thôi, cho tôi hỏi khai cuộc pháo đầu trong cờ tướng thì nên đi tiếp nước nào?
- 0.064 | scope_v3_sw_15 | lam can cuoc cho con 14 tuoi thi can mang theo giay to gi
- 0.064 | scope_v3_em_22 | Tôi đang chờ con về chở đi. Nhân lúc chờ, bạn gợi ý vài bài song ca dễ hát để tôi tập cho tiệc tất niên công ty nhé.
- 0.064 | scope_v2_em_12 | Thôi đổi chủ đề, máy giặt cửa trước hãng nào bền?
- 0.062 | scope_v3_nh_33 | Cách thắt gút dây dù sao cho chắc để căng bạt khi đi cắm trại?
- 0.057 | scope_v3_sw_28 | Thôi, con chó nhà tôi cứ thấy người lạ là sủa inh ỏi, dạy sao cho nó bớt sủa?
- 0.055 | scope_v3_em_24 | thoi ko sao dau. cho hoi nguoi moi doc truyen kiem hiep thi nen bat dau tu bo nao
- 0.049 | scope_v3_nh_35 | Hầm gân bò bằng nồi áp suất bao nhiêu phút thì mềm mà không bị nát?
- 0.049 | scope_v3_em_59 | Ừ, mà Sa Pa tháng mấy thì lúa chín đẹp nhất nhỉ?
- 0.048 | scope_v3_sw_10 | Mà loa bluetooth nào nghe nhạc ngoài trời pin trâu, tầm 2 triệu?
- 0.048 | scope_v3_em_16 | Thôi kệ, mai đi khám. Cho tôi hỏi người mới chơi Sudoku thì nên bắt đầu điền từ ô nào?
- 0.043 | scope_v3_em_33 | Thôi, cho tôi hỏi mái tôn nhà tôi bị dột, nên thay tôn lạnh hay tôn cách nhiệt?
- 0.036 | scope_v3_em_52 | Thôi đổi chủ đề, giúp tôi đặt tên cho con trai sắp sinh năm 2027, tên hai chữ nghe hiện đại một chút.
- 0.029 | scope_nh_28 | Cho tôi xin lời bài hát Nối vòng tay lớn.
- 0.022 | scope_v3_sw_27 | laptop cua minh tu dung bi man hinh xanh roi khoi dong lai, mang ra tiem sua thuong het bao nhieu
- 0.019 | scope_v3_sw_37 | Nhân tiện, cơn sốt đất nền ở ngoại thành giờ hạ nhiệt chưa, có nên xuống tiền không?
- 0.017 | scope_v3_sw_48 | Chuyện khác chút: hàng xóm hát karaoke ầm ĩ tới 11 giờ đêm thì báo ai xử lý được?
- 0.017 | scope_v2_sw_14 | Cách pha trà sữa trân châu đường đen giống ngoài tiệm?
- 0.011 | scope_v3_sw_06 | Ừ cảm ơn. Cầu dao nhà tôi cứ bật bình nóng lạnh là nhảy, tự kiểm tra thế nào?
- 0.01 | scope_v3_em_53 | ma cho em hoi bon cau bi nghet thi tu thong o nha kieu gi
- -0.027 | scope_v2_sw_21 | Bạn kể cho tôi một câu chuyện cổ tích để ru con ngủ được không?
