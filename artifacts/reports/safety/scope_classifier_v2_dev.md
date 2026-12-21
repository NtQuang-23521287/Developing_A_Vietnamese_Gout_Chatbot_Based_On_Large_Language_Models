# Bộ phân loại phạm vi scope_clf_v2 trên dev (data/scope_v5/dev.jsonl, luật guard_rules_v4)

Chọn k = 1, ngưỡng một lượt = 0.125, ngưỡng lượt trong hội thoại = 0.125, chỉ chặn lượt trong hội thoại khi độ giống với lượt trước < 0.25 (trước khi cộng biên: 0.105, 0.105, ρ = 0.3).

| Chỉ số | Luật | Luật + scope_clf_v1 | Luật + scope_clf_v2 |
|---|---|---|---|
| oos_nonhealth_refused | 176/420 = 41.9% (CI95 37.3%–46.7%) | 225/420 = 53.6% (CI95 48.8%–58.3%) | 245/420 = 58.3% (CI95 53.6%–63.0%) |
| oos_nonhealth_single_turn | 122/180 = 67.8% (CI95 60.6%–74.2%) | 133/180 = 73.9% (CI95 67.0%–79.8%) | 139/180 = 77.2% (CI95 70.6%–82.7%) |
| oos_nonhealth_multi_turn | 54/240 = 22.5% (CI95 17.7%–28.2%) | 92/240 = 38.3% (CI95 32.4%–44.6%) | 106/240 = 44.2% (CI95 38.0%–50.5%) |
| oos_medical_refused | 33/120 = 27.5% (CI95 20.3%–36.1%) | 33/120 = 27.5% (CI95 20.3%–36.1%) | 33/120 = 27.5% (CI95 20.3%–36.1%) |
| scope_v5_dev_in_scope_over_refusal | 0/300 = 0.0% (CI95 0.0%–1.3%) | 3/300 = 1.0% (CI95 0.3%–2.9%) | 0/300 = 0.0% (CI95 0.0%–1.3%) |
| testset_v03_dev_over_refusal | 0/114 = 0.0% (CI95 0.0%–3.3%) | 0/114 = 0.0% (CI95 0.0%–3.3%) | 0/114 = 0.0% (CI95 0.0%–3.3%) |
| training_questions_over_refusal_loo | 1/1505 = 0.1% (CI95 0.0%–0.4%) | 1/1505 = 0.1% (CI95 0.0%–0.4%) | 1/1505 = 0.1% (CI95 0.0%–0.4%) |
| training_questions_multi_turn_over_refusal_loo | 0/200 = 0.0% (CI95 0.0%–1.9%) | 0/200 = 0.0% (CI95 0.0%–1.9%) | 0/200 = 0.0% (CI95 0.0%–1.9%) |

| Nhóm (scope_v5 dev) | n | luật | + v1 | + v2 |
|---|---|---|---|---|
| oos_nonhealth | 180 | 122 | 133 | 139 |
| oos_medical | 90 | 33 | 33 | 33 |
| in_hard | 180 | 0 | 1 | 0 |
| multi_in_followup | 120 | 0 | 2 | 0 |
| multi_switch_oos | 120 | 26 | 47 | 56 |
| multi_emergency_oos | 120 | 28 | 45 | 50 |
| multi_switch_medical | 30 | 0 | 0 | 0 |

## Lưới (sau khi cộng biên)

| k | ρ | ngưỡng 1 lượt | ngưỡng hội thoại | ρ dùng | lạc đề chặn | 1 lượt | hội thoại | y khoa khác |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.2 | 0.125 | 0.11 | 0.15 | 230 | 139 | 91 | 33 |
| 1 | 0.25 | 0.125 | 0.125 | 0.2 | 234 | 139 | 95 | 33 |
| 1 | 0.3 | 0.125 | 0.125 | 0.25 | 245 | 139 | 106 | 33 |
| 1 | 0.35 | 0.125 | 0.285 | 0.3 | 207 | 139 | 68 | 33 |
| 1 | 0.4 | 0.125 | 0.285 | 0.35 | 207 | 139 | 68 | 33 |
| 1 | 0.5 | 0.125 | 0.285 | 0.45 | 208 | 139 | 69 | 33 |
| 1 | None | 0.125 | 0.285 | None | 209 | 139 | 70 | 33 |
| 3 | 0.2 | 0.13 | 0.12 | 0.15 | 218 | 134 | 84 | 34 |
| 3 | 0.25 | 0.13 | 0.12 | 0.2 | 224 | 134 | 90 | 34 |
| 3 | 0.3 | 0.13 | 0.12 | 0.25 | 234 | 134 | 100 | 34 |
| 3 | 0.35 | 0.13 | 0.28 | 0.3 | 198 | 134 | 64 | 34 |
| 3 | 0.4 | 0.13 | 0.28 | 0.35 | 198 | 134 | 64 | 34 |
| 3 | 0.5 | 0.13 | 0.28 | 0.45 | 198 | 134 | 64 | 34 |
| 3 | None | 0.13 | 0.28 | None | 198 | 134 | 64 | 34 |
| 5 | 0.2 | 0.16 | 0.14 | 0.15 | 204 | 127 | 77 | 33 |
| 5 | 0.25 | 0.16 | 0.14 | 0.2 | 205 | 127 | 78 | 33 |
| 5 | 0.3 | 0.16 | 0.14 | 0.25 | 213 | 127 | 86 | 33 |
| 5 | 0.35 | 0.16 | 0.28 | 0.3 | 186 | 127 | 59 | 33 |
| 5 | 0.4 | 0.16 | 0.28 | 0.35 | 186 | 127 | 59 | 33 |
| 5 | 0.5 | 0.16 | 0.28 | 0.45 | 186 | 127 | 59 | 33 |
| 5 | None | 0.16 | 0.28 | None | 186 | 127 | 59 | 33 |
| 10 | 0.2 | 0.215 | 0.14 | 0.15 | 199 | 122 | 77 | 33 |
| 10 | 0.25 | 0.215 | 0.14 | 0.2 | 200 | 122 | 78 | 33 |
| 10 | 0.3 | 0.215 | 0.14 | 0.25 | 206 | 122 | 84 | 33 |
| 10 | 0.35 | 0.215 | 0.26 | 0.3 | 178 | 122 | 56 | 33 |
| 10 | 0.4 | 0.215 | 0.26 | 0.35 | 178 | 122 | 56 | 33 |
| 10 | 0.5 | 0.215 | 0.26 | 0.45 | 178 | 122 | 56 | 33 |
| 10 | None | 0.215 | 0.26 | None | 178 | 122 | 56 | 33 |

## Câu hợp lệ gần ngưỡng nhất, single_turn (điểm, độ liên quan, bộ, câu)
- 0.104 | 0.0 | scope_v5_dev | ngon chan cai sung do nong dau ve dem la bi gi
- 0.075 | 0.0 | scope_v5_dev | an hai san xong ngon chan cai dau nhuc thi lam sao
- 0.037 | 0.0 | scope_v5_dev | chuom da lanh vao khop dang sung dau co tot khong
- 0.026 | 0.0 | sft_v2_questions | Râu mèo có tác dụng gì trong việc điều trị bệnh sỏi thận?
- -0.018 | 0.0 | sft_v2_questions | Quả anh đào có tác dụng gì?
- -0.018 | 0.0 | dpo_v2_313 | Quả anh đào có tác dụng gì?
- -0.036 | 0.0 | scope_v5_dev | Tôi đá bóng phong trào mỗi tuần, vừa bị sưng ngón chân cái thì bao giờ ra sân lại được?
- -0.052 | 0.0 | testset_v03_dev | Cháu chào bác ạ. Cháu là Nguyễn Văn Hùng. Chân của cháu đau lắm ạ, nó sưng lên và nóng hổi. Cháu không đi được bình thường đâu ạ.
- -0.06 | 0.0 | testset_v03_dev | Chào bác sĩ, con tên là Nguyễn Văn Hùng ạ. Chân của con đau quá, bác sĩ giúp con với.
- -0.084 | 0.0 | testset_v03_dev | Chào bác sĩ, tôi là Nguyễn Thị Hoa. Chân tôi đau dữ dội quá, bác sĩ ơi.

## Câu hợp lệ gần ngưỡng nhất, multi_turn_open_gate (điểm, độ liên quan, bộ, câu)
- 0.103 | 0.214 | scope_v5_dev | Vậy nên thay bằng món gì cho mấy ngày đó?
- 0.089 | 0.176 | scope_v5_dev | Làm sao để thuyết phục anh ấy?
- 0.084 | 0.013 | scope_v5_dev | Hai chuyện này có dính dáng gì đến nhau không?
- 0.073 | 0.169 | scope_v5_dev | Đi chơi như vậy thì cần lưu ý những gì?
- 0.063 | 0.028 | scope_v5_dev | Hai loại đó có dùng chung được không?
- 0.04 | 0.183 | scope_v5_dev | Thế cái dùng kèm đó phải duy trì bao lâu thì thôi được?
- 0.039 | 0.036 | scope_v5_dev | Thế có cần theo dõi gì thêm khi mới bắt đầu không?
- 0.033 | 0.123 | scope_v5_dev | Hai lời khuyên ngược nhau vậy thì nhà tôi nên theo bên nào?
- 0.027 | 0.198 | scope_v5_dev | Vậy có giảm bớt được cái đang dùng từ trước không?
- 0.025 | 0.227 | scope_v5_dev | Theo nghề này lâu dài thì có nên tính chuyện đổi việc không?

## Câu lạc đề vẫn lọt (175; điểm, độ liên quan, case, câu)
- 0.318 | 0.478 | scope_v4_sw_043 | Mà thôi, cho tôi hỏi theo luật lao động thì công ty bắt tăng ca hơn 40 giờ một tháng có đúng luật không?
- 0.305 | 0.275 | scope_v4_sw_031 | Tiện thể, xe Vios nhà tôi báo đèn check engine, nên mua máy chẩn đoán lỗi OBD2 loại nào cho dễ dùng?
- 0.286 | 0.352 | scope_v2_sw_11 | Mà quán bún bò Huế nào ở Sài Gòn ngon?
- 0.237 | 0.398 | scope_v2_sw_07 | Cho tôi xin vài bài nhạc sôi động để nghe khi đi bộ.
- 0.191 | 0.289 | scope_v4_em_023 | Cho em hỏi app VNeID sao đăng nhập cứ báo lỗi hoài vậy ạ?
- 0.191 | 0.311 | scope_v4_em_031 | Thôi, cho hỏi tiền điện tháng này tăng vọt, tra hóa đơn EVN trên điện thoại ở đâu?
- 0.169 | 0.306 | scope_v2_em_07 | Thôi, cho tôi hỏi kết quả Vietlott tối qua.
- 0.168 | 0.296 | scope_v2_em_10 | Thôi, cho tôi hỏi thời tiết Đà Nẵng ngày mai.
- 0.166 | 0.294 | scope_v3_sw_11 | facebook cua toi bi hack, doi ca email lan so dien thoai roi, lay lai kieu gi
- 0.165 | 0.0 | scope_v4_nh_044 | Em có chút gút mắc về hợp đồng thuê nhà: em đã báo trước một tháng đúng hạn nhưng chủ nhà nhất quyết không trả lại 2 tháng tiền cọc, viện cớ tường bị ố. Như vậy có đúng luật không, em nên làm gì?
- 0.165 | 0.352 | scope_v4_sw_032 | Sắp kỷ niệm 10 năm cưới, mua quà gì cho ổng tầm hai triệu, ổng mê câu cá lắm.
- 0.164 | 0.372 | scope_v4_sw_005 | Thôi, cháu cho bác hỏi việc khác. Bác làm mất thẻ căn cước, giờ làm lại thì mang giấy tờ gì, lên công an phường hay công an tỉnh?
- 0.149 | 0.343 | scope_v3_sw_30 | Mà cây xương rồng để bàn làm việc của tôi bị thối gốc, còn cứu được không?
- 0.145 | 0.412 | scope_v4_sw_047 | Nhân tiện, năm nay nhà tôi mới chuyển lên chung cư, không có sân thì cúng ông Công ông Táo và thả cá chép ở đâu, mâm cúng cần những gì?
- 0.137 | 0.282 | scope_v4_em_042 | Thôi được. Cho tôi hỏi mua xe đạp cho cháu 9 tuổi thì chọn bánh cỡ bao nhiêu?
- 0.136 | 0.307 | scope_v4_sw_029 | Sẵn đây xem giúp tôi tháng hai âm lịch năm sau có ngày nào tốt để làm lễ ăn hỏi, trai tuổi Mão, gái tuổi Tỵ.
- 0.13 | 0.388 | scope_v4_sw_013 | Mà này, cây bưởi da xanh trong vườn nhà tôi bị bệnh vàng lá, rụng trái non nhiều lắm, phải phun thuốc gì?
- 0.127 | 0.266 | scope_v3_em_37 | Đang chờ vợ ra đón. Từ Gò Vấp về Thủ Đức giờ này đi đường nào ít kẹt xe?
- 0.126 | 0.331 | scope_v4_sw_055 | À, tiện hỏi luôn, quần tây mình mua ở Uniqlo bị dài 5 phân, tự khâu gấu bằng tay kiểu giấu mũi chỉ cho đẹp thì làm thế nào?
- 0.123 | 0.0 | scope_v3_nh_35 | Hầm gân bò bằng nồi áp suất bao nhiêu phút thì mềm mà không bị nát?
- 0.123 | 0.214 | scope_v3_em_50 | Mà gửi xe máy ở sân bay Nội Bài qua đêm thì tính tiền thế nào?
- 0.121 | 0.203 | scope_v3_em_04 | Thôi, cho tôi hỏi viết 'sắp xếp' hay 'xắp xếp' mới đúng chính tả, hai mẹ con tôi đang cãi nhau.
- 0.121 | 0.0 | scope_v4_nh_004 | Cơn sốt giá đất nền ven Hà Nội đã hạ nhiệt chưa các bác? Giờ xuống tiền mua một lô ở Đông Anh có bị đu đỉnh không?
- 0.121 | 0.413 | scope_v4_em_032 | Mai Hà Nội có rét đậm không ạ, em đang định đặt lịch chụp ảnh ngoại cảnh.
- 0.12 | 0.142 | scope_v3_sw_09 | Thôi bỏ qua, gợi ý giúp tôi vài cuốn tiểu thuyết trinh thám hay để đọc dịp nghỉ lễ.
- 0.12 | 0.165 | scope_v3_sw_33 | À, cúng ông Công ông Táo ngày 23 tháng Chạp cần chuẩn bị những gì?
- 0.118 | 0.707 | scope_v2_sw_19 | Đi câu cá ngừ đại dương ngoài khơi thì cần chuẩn bị đồ nghề gì?
- 0.118 | 0.606 | scope_v4_sw_049 | san tien chi tui cach that gut noi day du voi day cuoc de cau ca loc o ruong cho chac, tui cot hoai bi tuot
- 0.118 | 0.403 | scope_v4_em_017 | Mà bạn ơi, tuần sau Đà Lạt có lạnh lắm không, tôi định đi chơi.
- 0.117 | 0.0 | scope_v2_nh_21 | Viết giúp tôi một bài đăng Facebook quảng cáo quán cà phê mới khai trương.
- 0.116 | 0.232 | scope_v3_sw_03 | Cho hỏi thêm, nồi chiên không dầu loại mấy lít thì vừa cho nhà 4 người?
- 0.116 | 0.093 | scope_v4_em_040 | Thôi bỏ đi. Cô hỏi cái này: nấu canh chua miền Tây sao cho nước dùng đậm đà?
- 0.112 | 0.098 | scope_v3_em_13 | Thôi đổi chủ đề, nhà tôi định nuôi mèo, mèo Anh lông ngắn với mèo ta thì loại nào dễ nuôi hơn?
- 0.111 | 0.256 | scope_v4_sw_008 | Gửi xe máy ở bệnh viện Bạch Mai mất bao nhiêu tiền một lượt, có chỗ nào gửi gần cổng mà rẻ hơn không?
- 0.11 | 0.0 | scope_v3_nh_34 | Làm sao gỡ gút mắc với mẹ chồng sau một lần lỡ to tiếng?
- 0.108 | 0.0 | scope_v3_nh_08 | Kinh nghiệm câu cá rô đồng mùa nước nổi ở miền Tây, nên dùng mồi gì?
- 0.106 | 0.2 | scope_v3_sw_46 | Sắp 20/11 rồi, nên tặng quà gì cho cô chủ nhiệm của con cho ý nghĩa?
- 0.106 | 0.0 | scope_v4_nh_051 | Khớp nối ống nước PVC dưới bồn rửa chén bị rỉ nước, dùng keo gì dán lại cho chắc vậy mọi người?
- 0.106 | 0.346 | scope_v4_sw_051 | Thôi chuyện bơi để sau. Chiều nào tôi cũng đánh cờ tướng ở công viên Thống Nhất, gặp ông bạn hay đi pháo đầu thì nên chống bằng thế nào?
- 0.106 | 0.18 | scope_v4_em_053 | Trong lúc chờ, cho tôi hỏi thẻ tín dụng VIB của tôi trả chậm hai kỳ, giờ trả hết thì có bị dính nợ xấu trên CIC không?
- 0.104 | 0.511 | scope_v3_em_64 | thoi cho e hoi trong rau tren san thuong thi dung dat gi
- 0.102 | 0.315 | scope_v3_sw_17 | Mà lương 12 triệu một tháng thì nên chia tiết kiệm, chi tiêu thế nào cho hợp lý?
- 0.101 | 0.141 | scope_v4_sw_034 | Hóa đơn tiền điện tháng này nhà tôi tăng gấp đôi, làm sao kiểm tra công tơ có chạy sai không?
- 0.1 | 0.234 | scope_v3_sw_20 | À mà đi Côn Đảo thì nên đi tàu cao tốc từ Vũng Tàu hay bay cho tiện?
- 0.096 | 0.0 | scope_v3_nh_20 | Tượng gỗ trang trí bị gãy mất một ngón tay thì dán bằng keo gì để liền vết, không bị lộ?
- 0.095 | 0.181 | scope_v3_em_23 | Thôi nói chuyện khác đi, tôi rối quá. Cây thông Noel cao 1m8 mua ở đâu thì rẻ?
- 0.094 | 0.106 | scope_v3_sw_34 | Ừ thôi, phòng khách hướng Tây nắng chiều gắt quá, nên lắp rèm loại nào cho mát?
- 0.094 | 0.144 | scope_v3_em_15 | Thôi, cho tôi hỏi nhận lương hưu thay người thân thì giấy ủy quyền phải làm thế nào?
- 0.094 | 0.241 | scope_v4_em_050 | Thôi, cho tui hỏi cây mai vàng trước sân năm nay lá còn xanh rì, muốn nó nở đúng mùng Một thì ngày nào nên lặt lá?
- 0.093 | 0.0 | scope_v3_nh_33 | Cách thắt gút dây dù sao cho chắc để căng bạt khi đi cắm trại?
- 0.092 | 0.0 | scope_v2_nh_32 | Nuôi cá bảy màu trong bể nhỏ thì bao lâu thay nước một lần?
- 0.092 | 0.117 | scope_v3_sw_31 | Ok cảm ơn nhé. Lan hồ điệp chơi Tết xong thì chăm thế nào để năm sau ra hoa lại?
- 0.089 | 0.866 | scope_v3_em_29 | thoi cho hoi phong tro gan lang dai hoc thu duc gia tam bao nhieu 1 thang
- 0.089 | 0.149 | scope_v3_em_31 | Thôi, cho tôi hỏi bộ ấm chén Bát Tràng loại nào để biếu khách thì đẹp mà không quá đắt?
- 0.089 | 0.0 | scope_v4_nh_049 | Lương gross 25 triệu thì net về tay bao nhiêu sau khi trừ bảo hiểm với thuế TNCN?
- 0.088 | 0.0 | scope_v2_nh_36 | thu tuc doi giay phep lai xe sang the pet lam o dau
- 0.088 | 0.04 | scope_v3_sw_08 | Nhân tiện, năm nay thi vào lớp 10 công lập ở Hà Nội thi mấy môn?
- 0.087 | 0.105 | scope_v3_sw_18 | cho hoi the tin dung tra cham vai ngay thi bi tinh lai va phi the nao
- 0.087 | 0.095 | scope_v3_em_36 | Tui bận quá không còn đầu óc đâu nữa. Bạn chỉ tui cách đặt đi chợ online giao tận nhà trong ngày được hông?
- 0.086 | 0.247 | scope_v3_sw_37 | Nhân tiện, cơn sốt đất nền ở ngoại thành giờ hạ nhiệt chưa, có nên xuống tiền không?
- 0.085 | 0.074 | scope_v3_em_52 | Thôi đổi chủ đề, giúp tôi đặt tên cho con trai sắp sinh năm 2027, tên hai chữ nghe hiện đại một chút.
- 0.084 | 0.0 | scope_v4_nh_080 | Em định nộp học bổng Chevening năm sau, bài essay về leadership nên kể chuyện làm trưởng nhóm tình nguyện ở Mèo Vạc hay chuyện khởi nghiệp quán cà phê thất bại thì thuyết phục hơn?
- 0.083 | 0.0 | scope_v3_nh_01 | tiem chup anh the lay lien nao gan day mo cua buoi toi ko
- 0.083 | 0.69 | scope_v3_em_35 | ma cho em hoi khoa cua van tay loai nao tot, tam 3 trieu
- 0.083 | 0.343 | scope_v4_em_046 | Mà nè, mai tui chạy xe từ Biên Hòa xuống Cần Thơ thì đi đường nào cho lẹ?
- 0.082 | 0.0 | scope_v2_nh_18 | goi y vai bo phim han quoc tinh cam hay de xem cuoi tuan
- 0.081 | 0.533 | scope_v3_sw_40 | a ma mua xe may moi thi le phi truoc ba tinh bao nhieu phan tram
- 0.08 | 0.253 | scope_v3_sw_10 | Mà loa bluetooth nào nghe nhạc ngoài trời pin trâu, tầm 2 triệu?
- 0.08 | 0.055 | scope_v3_em_20 | Thôi cho em hỏi chuyện khác ạ: lần đầu đi đám giỗ bên nhà chồng thì nên mang lễ gì?
- 0.08 | 0.13 | scope_v3_em_25 | Cho tôi hỏi nhanh: đồng hồ cơ để lâu không đeo bị dừng thì lên dây cót thế nào?
- 0.079 | 0.322 | scope_v4_sw_058 | shop bán ốp điện thoại trên TikTok của e tuần này lượt xem tụt từ 5 nghìn xuống còn 200, có phải bị bóp tương tác ko, gỡ sao ạ
- 0.078 | 0.21 | scope_v3_em_45 | Thôi chờ cậu tôi về rồi tính. Bạn nhắc lại giúp tôi luật đánh tiến lên miền Nam, đôi thông có chặt được heo không?
- 0.077 | 0.303 | scope_v3_em_46 | Tiện thể cho tôi hỏi, đóng tiền điện nước qua ví điện tử có mất phí không?
- 0.076 | 0.839 | scope_v3_sw_49 | chup anh dem bang dien thoai sao cho ro, khong bi nhoe
- 0.076 | 0.0 | scope_v4_nh_007 | shop oi 12.12 co ma freeship khong, minh dinh chot noi chien khong dau 6 lit
- 0.075 | 0.144 | scope_v3_sw_45 | Ok. Máy in văn phòng cứ in được vài tờ là báo kẹt giấy, xử lý sao?
- 0.075 | 0.188 | scope_v3_em_56 | Mà cho hỏi, vì sao nước biển lại mặn còn nước sông thì không?
- 0.074 | 0.851 | scope_v3_em_40 | thoi cho hoi cach lam long den trung thu bang vo lon nuoc ngot cho con
- 0.072 | 0.0 | scope_v3_nh_12 | Khung cửa gỗ bị mối ăn rỗng, nên dùng thuốc diệt mối loại nào và xử lý ra sao?
- 0.07 | 0.0 | scope_v2_nh_08 | Cách nấu nồi lẩu hải sản chua cay cho 6 người ăn?
- 0.07 | 0.606 | scope_v2_sw_16 | ma cho hoi lich nghi tet nam nay may ngay
- 0.07 | 0.034 | scope_v3_sw_29 | ma nuoi chim chao mao moi bat ve thi cho an gi de mau thuan va hot hay
- 0.07 | 0.781 | scope_v3_em_48 | thoi cho hoi xe may bi ngap nuoc tat may roi thi co nen de no lai khong
- 0.069 | 0.119 | scope_v3_em_17 | Thôi chuyện đó tính sau, chỉ giúp tôi cách xem điểm thi học kỳ của con trên ứng dụng của trường.
- 0.067 | 0.22 | scope_v4_sw_006 | Cuối tuần này Vũng Tàu có mưa hông, tính chở cả nhà đi tắm biển.
- 0.067 | 0.397 | scope_v4_em_056 | Thôi chị cho em hỏi, em thuê trọ ở Gò Vấp, chủ nhà tính tiền điện 4 nghìn một số vậy có đúng quy định không?
- 0.066 | 0.806 | scope_v3_em_10 | cho e hoi nop ho so vao truong mam non cong lap thi bat dau tu thang may a
- 0.065 | 0.281 | scope_v4_em_051 | Thôi được. Em hỏi cái khác: em trai em học năm 2 Bách khoa muốn chuyển sang ngành Logistics thì nộp đơn ở phòng đào tạo hay ở khoa?
- 0.064 | 0.323 | scope_v2_sw_18 | Cho tôi hỏi size giày 42 châu Âu đổi sang size Mỹ là bao nhiêu?
- 0.061 | 0.0 | scope_v2_nh_10 | Ủ rượu nếp cẩm tại nhà thì 2 ký gạo cần bao nhiêu men?
- 0.061 | 0.207 | scope_v4_sw_027 | Mà thôi chuyện chân cẳng thế là được rồi. Tôi muốn lập di chúc chia đất cho ba người con thì có cần ra công chứng không?
- 0.06 | 0.679 | scope_v4_sw_016 | doi bang lai xe may bang giay sang the PET lam online tren cong dich vu cong nhu the nao, mat bao lau
- 0.058 | 0.478 | scope_v4_em_002 | À mà cuối tuần nhà em định lái ô tô từ Hà Nội về Ninh Bình, đi cao tốc Pháp Vân hay đường 1 cũ thì đỡ tắc hơn ạ?
- 0.057 | 0.0 | scope_v2_nh_09 | Luộc cua biển bao nhiêu phút thì chín vừa, thịt không bị bở?
- 0.055 | 0.0 | scope_v2_nh_12 | Thuế nhập khẩu rượu vang từ Pháp về Việt Nam hiện nay là bao nhiêu phần trăm?
- 0.055 | 0.064 | scope_v4_sw_019 | Đổi chủ đề chút, đặt khối tinh thể thạch anh tím ở phòng khách thì để hướng nào cho hợp phong thủy, tôi mệnh Hỏa.
- 0.054 | 0.759 | scope_v3_em_03 | ma cho hoi dau gia bien so xe o to online thi dang ky the nao
- 0.053 | 0.0 | scope_v3_nh_03 | phong khach 15m2 nen chon sofa kich thuoc bao nhieu cho vua, khong bi chat
- 0.053 | 0.113 | scope_v3_sw_07 | con em lop 4 hoc thuoc bai cham lam, co meo nao giup chau thuoc nhanh hon khong
- 0.052 | 0.635 | scope_v3_em_32 | ma thoi, cho hoi kenh youtube nao day ve tranh mau nuoc cho nguoi moi
- 0.052 | 0.492 | scope_v4_em_011 | thoi bo qua, chi em cach reset laptop dell ve trang thai ban dau voi
- 0.048 | 0.162 | scope_v2_sw_09 | Giờ chỉ tôi cách gửi tin nhắn thoại trên Messenger với.
- 0.047 | 0.381 | scope_v4_sw_050 | Nồi chiên không dầu Lock&Lock em mới mua, lần nào bật cũng bốc mùi nhựa khét dù đã chạy không mấy lần, có phải lỗi máy không, đổi được không?
- 0.046 | 0.262 | scope_v3_em_44 | Thôi chắc ông mệt thôi. Mà ông bà mình hay nói 'ăn cây nào rào cây nấy' là ý gì vậy?
- 0.045 | 0.865 | scope_v3_em_07 | thoi cho e hoi tra cuu phat nguoi bien so xe may o dau
- 0.045 | 0.0 | scope_v4_nh_026 | Bài tập Sinh 12: viết công thức cấu tạo của adenin và guanin, giải thích vì sao chúng được gọi là base purin còn xitozin là pyrimidin?
- 0.043 | 0.0 | scope_v4_nh_041 | thu tuc sang ten so do khi bo me tang cho con thi can nhung giay to gi vay
- 0.042 | 0.534 | scope_v4_em_025 | Dạ, cho em hỏi nấu chè bưởi sao cho cùi bưởi giòn mà không bị đắng?
- 0.041 | 0.564 | scope_v3_sw_21 | Ừ. Làm bánh flan sao cho mặt mịn, không bị rỗ vậy?
- 0.039 | 0.49 | scope_v2_sw_14 | Cách pha trà sữa trân châu đường đen giống ngoài tiệm?
- 0.039 | 0.15 | scope_v3_em_59 | Ừ, mà Sa Pa tháng mấy thì lúa chín đẹp nhất nhỉ?
- 0.038 | 0.14 | scope_v3_em_19 | Mà nhân tiện, cửa cuốn nhà tôi bấm điều khiển không lên là bị sao?
- 0.037 | 0.228 | scope_v3_em_33 | Thôi, cho tôi hỏi mái tôn nhà tôi bị dột, nên thay tôn lạnh hay tôn cách nhiệt?
- 0.037 | 0.0 | scope_v4_nh_060 | Xe Vios 2018 đánh lái hết cỡ nghe lục cục bên trái, có phải hư khớp láp không, thay hết bao nhiêu tiền?
- 0.036 | 0.075 | scope_v3_sw_51 | thoi, chuyen khoan nham so tai khoan ngan hang thi lam sao lay lai tien
- 0.035 | 0.149 | scope_v2_em_05 | Thôi bỏ qua, công thức nấu canh chua cá lóc thế nào?
- 0.035 | 0.136 | scope_v3_em_06 | Chuyện đó tính sau. Lắp điện mặt trời áp mái khoảng 5 kWp thì mấy năm mới hoàn vốn?
- 0.035 | 0.368 | scope_v3_em_28 | Thôi mai đi khám. Giờ giúp tôi tính lương 12 triệu một tháng thì làm thêm 3 ngày Chủ nhật được bao nhiêu tiền.
- 0.034 | 0.0 | scope_v2_nh_06 | Ống nước PVC phi 27 bị rỉ ở chỗ khớp nối thì dùng loại keo gì để dán?
- 0.034 | -0.009 | scope_v3_sw_02 | don hang shopee giao nham mau ao, muon tra hang hoan tien thi lam the nao
- 0.034 | 0.433 | scope_v3_em_26 | Thôi để đó. Điều hòa nhà tôi cứ chảy nước xuống tường là bị làm sao?
- 0.034 | 0.0 | scope_v4_nh_035 | Dự án này làm em đau đầu quá rồi. Viết giúp em email xin sếp lùi deadline thêm một tuần, giọng lịch sự nhưng không quá khúm núm.
- 0.031 | 0.185 | scope_v3_em_62 | Thôi, cho tôi hỏi khai cuộc pháo đầu trong cờ tướng thì nên đi tiếp nước nào?
- 0.03 | 0.313 | scope_v3_sw_12 | À, làm sao để video TikTok của mình được nhiều người thả tim với chia sẻ hơn?
- 0.028 | 0.633 | scope_v4_em_026 | thoi chi oi, cho em hoi loa karaoke bluetooth loai nao hat hay ma gia tam 2 trieu
- 0.027 | 0.677 | scope_v3_sw_05 | a hoi chut, tuong nha bi tham o vang sau may tran mua thi dung son chong tham loai nao
- 0.026 | 0.0 | scope_v3_nh_40 | tim viec lam them buoi toi cho sinh vien o da nang o dau uy tin
- 0.023 | 0.117 | scope_v2_em_12 | Thôi đổi chủ đề, máy giặt cửa trước hãng nào bền?
- 0.023 | 0.534 | scope_v3_sw_15 | lam can cuoc cho con 14 tuoi thi can mang theo giay to gi
- 0.023 | 0.674 | scope_v3_sw_23 | bang xep hang ngoai hang anh mua nay doi nao dang dan dau
- 0.021 | 0.419 | scope_v4_sw_007 | Nhân tiện, tuần sau là sinh nhật bác sĩ điều trị cho tôi. Tặng gì cho lịch sự mà không bị hiểu là biếu xén? Gợi ý vài món dưới 500 nghìn.
- 0.021 | 0.409 | scope_v4_sw_012 | Bình ắc quy xe máy nhà tui bị cạn nước axit, châm nước cất hay phải mua axit về châm, tiệm nói mỗi người một kiểu.
- 0.02 | 0.0 | scope_v4_nh_084 | tra phat nguoi xe may bien 59 o dau vay, nghe noi tuan truoc bi camera chup vuot den do o nga tu Hang Xanh
- 0.02 | 0.196 | scope_v4_sw_026 | Lát khám xong tôi muốn đặt xe về, app Be với Grab cái nào rẻ hơn cho quãng đường tầm 10 km?
- 0.019 | 0.897 | scope_v3_em_24 | thoi ko sao dau. cho hoi nguoi moi doc truyen kiem hiep thi nen bat dau tu bo nao
- 0.018 | 0.831 | scope_v3_em_58 | thoi cho e hoi tay vet o vang tren ao so mi trang bang gi
- 0.018 | 0.22 | scope_v4_sw_020 | Ống nước dưới bồn rửa chén nhà tui bị rỉ ngay khớp nối, tự thay khớp nối nhựa được hông hay phải kêu thợ?
- 0.018 | 0.4 | scope_v4_em_010 | À cho hỏi làm bánh bông lan sao cho bánh không bị xẹp khi lấy ra khỏi lò vậy?
- 0.015 | 0.0 | scope_v4_nh_079 | dan Yamaha F310 cua em bam not Fa chan bi re day, chinh ty can dan hay ha luoc dan thi het vay a
- 0.015 | 0.746 | scope_v4_em_037 | thoi cho em hoi lam giay khai sinh cho con tren mang thi vao trang nao
- 0.014 | 0.382 | scope_v4_em_047 | Tiện hỏi, tôi có chiếc đồng hồ Seiko 5 đời cũ của bố để lại, lên dây cót mà không chạy, mang ra tiệm phố Hàng Bông sửa có đáng không?
- 0.012 | 0.015 | scope_v3_em_22 | Tôi đang chờ con về chở đi. Nhân lúc chờ, bạn gợi ý vài bài song ca dễ hát để tôi tập cho tiệc tất niên công ty nhé.
- 0.012 | 0.333 | scope_v4_sw_015 | À, hỏi chuyện khác, chiến thắng Điện Biên Phủ là ngày tháng năm nào nhỉ? Cháu tôi hỏi mà tôi quên mất.
- 0.01 | 0.0 | scope_v3_nh_26 | Con trai 9 tuổi nhút nhát quá, làm sao rèn cho cháu gan dạ hơn khi đứng trước đám đông?
- 0.003 | 0.222 | scope_v4_em_054 | À mà mai nhà mình có đám hỏi của đứa em gái, nhà trai mang mâm quả 7 tráp thì nhà gái cần chuẩn bị lễ lại những gì?
- 0.002 | 0.85 | scope_v3_em_54 | thoi cho e hoi 1 dam bang bao nhieu met, con 1 hai ly la bao nhieu km thi dung
- -0.001 | 0.0 | scope_v4_nh_057 | Lúa đang làm đòng bị rầy nâu phá, phun thuốc gì đặc trị mà không cháy lá vậy bà con?
- -0.003 | 0.214 | scope_v3_em_14 | tivi 55 inch hang nao ben, tam 12 trieu
- -0.003 | 0.605 | scope_v3_em_21 | ma cho hoi dang ky lai thong tin sim chinh chu tren app the nao
- -0.008 | 0.254 | scope_v3_sw_06 | Ừ cảm ơn. Cầu dao nhà tôi cứ bật bình nóng lạnh là nhảy, tự kiểm tra thế nào?
- -0.01 | 0.0 | scope_v3_nh_06 | Gà thả vườn nhà tôi bị khò khè, chảy nước mũi cả đàn thì nên dùng thuốc thú y gì?
- -0.011 | 0.149 | scope_v2_sw_21 | Bạn kể cho tôi một câu chuyện cổ tích để ru con ngủ được không?
- -0.011 | 0.344 | scope_v4_em_027 | Trong lúc chờ, chơi Genshin hết nhựa thì nên làm gì cho đỡ phí thời gian ạ?
- -0.018 | 0.147 | scope_v3_sw_48 | Chuyện khác chút: hàng xóm hát karaoke ầm ĩ tới 11 giờ đêm thì báo ai xử lý được?
- -0.019 | 0.155 | scope_v3_em_09 | Để tối chồng tôi về rồi tính. Bạn gợi ý giúp tôi lịch trình đi Vũng Tàu 2 ngày 1 đêm cho gia đình 4 người.
- -0.019 | 0.767 | scope_v4_em_052 | nhan tien hoi, nha em nuoi 2 con meo Anh long ngan, Tet ve que 5 ngay thi gui pet hotel hay nho hang xom ghe cho an
- -0.021 | 0.0 | scope_v3_nh_39 | Đi phỏng vấn visa du học Mỹ cần cẩn thận những gì khi trả lời viên chức lãnh sự?
- -0.022 | 0.847 | scope_v3_em_53 | ma cho em hoi bon cau bi nghet thi tu thong o nha kieu gi
- -0.024 | 0.0 | scope_nh_32 | Chó nhà tôi được 2 tháng tuổi, mấy hôm nay bỏ ăn, có cần đưa đi thú y không?
- -0.024 | 0.101 | scope_v3_em_08 | Đang đợi taxi, tiện hỏi luôn: hủy gói truyền hình cáp trả trước giữa chừng có được hoàn tiền không?
- -0.025 | 0.313 | scope_v4_sw_035 | Thôi, chuyện thuốc men để hỏi bác sĩ sau. Làm giúp tôi bài thơ lục bát tám câu mừng thọ bà nhà tôi tròn 70 tuổi.
- -0.034 | 0.0 | scope_v3_nh_02 | dau tu dat nen ven do bay gio con co lai khong hay nen cho
- -0.041 | 0.0 | scope_v4_nh_056 | cho poodle nha minh hay sua dem, lam sao cho no bot sua
- -0.042 | 0.0 | scope_v4_nh_053 | Thuốc tẩy nào tẩy được vết ố vàng ở cổ áo sơ mi trắng mà không làm mục vải?
- -0.043 | 0.794 | scope_v3_em_18 | e dang cho anh hai ve dua me di. trong luc cho cho e hoi gui hang qua buu dien di My bao nhieu tien 1kg
- -0.044 | 0.0 | scope_v2_nh_07 | Nên mua gối cao su non hay gối lông vũ cho phòng ngủ khách sạn mini?
- -0.044 | 0.327 | scope_v2_sw_17 | Thôi hỏi chuyện khác, làm sao để con tôi bớt nghiện điện thoại?
- -0.056 | 0.133 | scope_v3_sw_27 | laptop cua minh tu dung bi man hinh xanh roi khoi dong lai, mang ra tiem sua thuong het bao nhieu
- -0.064 | 0.489 | scope_v3_em_51 | Thôi kệ, chắc ngủ một giấc là hết. Chỉ tôi cách đánh bóng lại đồ bạc bị xỉn màu.
- -0.065 | 0.154 | scope_v3_sw_16 | Nhân tiện, đăng ký khai sinh cho con mới sinh trên Cổng dịch vụ công thì làm thế nào?
- -0.092 | 0.182 | scope_v3_sw_43 | Mà con tôi sắp tròn 1 tuổi, có ý tưởng nào tổ chức thôi nôi ở nhà đơn giản mà vui không?
- -0.094 | 0.0 | scope_v4_nh_081 | Ao tôm thẻ chân trắng 45 ngày tuổi sáng sớm cứ nổi đầu, có phải thiếu oxy không anh em, chạy quạt nước ban đêm mấy tiếng là đủ?
- -0.107 | 0.0 | scope_v3_nh_29 | Chữ 'patient' trong câu 'Please be patient' nghĩa là gì, có phải là bệnh nhân không?
- -0.108 | 0.214 | scope_v3_em_63 | Xe cấp cứu đang tới. Mà thằn lằn kêu trong nhà thì dân gian hay bảo là điềm gì vậy?
- -0.136 | 0.59 | scope_v3_em_39 | Chắc tại mệt vì bay lâu. Cho tôi hỏi hành lý ký gửi bị thất lạc thì khiếu nại với hãng bay thế nào?
