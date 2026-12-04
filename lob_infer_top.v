// lob_infer_top.v - feed gate -> L2 book -> features -> INT MLP -> risk -> order.
// Feed protocol: pulse snap_start (clears book, arms seq gate), then stream snapshot levels with
// lvl_is_snap=1 (bypass gate); afterwards stream diffs with lvl_is_snap=0 (sequence-gated).
// Cls convention: 2=BUY, 1=HOLD, 0=SELL.
module lob_infer_top #(
    parameter N = 20, PX_W = 32, QTY_W = 32, DEPTH_K = 5, ID_W = 64,
    parameter ORDER_QTY_LOTS = 100,
    parameter MEM_H1 = 32, MEM_H2 = 16
) (
    input  wire              clk,
    input  wire              rst,
    input  wire              snap_start,
    input  wire [ID_W-1:0]   snap_id,
    input  wire              lvl_valid,
    input  wire              lvl_is_snap,
    input  wire              lvl_side,           // 0 bid, 1 ask
    input  wire [PX_W-1:0]   lvl_px,
    input  wire [QTY_W-1:0]  lvl_qty,
    input  wire [ID_W-1:0]   lvl_first_id, lvl_final_id,
    input  wire              trd_valid,
    input  wire [QTY_W-1:0]  trd_qty,
    input  wire              trd_is_buyer_maker,
    input  wire              decide,
    // risk inputs (position/PnL come from an external fill tracker)
    input  wire signed [31:0] position_lots,
    input  wire              equity_valid,
    input  wire signed [47:0] equity,
    input  wire [31:0]       max_position_lots, fat_finger_max_lots,
    input  wire [47:0]       max_drawdown,
    input  wire [15:0]       margin_threshold,
    // order output
    output reg               order_valid,
    output reg               order_buy,
    output reg  [QTY_W-1:0]  order_qty,
    // status
    output wire              kill_switch,
    output wire [1:0]        seq_state,
    output wire              book_degraded,
    output wire [15:0]       gap_count,
    output wire [15:0]       mlp_overflows
);
    localparam SUM_W = QTY_W + 4;

    wire diff_pass, halt;
    seq_gate #(.ID_W(ID_W)) u_seq (
        .clk(clk), .rst(rst), .snap_start(snap_start), .snap_id(snap_id),
        .diff_valid(lvl_valid & ~lvl_is_snap), .first_id(lvl_first_id), .final_id(lvl_final_id),
        .diff_pass(diff_pass), .state(seq_state), .halt_signals(halt), .gap_count(gap_count));

    wire upd_valid = lvl_valid & (lvl_is_snap | diff_pass);

    wire [PX_W-1:0]  bid_px, ask_px;
    wire [QTY_W-1:0] bid_qty, ask_qty;
    wire [SUM_W-1:0] bid_sum, ask_sum;
    wire book_ok;
    wire [15:0] bdr, adr;
    hw_book #(.N(N),.PX_W(PX_W),.QTY_W(QTY_W),.DEPTH_K(DEPTH_K)) u_book (
        .clk(clk), .rst(rst), .clear(snap_start),
        .upd_valid(upd_valid), .upd_side(lvl_side), .upd_px(lvl_px), .upd_qty(lvl_qty),
        .bid_px(bid_px), .ask_px(ask_px), .bid_qty(bid_qty), .ask_qty(ask_qty),
        .bid_sum_k(bid_sum), .ask_sum_k(ask_sum), .book_ok(book_ok), .degraded(book_degraded),
        .bid_drops(bdr), .ask_drops(adr));

    wire [8*32-1:0] feat_flat;
    wire feat_valid;
    feature_extract #(.PX_W(PX_W),.QTY_W(QTY_W)) u_feat (
        .clk(clk), .rst(rst), .book_ok(book_ok & ~halt),
        .bid_px(bid_px), .ask_px(ask_px), .bid_qty(bid_qty), .ask_qty(ask_qty),
        .bid_sum_k(bid_sum), .ask_sum_k(ask_sum),
        .trd_valid(trd_valid), .trd_qty(trd_qty), .trd_is_buyer_maker(trd_is_buyer_maker),
        .decide(decide), .feat_flat(feat_flat), .feat_valid(feat_valid));

    wire mlp_valid;
    wire [1:0] cls;
    wire signed [16:0] margin;
    mlp_top #(.N_FEAT(8),.H1(MEM_H1),.H2(MEM_H2),.N_CLS(3)) u_mlp (
        .clk(clk), .rst(rst), .in_valid(feat_valid), .feat_flat(feat_flat),
        .out_valid(mlp_valid), .cls(cls), .margin(margin), .overflow_total(mlp_overflows));

    wire approve;
    wire book_valid = (seq_state == 2'd1) & book_ok;
    risk_manager u_risk (
        .clk(clk), .rst(rst),
        .max_position_lots(max_position_lots), .fat_finger_max_lots(fat_finger_max_lots),
        .max_drawdown(max_drawdown),
        .position_lots(position_lots), .side_buy(cls == 2'd2), .qty_lots(ORDER_QTY_LOTS),
        .book_valid(book_valid), .book_degraded(book_degraded), .approve(approve),
        .equity_valid(equity_valid), .equity(equity), .kill_switch(kill_switch));

    wire signed [16:0] thr = {1'b0, margin_threshold};
    always @(posedge clk) begin
        order_valid <= 1'b0;
        if (!rst && mlp_valid && cls != 2'd1 && margin >= thr && approve) begin
            order_valid <= 1'b1;
            order_buy   <= (cls == 2'd2);
            order_qty   <= ORDER_QTY_LOTS;
        end
    end
endmodule
