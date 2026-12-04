// hw_book.v - Register-based top-N L2 order book (BOOK_LEVEL_SET semantics).
// One level update per clock. Sorted, contiguous-valid-prefix per side.
// Out-of-depth policy: drop_and_count (BRAM spill/promote is NOT implemented here).
module side_book #(
    parameter N       = 20,
    parameter PX_W    = 32,
    parameter QTY_W   = 32,
    parameter IS_BID  = 1,
    parameter DEPTH_K = 5,
    parameter SUM_W   = QTY_W + 4
) (
    input  wire              clk,
    input  wire              rst,        // synchronous clear
    input  wire              upd_valid,
    input  wire [PX_W-1:0]   upd_px,
    input  wire [QTY_W-1:0]  upd_qty,    // 0 = delete level
    output wire [PX_W-1:0]   best_px,
    output wire [QTY_W-1:0]  best_qty,
    output wire              best_v,
    output wire [SUM_W-1:0]  sum_k,
    output reg  [15:0]       drops,
    output reg               degraded
);
    reg [N*PX_W-1:0]  px_q,  n_px;
    reg [N*QTY_W-1:0] qty_q, n_qty;
    reg [N-1:0]       v_q,   n_v;
    reg               had_drop;
    reg               drop_ev, del_ev;
    integer i, m, p, k;
    reg [SUM_W-1:0] s;

    function better;               // is a strictly closer to touch than b?
        input [PX_W-1:0] a, b;
        begin better = IS_BID ? (a > b) : (a < b); end
    endfunction

    always @* begin
        n_px = px_q; n_qty = qty_q; n_v = v_q;
        drop_ev = 1'b0; del_ev = 1'b0;
        m = -1; p = N;
        for (i = 0; i < N; i = i + 1) begin
            if (m < 0 && v_q[i] && px_q[i*PX_W +: PX_W] == upd_px) m = i;
            if (p == N && (!v_q[i] || better(upd_px, px_q[i*PX_W +: PX_W]))) p = i;
        end
        if (upd_valid) begin
            if (m >= 0) begin
                if (upd_qty == 0) begin                       // delete + shift up
                    del_ev = 1'b1;
                    for (i = 0; i < N-1; i = i + 1)
                        if (i >= m) begin
                            n_px [i*PX_W  +: PX_W ] = px_q [(i+1)*PX_W  +: PX_W ];
                            n_qty[i*QTY_W +: QTY_W] = qty_q[(i+1)*QTY_W +: QTY_W];
                            n_v[i] = v_q[i+1];
                        end
                    n_px [(N-1)*PX_W  +: PX_W ] = {PX_W{1'b0}};
                    n_qty[(N-1)*QTY_W +: QTY_W] = {QTY_W{1'b0}};
                    n_v[N-1] = 1'b0;
                end else begin
                    n_qty[m*QTY_W +: QTY_W] = upd_qty;        // modify
                end
            end else if (upd_qty != 0) begin                  // insert
                if (p < N) begin
                    if (v_q[N-1]) drop_ev = 1'b1;             // worst level pushed out
                    for (i = N-1; i > 0; i = i - 1)
                        if (i > p) begin
                            n_px [i*PX_W  +: PX_W ] = px_q [(i-1)*PX_W  +: PX_W ];
                            n_qty[i*QTY_W +: QTY_W] = qty_q[(i-1)*QTY_W +: QTY_W];
                            n_v[i] = v_q[i-1];
                        end
                    n_px [p*PX_W  +: PX_W ] = upd_px;
                    n_qty[p*QTY_W +: QTY_W] = upd_qty;
                    n_v[p] = 1'b1;
                end else begin
                    drop_ev = 1'b1;                           // worse than all N levels
                end
            end
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            px_q <= 0; qty_q <= 0; v_q <= 0;
            drops <= 0; had_drop <= 1'b0; degraded <= 1'b0;
        end else begin
            px_q <= n_px; qty_q <= n_qty; v_q <= n_v;
            if (drop_ev) begin drops <= drops + 1'b1; had_drop <= 1'b1; end
            if (del_ev && had_drop) degraded <= 1'b1;         // hidden depth may be missing
        end
    end

    always @* begin
        s = 0;
        for (k = 0; k < DEPTH_K; k = k + 1)
            if (v_q[k]) s = s + qty_q[k*QTY_W +: QTY_W];
    end
    assign sum_k    = s;
    assign best_px  = px_q[PX_W-1:0];
    assign best_qty = qty_q[QTY_W-1:0];
    assign best_v   = v_q[0];
endmodule

module hw_book #(
    parameter N       = 20,
    parameter PX_W    = 32,
    parameter QTY_W   = 32,
    parameter DEPTH_K = 5,
    parameter SUM_W   = QTY_W + 4
) (
    input  wire              clk,
    input  wire              rst,
    input  wire              clear,       // snapshot start: wipe book
    input  wire              upd_valid,
    input  wire              upd_side,    // 0 = bid, 1 = ask
    input  wire [PX_W-1:0]   upd_px,
    input  wire [QTY_W-1:0]  upd_qty,
    output wire [PX_W-1:0]   bid_px,  ask_px,
    output wire [QTY_W-1:0]  bid_qty, ask_qty,
    output wire [SUM_W-1:0]  bid_sum_k, ask_sum_k,
    output wire              book_ok,     // both sides populated and uncrossed
    output wire              degraded,
    output wire [15:0]       bid_drops, ask_drops
);
    wire bv, av, bdeg, adeg;

    side_book #(.N(N),.PX_W(PX_W),.QTY_W(QTY_W),.IS_BID(1),.DEPTH_K(DEPTH_K)) u_bid (
        .clk(clk), .rst(rst | clear),
        .upd_valid(upd_valid & ~upd_side), .upd_px(upd_px), .upd_qty(upd_qty),
        .best_px(bid_px), .best_qty(bid_qty), .best_v(bv), .sum_k(bid_sum_k),
        .drops(bid_drops), .degraded(bdeg));

    side_book #(.N(N),.PX_W(PX_W),.QTY_W(QTY_W),.IS_BID(0),.DEPTH_K(DEPTH_K)) u_ask (
        .clk(clk), .rst(rst | clear),
        .upd_valid(upd_valid & upd_side), .upd_px(upd_px), .upd_qty(upd_qty),
        .best_px(ask_px), .best_qty(ask_qty), .best_v(av), .sum_k(ask_sum_k),
        .drops(ask_drops), .degraded(adeg));

    assign book_ok  = bv & av & (ask_px > bid_px);
    assign degraded = bdeg | adeg;
endmodule
