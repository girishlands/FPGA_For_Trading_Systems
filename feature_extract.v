// feature_extract.v - causal feature extractor. Uses ONLY state latched up to `decide`.
// NOTE: feature set/order is a representative 8-feature vector. Align ORDER and SCALE with
//       FEATURE_SPECS in lob_fpga_sim/features/extract.py before cosim.
//   f0 spread (ticks<<SCALE)        f4 ask depth top-K (lots)
//   f1 top-of-book imbalance <<SCALE f5 signed trade volume, last TRADE_K trades (lots)
//   f2 top-K depth imbalance <<SCALE f6 mid change since previous decision (half-ticks)
//   f3 bid depth top-K (lots)        f7 best bid qty - best ask qty (lots)
module feature_extract #(
    parameter PX_W    = 32,
    parameter QTY_W   = 32,
    parameter SUM_W   = QTY_W + 4,
    parameter SCALE   = 8,
    parameter TRADE_K = 16,
    parameter N_FEAT  = 8
) (
    input  wire                 clk,
    input  wire                 rst,
    // book view
    input  wire                 book_ok,
    input  wire [PX_W-1:0]      bid_px, ask_px,
    input  wire [QTY_W-1:0]     bid_qty, ask_qty,
    input  wire [SUM_W-1:0]     bid_sum_k, ask_sum_k,
    // trades
    input  wire                 trd_valid,
    input  wire [QTY_W-1:0]     trd_qty,
    input  wire                 trd_is_buyer_maker,   // 1 => aggressor is seller => negative volume
    // decision trigger
    input  wire                 decide,
    output reg  [N_FEAT*32-1:0] feat_flat,
    output reg                  feat_valid
);
    localparam TW = 40;
    localparam S_IDLE = 3'd0, S_ST0 = 3'd1, S_D0 = 3'd2, S_ST1 = 3'd3, S_D1 = 3'd4, S_OUT = 3'd5;

    function signed [31:0] sat32;
        input signed [47:0] x;
        begin
            if      (x >  48'sd2147483647)  sat32 = 32'sh7fffffff;
            else if (x < -48'sd2147483648)  sat32 = 32'sh80000000;
            else                            sat32 = x[31:0];
        end
    endfunction

    // ---- trade window (ring buffer of signed volumes) ----
    reg signed [TW-1:0] ring [0:TRADE_K-1];
    reg [7:0]           ptr;
    reg signed [TW-1:0] tsum;
    wire signed [TW-1:0] tq   = {{(TW-QTY_W){1'b0}}, trd_qty};
    wire signed [TW-1:0] newv = trd_is_buyer_maker ? -tq : tq;
    integer r;
    always @(posedge clk) begin
        if (rst) begin
            ptr <= 0; tsum <= 0;
            for (r = 0; r < TRADE_K; r = r + 1) ring[r] <= 0;
        end else if (trd_valid) begin
            tsum     <= tsum + newv - ring[ptr];
            ring[ptr] <= newv;
            ptr      <= (ptr == TRADE_K-1) ? 8'd0 : ptr + 1'b1;
        end
    end

    // ---- latched decision snapshot ----
    reg [QTY_W-1:0] l_bq, l_aq;
    reg [SUM_W-1:0] l_bs, l_as;
    reg [PX_W-1:0]  l_spread;
    reg signed [PX_W+1:0] l_dmid;
    reg signed [TW-1:0]   l_tsum;
    reg [PX_W:0]    prev_mid2;
    reg             has_prev;

    wire [PX_W:0] mid2 = bid_px + ask_px;
    wire signed [PX_W+1:0] dmid_w = $signed({1'b0, mid2}) - $signed({1'b0, prev_mid2});

    // imbalance operands from latched values
    wire signed [QTY_W:0] qd  = $signed({1'b0, l_bq}) - $signed({1'b0, l_aq});
    wire [QTY_W:0]        qa  = qd[QTY_W] ? -qd : qd;
    wire signed [SUM_W:0] sd  = $signed({1'b0, l_bs}) - $signed({1'b0, l_as});
    wire [SUM_W:0]        sa  = sd[SUM_W] ? -sd : sd;
    wire [47:0] num1 = {{(47-QTY_W){1'b0}}, qa} << SCALE;
    wire [47:0] num2 = {{(47-SUM_W){1'b0}}, sa} << SCALE;
    wire [47:0] den1 = {{(48-QTY_W){1'b0}}, l_bq} + {{(48-QTY_W){1'b0}}, l_aq};
    wire [47:0] den2 = {{(48-SUM_W){1'b0}}, l_bs} + {{(48-SUM_W){1'b0}}, l_as};
    wire        neg1 = qd[QTY_W];
    wire        neg2 = sd[SUM_W];

    reg  [2:0]  state;
    reg         div_start;
    reg  [47:0] div_num, div_den;
    wire        div_busy, div_done;
    wire [47:0] div_quo;
    div_seq #(.W(48)) u_div (.clk(clk), .rst(rst), .start(div_start), .num(div_num), .den(div_den),
                             .busy(div_busy), .done(div_done), .quo(div_quo));

    reg signed [31:0] imb1, imb2;

    always @(posedge clk) begin
        feat_valid <= 1'b0;
        div_start  <= 1'b0;
        if (rst) begin
            state <= S_IDLE; has_prev <= 1'b0; prev_mid2 <= 0;
        end else begin
            case (state)
            S_IDLE: if (decide && book_ok) begin
                l_bq <= bid_qty; l_aq <= ask_qty; l_bs <= bid_sum_k; l_as <= ask_sum_k;
                l_spread <= ask_px - bid_px;
                l_dmid   <= has_prev ? dmid_w : {(PX_W+2){1'b0}};
                l_tsum   <= tsum;
                prev_mid2 <= mid2; has_prev <= 1'b1;
                state <= S_ST0;
            end
            S_ST0: begin
                div_num <= num1; div_den <= (den1 == 0) ? 48'd1 : den1;
                div_start <= 1'b1; state <= S_D0;
            end
            S_D0: if (div_done) begin
                imb1 <= neg1 ? -$signed(div_quo[31:0]) : $signed(div_quo[31:0]);
                state <= S_ST1;
            end
            S_ST1: begin
                div_num <= num2; div_den <= (den2 == 0) ? 48'd1 : den2;
                div_start <= 1'b1; state <= S_D1;
            end
            S_D1: if (div_done) begin
                imb2 <= neg2 ? -$signed(div_quo[31:0]) : $signed(div_quo[31:0]);
                state <= S_OUT;
            end
            S_OUT: begin
                feat_flat[0*32 +: 32] <= sat32($signed({16'b0, l_spread}) <<< SCALE);
                feat_flat[1*32 +: 32] <= imb1;
                feat_flat[2*32 +: 32] <= imb2;
                feat_flat[3*32 +: 32] <= sat32($signed({{(48-SUM_W){1'b0}}, l_bs}));
                feat_flat[4*32 +: 32] <= sat32($signed({{(48-SUM_W){1'b0}}, l_as}));
                feat_flat[5*32 +: 32] <= sat32({{(48-TW){l_tsum[TW-1]}}, l_tsum});
                feat_flat[6*32 +: 32] <= sat32({{(48-PX_W-2){l_dmid[PX_W+1]}}, l_dmid});
                feat_flat[7*32 +: 32] <= sat32({{(48-QTY_W-1){qd[QTY_W]}}, qd});
                feat_valid <= 1'b1;
                state <= S_IDLE;
            end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule
