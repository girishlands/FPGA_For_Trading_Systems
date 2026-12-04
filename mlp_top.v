// mlp_top.v - 3-layer integer MLP (N_FEAT -> H1 -> H2 -> N_CLS) + argmax/margin.
// cls: index of max logit (2=BUY, 1=HOLD, 0=SELL in the backtest convention). margin = top1 - top2 logit
// (hardware proxy for the softmax confidence threshold).
module mlp_top #(
    parameter N_FEAT   = 8,
    parameter H1       = 32,
    parameter H2       = 16,
    parameter N_CLS    = 3,
    parameter W_BITS   = 8,
    parameter A_BITS   = 16,
    parameter ACC_BITS = 32,
    parameter IN_SHIFT = 0,      // arithmetic right shift of 32b features before INT16 clip
    parameter L0_SHIFT = 8,
    parameter L1_SHIFT = 8,
    parameter L2_SHIFT = 8,
    parameter L0_W = "layer_0_weight.mem", parameter L0_B = "layer_0_bias.mem",
    parameter L1_W = "layer_1_weight.mem", parameter L1_B = "layer_1_bias.mem",
    parameter L2_W = "layer_2_weight.mem", parameter L2_B = "layer_2_bias.mem"
) (
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 in_valid,
    input  wire [N_FEAT*32-1:0] feat_flat,
    output reg                  out_valid,
    output reg  [1:0]           cls,
    output reg  signed [A_BITS:0] margin,
    output wire [15:0]          overflow_total
);
    localparam signed [31:0] AMAX = (1 <<< (A_BITS-1)) - 1;
    localparam signed [31:0] AMIN = -(1 <<< (A_BITS-1));

    wire [N_FEAT*A_BITS-1:0] x0;
    genvar g;
    generate for (g = 0; g < N_FEAT; g = g + 1) begin : g_in
        wire signed [31:0] f  = feat_flat[g*32 +: 32];
        wire signed [31:0] fs = f >>> IN_SHIFT;
        assign x0[g*A_BITS +: A_BITS] = (fs > AMAX) ? AMAX[A_BITS-1:0] :
                                        (fs < AMIN) ? AMIN[A_BITS-1:0] : fs[A_BITS-1:0];
    end endgenerate

    reg  running;
    wire start0 = in_valid && !running;
    wire done0, done1, done2, b0, b1, b2;
    wire [H1*A_BITS-1:0]    y0;
    wire [H2*A_BITS-1:0]    y1;
    wire [N_CLS*A_BITS-1:0] y2;
    wire [15:0] ov0, ov1, ov2;
    assign overflow_total = ov0 + ov1 + ov2;

    dense_layer #(.IN(N_FEAT),.OUT(H1),.W_BITS(W_BITS),.A_BITS(A_BITS),.ACC_BITS(ACC_BITS),
                  .SHIFT(L0_SHIFT),.RELU(1),.WFILE(L0_W),.BFILE(L0_B)) u_l0 (
        .clk(clk),.rst(rst),.start(start0),.x_flat(x0),.busy(b0),.done(done0),.y_flat(y0),.overflow_cnt(ov0));
    dense_layer #(.IN(H1),.OUT(H2),.W_BITS(W_BITS),.A_BITS(A_BITS),.ACC_BITS(ACC_BITS),
                  .SHIFT(L1_SHIFT),.RELU(1),.WFILE(L1_W),.BFILE(L1_B)) u_l1 (
        .clk(clk),.rst(rst),.start(done0),.x_flat(y0),.busy(b1),.done(done1),.y_flat(y1),.overflow_cnt(ov1));
    dense_layer #(.IN(H2),.OUT(N_CLS),.W_BITS(W_BITS),.A_BITS(A_BITS),.ACC_BITS(ACC_BITS),
                  .SHIFT(L2_SHIFT),.RELU(0),.WFILE(L2_W),.BFILE(L2_B)) u_l2 (
        .clk(clk),.rst(rst),.start(done1),.x_flat(y1),.busy(b2),.done(done2),.y_flat(y2),.overflow_cnt(ov2));

    integer c;
    reg signed [A_BITS-1:0] v, t1, t2;
    reg [1:0] bi;
    always @(posedge clk) begin
        out_valid <= 1'b0;
        if (rst) begin
            running <= 1'b0;
        end else begin
            if (start0) running <= 1'b1;
            if (done2) begin
                running <= 1'b0;
                t1 = {1'b1, {(A_BITS-1){1'b0}}}; t2 = t1; bi = 0;
                for (c = 0; c < N_CLS; c = c + 1) begin
                    v = y2[c*A_BITS +: A_BITS];
                    if (v > t1) begin t2 = t1; t1 = v; bi = c; end
                    else if (v > t2) t2 = v;
                end
                cls <= bi;
                margin <= $signed({t1[A_BITS-1], t1}) - $signed({t2[A_BITS-1], t2});
                out_valid <= 1'b1;
            end
        end
    end
endmodule
