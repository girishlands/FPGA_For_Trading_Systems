// dense_layer.v - sequential 1-MAC integer dense layer (INT8 weights, INT16 acts, INT32 acc).
// Arithmetic: acc = bias + sum(x*w) with per-step saturation to ACC_BITS;
//             y = sat_A( (acc + 2^(SHIFT-1)) >>> SHIFT ), optional ReLU. (round-to-nearest, saturate)
// Latency = OUT*(IN+1) cycles. Weights: row-major [o*IN+i], hex, two's complement.
module dense_layer #(
    parameter IN       = 8,
    parameter OUT      = 32,
    parameter W_BITS   = 8,
    parameter A_BITS   = 16,
    parameter ACC_BITS = 32,
    parameter SHIFT    = 8,
    parameter RELU     = 1,
    parameter WFILE    = "w.mem",
    parameter BFILE    = "b.mem"
) (
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 start,
    input  wire [IN*A_BITS-1:0] x_flat,
    output reg                  busy,
    output reg                  done,
    output reg  [OUT*A_BITS-1:0] y_flat,
    output reg  [15:0]          overflow_cnt
);
    reg signed [W_BITS-1:0]   wmem [0:IN*OUT-1];
    reg signed [ACC_BITS-1:0] bmem [0:OUT-1];
    initial begin
        $readmemh(WFILE, wmem);
        $readmemh(BFILE, bmem);
    end

    localparam signed [ACC_BITS:0] ACC_MAX = (1 <<< (ACC_BITS-1)) - 1;
    localparam signed [ACC_BITS:0] ACC_MIN = -(1 <<< (ACC_BITS-1));
    localparam signed [ACC_BITS:0] A_MAX   = (1 <<< (A_BITS-1)) - 1;
    localparam signed [ACC_BITS:0] A_MIN   = -(1 <<< (A_BITS-1));
    localparam signed [ACC_BITS:0] RND     = (SHIFT > 0) ? (1 <<< (SHIFT-1)) : 0;

    localparam S_IDLE = 2'd0, S_MAC = 2'd1, S_REQ = 2'd2;
    reg [1:0]  st;
    reg [IN*A_BITS-1:0] xr;
    reg [15:0] i, o;
    reg signed [ACC_BITS-1:0] acc;

    wire signed [A_BITS-1:0] xi = xr[i*A_BITS +: A_BITS];
    wire signed [W_BITS-1:0] wi = wmem[o*IN + i];
    wire signed [A_BITS+W_BITS-1:0] prod = xi * wi;
    wire signed [ACC_BITS:0] sum  = acc + prod;
    wire acc_ovf = (sum > ACC_MAX) || (sum < ACC_MIN);
    wire signed [ACC_BITS-1:0] sum_sat = (sum > ACC_MAX) ? ACC_MAX[ACC_BITS-1:0] :
                                         (sum < ACC_MIN) ? ACC_MIN[ACC_BITS-1:0] : sum[ACC_BITS-1:0];

    wire signed [ACC_BITS:0] racc = acc + RND;
    wire signed [ACC_BITS:0] shd  = racc >>> SHIFT;
    wire signed [ACC_BITS:0] rl   = (RELU != 0 && shd < 0) ? {(ACC_BITS+1){1'b0}} : shd;
    wire out_ovf = (rl > A_MAX) || (rl < A_MIN);
    wire signed [A_BITS-1:0] q = (rl > A_MAX) ? A_MAX[A_BITS-1:0] :
                                 (rl < A_MIN) ? A_MIN[A_BITS-1:0] : rl[A_BITS-1:0];

    always @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            st <= S_IDLE; busy <= 1'b0; overflow_cnt <= 0;
        end else begin
            case (st)
            S_IDLE: if (start) begin
                xr <= x_flat; i <= 0; o <= 0; acc <= bmem[0];
                busy <= 1'b1; st <= S_MAC;
            end
            S_MAC: begin
                acc <= sum_sat;
                if (acc_ovf) overflow_cnt <= overflow_cnt + 1'b1;
                if (i == IN-1) st <= S_REQ; else i <= i + 1'b1;
            end
            S_REQ: begin
                y_flat[o*A_BITS +: A_BITS] <= q;
                if (out_ovf) overflow_cnt <= overflow_cnt + 1'b1;
                if (o == OUT-1) begin
                    done <= 1'b1; busy <= 1'b0; st <= S_IDLE;
                end else begin
                    o <= o + 1'b1; i <= 0; acc <= bmem[o+1]; st <= S_MAC;
                end
            end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule
