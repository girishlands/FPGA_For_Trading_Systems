// risk_manager.v - pre-trade checks + drawdown kill switch (mirrors test_risk_limits_and_kill_switch)
module risk_manager #(
    parameter POS_W = 32,
    parameter EQ_W  = 48
) (
    input  wire                     clk,
    input  wire                     rst,
    input  wire [POS_W-1:0]         max_position_lots,
    input  wire [POS_W-1:0]         fat_finger_max_lots,
    input  wire [EQ_W-1:0]          max_drawdown,       // same fixed-point unit as equity
    // order check (combinational)
    input  wire signed [POS_W-1:0]  position_lots,
    input  wire                     side_buy,
    input  wire [POS_W-1:0]         qty_lots,
    input  wire                     book_valid,
    input  wire                     book_degraded,
    output wire                     approve,
    // equity / PnL tracking
    input  wire                     equity_valid,
    input  wire signed [EQ_W-1:0]   equity,
    output reg                      kill_switch
);
    wire signed [POS_W:0] pos_x = position_lots;
    wire signed [POS_W:0] q_x   = {1'b0, qty_lots};
    wire signed [POS_W:0] new_pos = side_buy ? (pos_x + q_x) : (pos_x - q_x);
    wire signed [POS_W:0] abs_new = new_pos[POS_W] ? -new_pos : new_pos;
    wire signed [POS_W:0] maxp    = {1'b0, max_position_lots};

    assign approve = book_valid && !book_degraded && !kill_switch &&
                     (qty_lots <= fat_finger_max_lots) && (abs_new <= maxp);

    reg  signed [EQ_W-1:0] peak;
    wire signed [EQ_W-1:0] nxt_peak = (equity > peak) ? equity : peak;
    wire signed [EQ_W:0]   dd       = nxt_peak - equity;
    wire signed [EQ_W:0]   max_dd_x = {1'b0, max_drawdown};

    always @(posedge clk) begin
        if (rst) begin
            peak <= 0; kill_switch <= 1'b0;
        end else if (equity_valid) begin
            peak <= nxt_peak;
            if (dd > max_dd_x) kill_switch <= 1'b1;     // latched until reset
        end
    end
endmodule
