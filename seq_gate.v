// seq_gate.v - Binance-style diff sequence gate (mirrors test_gap_handling_and_resync)
// UNSYNCED -> (snapshot) -> VALID -> (gap) -> INVALID -> (snapshot) -> VALID
module seq_gate #(parameter ID_W = 64) (
    input  wire            clk,
    input  wire            rst,
    input  wire            snap_start,      // pulse: snapshot begins, snap_id = lastUpdateId
    input  wire [ID_W-1:0] snap_id,
    input  wire            diff_valid,
    input  wire [ID_W-1:0] first_id,        // U
    input  wire [ID_W-1:0] final_id,        // u
    output reg             diff_pass,       // combinational: apply this diff to the book
    output reg  [1:0]      state,
    output wire            halt_signals,
    output reg  [15:0]     gap_count
);
    localparam UNSYNCED = 2'd0, VALID = 2'd1, INVALID = 2'd2;

    reg [ID_W-1:0] last_id;
    reg            bridged;
    reg            gap;

    assign halt_signals = (state == INVALID);

    always @* begin
        diff_pass = 1'b0;
        gap       = 1'b0;
        if (diff_valid && state == VALID) begin
            if (final_id <= last_id) begin
                diff_pass = 1'b0;                          // stale
            end else if (!bridged) begin
                if (first_id <= last_id + 1'b1) diff_pass = 1'b1;   // bridging diff
                else                            gap = 1'b1;
            end else begin
                if (first_id == last_id + 1'b1) diff_pass = 1'b1;
                else                            gap = 1'b1;
            end
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= UNSYNCED; last_id <= 0; bridged <= 1'b0; gap_count <= 0;
        end else if (snap_start) begin
            state <= VALID; last_id <= snap_id; bridged <= 1'b0;
        end else begin
            if (diff_pass) begin last_id <= final_id; bridged <= 1'b1; end
            if (gap) begin state <= INVALID; gap_count <= gap_count + 1'b1; end
        end
    end
endmodule
